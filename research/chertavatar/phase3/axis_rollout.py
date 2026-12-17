"""Read-only test of color feedback into the previous-video condition.

The denoiser can read a small chromatic projection on the preceding
group. The decoder always sees the unedited latent of whatever the
caller saw. A response holds the same projection at either half, even
after rollback. No new trajectory is accepted just for moving less.
"""

import argparse
import json
import random
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import fixed as f
import numpy as np
import torch
from research.chertavatar.phase2.proof import compare

from . import color_axis as axis
from . import thermal
from .appearance import Calibrate
from .axis_design import BLOCKS, CONFIRM, PAIRED, TRAILING, visible_tail
from .axis_design import GAINS as MODES
from .engine import Renderer
from .graphs import streaming, streaming_options
from .photometry import TintGuard
from .quiet_trial import original, verify
from .rollout import calibrate_exposure, open_portrait, waveform


@dataclass(frozen=True)
class Branch:
    observed: object
    condition: object = None


def substitute(checkpoint, latent):
    base = checkpoint.state
    return replace(checkpoint, state=(*base[:5], (latent, base[5][1]), *base[6:]))


class Prior(Renderer):
    actual = None

    def decode_window(self, decoder, z, *args, **kw):
        if self.actual is not None:
            # The native decoder joins four preceding latents with the new
            # four. Do not alter the overlap that produced a visible frame.
            if z.size(2) != 8 or z[:, :, :4].shape != self.actual.shape:
                raise ValueError("Unexpected shape in the decoding path")
            z = torch.cat((self.actual, z[:, :, 4:]), dim=2)
        yield from super().decode_window(decoder, z, *args, **kw)

    def read(self, state, x, mode, guard, w, stop=None):
        current = state.observed
        self.restore(current)
        if mode not in MODES or len(x) != 23 * f.FS:
            raise ValueError("Use a 16+7 packet and a known gain")
        last = current.state[5][0]
        tap = self.exposure.tint if self.exposure is not None else None
        try:
            if state.condition is not None:
                self.actual = last
                self.restore(substitute(current, state.condition))
            y = self.render(x, 2, None, stop=stop)
            field = tap.take() if tap is not None else None
            if len(self.cursor.pcm):
                # A restored midpoint owns both its prefix cache and its
                # original preceding motion. Never update from half a group.
                self.restore(substitute(self.cursor, last))
                return Branch(self.cursor, state.condition), y, None
            if mode == "balance":
                return Branch(self.cursor), y, None
            z = self.cursor.state[5][0]
            if field is None:
                field = guard.update(torch.as_tensor(y, device=z.device))
            condition, target = axis.from_maps(
                z, field, w, MODES[mode], uniform=mode == "uniform"
            )
            return Branch(self.cursor, condition), y, target
        except BaseException:
            self.restore(current)
            raise
        finally:
            self.actual = None
            if tap is not None:
                tap.current = None


def checked_weights(device):
    path = f.ROOT.parent / "axis"
    done = json.loads((path / "complete.json").read_text())
    p = json.loads((path / "protocol.json").read_text())
    scores = [json.loads(r) for r in (path / "probes.jsonl").read_text().splitlines()]
    data = np.load(path / "basis.npy", allow_pickle=False)
    if (
        p["source"] != list(axis.SOURCE)
        or p["hold"] != list(axis.HOLD)
        or p["weights"] != f.RELEASE
        or p["sampler"] != f.ADAPTER
        or p["seed"] != axis.SEED
        or p["ridge"] != axis.RIDGE
        or p["step"] != axis.EPS
        or len(scores) != 40
        or any(
            not np.isfinite(r[k]) for r in scores for k in ("error", "motion", "gain")
        )
        or {(r["key"], r["method"], r["polarity"]) for r in scores}
        != {
            (k, m, p)
            for k in axis.HOLD
            for m in ("luma", "green", "blue", "side", "split")
            for p in (-1, 1)
        }
        or done["thermal_us"] != {"HW": 0, "SW": 0}
        or f.hasharr(data) != done["signature"]
        or data.shape != (128, 3)
        or not np.isfinite(data).all()
        or data.dtype != np.float32
    ):
        raise ValueError("Missing color calibration")
    for key in axis.HOLD:
        trials = [r for r in scores if r["key"] == key]
        if (
            len(trials) != 10
            or np.median([r["error"] for r in trials]) >= 0.65
            or min(r["gain"] for r in trials) <= 0
            or max(r["motion"] for r in trials) > 5.0
        ):
            raise ValueError("Color could not be controlled separately")
    return torch.as_tensor(data, device=device)


def repeat(renderer, initial, source, guard, w):
    # Manufacture a nonzero field for the rollback check even on shots
    # where the real controller may elect to take no action.
    start = initial.observed
    z = start.state[5][0]
    rgb = axis.target("green", z.device)
    modified = Branch(start, axis.mix(z, rgb, w, max_rms=0.08))
    if torch.equal(modified.condition, z):
        raise ValueError("No active test injection")
    keep = modified.condition.clone()
    left = source[: 23 * f.FS]
    right = source[16 * f.FS : 39 * f.FS]

    def step(state, x):
        return renderer.read(state, x, "local", guard, w)

    mid, a, _ = step(modified, left)
    end, b, _ = step(mid, right)
    step(initial, np.zeros_like(left))
    step(initial, left)
    mid2, a2, _ = step(modified, left)
    end2, b2, _ = step(mid2, right)
    restored, b3, _ = step(mid, right)
    if not (
        np.array_equal(a, a2)
        and np.array_equal(b, b2)
        and np.array_equal(b, b3)
        and torch.equal(keep, modified.condition)
        and torch.equal(keep, mid.condition)
        and torch.equal(end.condition, end2.condition)
        and torch.equal(end.condition, restored.condition)
    ):
        raise ValueError("Different picture or next color after restoring history")
    compare(mid.observed.state, mid2.observed.state)
    compare(end.observed.state, end2.observed.state)
    compare(end.observed.state, restored.observed.state)
    return True


def write_tail(movie, x):
    """Keep both real-time views on the same movie clock and the original PCM."""
    from .score_review import write

    offset = (BLOCKS - TRAILING) * 32
    raw = np.concatenate([np.concatenate(movie[k], axis=0) for k in PAIRED], axis=2)
    if raw.shape != (TRAILING * 32, 384, 1024, 3) or f.START != 89:
        raise RuntimeError("Inconsistent timing grid for the last 12.8 seconds")
    with tempfile.TemporaryDirectory(dir=f.ROOT) as folder:
        path = Path(folder) / "tail.pcm"
        x[offset * f.FS : BLOCKS * 32 * f.FS].astype("<i2", copy=False).tofile(path)
        n = write(f.ROOT / "comparison.mp4", raw, {"offset": offset}, path, cover=False)
    if n != visible_tail():
        raise RuntimeError("Unexpected number of published frames")
    return n


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    streaming_options(cli)
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument("--from-run", choices=["longface", "marathon"])
    select.add_argument("--combine", choices=CONFIRM)
    args = cli.parse_args()
    spec, control = original(args.from_run or "longface")
    if args.combine:
        person, seed = CONFIRM[args.combine]
        methods = PAIRED
    else:
        (person,) = spec["portraits"]
        seed = spec["seed"]
        methods = MODES
    if person not in axis.HOLD or f.WIDTH != 512 or not args.cue_cache:
        cli.error("Require a held-back portrait, 512 grid and changing cues")
    x = waveform(BLOCKS)
    if f.hasharr(x) != spec["pcm"]:
        raise ValueError("Unexpected audio")
    b = f.start()
    w = checked_weights(b.device)
    f.write(
        "protocol.json",
        dict(
            vars(args),
            basis=f.hasharr(w),
            seed=seed,
            arms=list(methods),
            recorded_noise=True,
            portraits=[person],
            gains=methods,
            blocks=BLOCKS,
            pcm=spec["pcm"],
        ),
    )
    graph = streaming(args)
    order = list(methods)
    clips = {arm: [] for arm in methods}
    rng = random.Random(1231100)
    with f.sampler(b, 2):
        cal = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(cal.observe):
            h, initial = open_portrait(b, person, seed)
        graph.prime(b)
        guard = TintGuard(torch.as_tensor(initial[-1:], device=b.device))
        np.save(f.ROOT / (person + ".npy"), initial, allow_pickle=False)
        f.put(b, h)

        def make():
            f.put(b, h)
            head = None
            if args.combine:
                head = calibrate_exposure(person, initial, b.device, joint=True)
                head.tint = axis.SharedTint(head.tint)
            r = Prior(
                b,
                engine=graph,
                gain=1.0,
                appearance=cal.anchor.hook("balance"),
                exposure=head,
            )
            return r, Branch(r.cursor)

        state = make()
        proof = repeat(*state, x, guard, w)
        f.append(
            "guards.jsonl",
            {"portrait": person, "initial": f.hasharr(initial), "rollback": proof},
        )
        children = {name: make() for name in order}
        time.sleep(1.5)
        before = thermal.sample()
        count = 0
        for i in range(BLOCKS):
            sample_hash = noise = None
            t = time.perf_counter()
            if i % 8 == 0:
                print(i, person, f.check_temp(), flush=True)
                thermal.verify(before, thermal.sample())
            rng.shuffle(order)
            for name in order:
                r, prev = children[name]

                def send(state, start, mode=name, renderer=r):
                    observed = x[start * f.FS : (start + 23) * f.FS].copy()
                    return f.timed(renderer.read, state, observed, mode, guard, w)

                (mid, a, _), ms = send(prev, 32 * i)
                (end, c, delta), ms2 = send(mid, 32 * i + 16)
                children[name] = r, end
                samples = np.concatenate((a[::4], c[::4]))
                if not args.combine and (name == "balance" or i == 0):
                    verify(b, control, i, samples)
                if args.combine and i >= BLOCKS - TRAILING:
                    clips[name].extend((a.copy(), c.copy()))
                if noise is None:
                    noise = f.hasharr(b.generator.get_state())
                    sample_hash = f.hasharr(samples)
                if i == 0 and f.hasharr(samples) != sample_hash:
                    raise RuntimeError("Correction precedes first observation")
                if (
                    end.observed.position != (f.START + 32 * (i + 1)) * f.FS
                    or not f.exact(h[4], b.sink)
                    or noise != f.hasharr(b.generator.get_state())
                    or (not args.combine and noise != control[i]["noise"])
                ):
                    raise RuntimeError("Reference, audio timeline or RNG changed")
                np.save(
                    f.ROOT / f"{person}-{name}-{i}.npy", samples, allow_pickle=False
                )
                f.append(
                    "blocks.jsonl",
                    {
                        "portrait": person,
                        "method": name,
                        "i": i,
                        "sha": f.hasharr(samples),
                        "noise": noise,
                        "front": ms,
                        "back": ms2,
                        "latent": f.hasharr(b.previous[0]),
                        "silence": control[i]["silence"],
                        "peak": float(delta.abs().max()) if delta is not None else 0.0,
                        "amplitude": float(delta.abs().mean())
                        if delta is not None
                        else 0.0,
                    },
                )
                count += 1
                # Account separately for the speakers; never run a burst of
                # unpaced alternate interventions during a local comparison.
                time.sleep(max(0, 0.40 * (ms + ms2) / 1000))
            time.sleep(max(0, 0.915 * len(order) - (time.perf_counter() - t)))
        f.write(
            "complete.json",
            {
                "n": count,
                "release": False,
                "tail": write_tail(clips, x) if args.combine else 0,
                **graph.stats(),
                "thermal_us": thermal.verify(before, thermal.sample()),
            },
        )


if __name__ == "__main__":
    main()
