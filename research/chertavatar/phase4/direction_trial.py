"""Paired decoder interventions on a new render, including a second raw control."""

import random
import time

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm

from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.axis_design import CONFIRM
from phase3.axis_rollout import Prior
from phase3.graphs import streaming
from phase3.rollout import open_portrait, packet

from .direction import ARMS, DOSE, SEED, SLOTS, TRIALS, axis, isolate, sha
from .other_speech import BLOCKS


def nudge(z, field):
    """Write only to new display storage. Preserve all four history codes."""
    y = z.clone()
    y[:, :, -1].add_(field)
    return y


class Trial(Prior):
    doses = None
    result = None

    def decode_window(self, decoder, z, start, end, *args, **kw):
        if start == 0:
            yield from super().decode_window(decoder, z, start, end, *args, **kw)
            return
        if (
            (start, end) != (16, 32)
            or z.shape != (1, 128, 8, 12, 16)
            or self.support is not None
            or self.exposure is not None
            or self.result is not None
            or self.ends
        ):
            raise ValueError("Require an unmodified final half")
        native = super().decode_window
        rng = kw["generator"]
        before = rng.get_state().clone()
        pictures = {}
        snapshot = self.ends
        state = z[:, :, 4:].clone()
        try:
            for p in ["base", *self.order, "verify"]:
                self.ends = []
                data = nudge(z, self.doses[p]) if p in self.doses else z
                (frame,) = native(decoder, data, start, end, *args, **kw)
                if (
                    len(self.ends) != 1
                    or frame.shape != (32, 384, 512, 3)
                    or frame.dtype != torch.uint8
                ):
                    raise ValueError("Unknown visual path")
                if p == "base":
                    all_frames = frame[16:].clone()
                    endpoint = self.ends[0].clone()
                if p != "verify":
                    pictures[p] = frame[16::4].clone()
        finally:
            # Only the last unmodified branch can advance presentation.
            exact = self.ends
            self.ends = snapshot
        if not (
            torch.equal(state, z[:, :, 4:])
            and torch.equal(before, rng.get_state())
            and torch.equal(all_frames, frame[16:])
            and torch.equal(endpoint, exact[0])
        ):
            raise ValueError("Changed state, noise or anchor pixels")
        self.ends.extend(exact)
        self.result = (state, torch.stack([pictures[k] for k in ("base", *self.doses)]))
        yield frame


def bench(z, doses):
    labels = tuple(doses)
    """Matched time for the additional copy and add. Excludes all VAE work."""

    def run():
        for i in range(64):
            v = nudge(z, doses[labels[i % len(labels)]])
        return v

    run()
    times = []
    for _ in range(8):
        _, ms = f.timed(run)
        times.append(ms / 64)
    return times


@torch.inference_mode()
def draw(args):
    arms = SLOTS if args.slots else ARMS
    materials = cases()[::2]
    if (
        len(materials) != 4
        or not args.cue_cache
        or args.reuse_history != "plain"
        or f.WIDTH != 512
    ):
        raise ValueError("Expected the matched four-utterance setup")
    b = f.start()
    engine = streaming(args)
    order = random.Random(SEED)
    n = 0
    with f.sampler(b, 2):
        for j, job in enumerate(TRIALS):
            who, _ = CONFIRM[job]
            for clip, item in enumerate(materials):
                seed = SEED + 100 * j + clip
                data, excluded = axis(f.ROOT.parent, job, clip)
                if item["pcm_sha"] != excluded:
                    raise ValueError("Test recording was not held out")
                cal = Calibrate()
                with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                    cal.observe
                ):
                    h, _ = open_portrait(b, who, seed)
                if not n:
                    engine.prime(b)
                    before = thermal.sample()
                f.put(b, h)
                model = Trial(
                    b, engine=engine, gain=1.0, appearance=cal.anchor.hook("balance")
                )
                field = (
                    isolate(data["mask"], data["w"]) if args.slots else data["field"]
                )
                axes = torch.as_tensor(field, device=b.device, dtype=h[5][0].dtype)
                model.doses = dict(
                    zip(arms[1:], (x for k in axes for x in (k, -k)), strict=True)
                )
                if not n:
                    costs = bench(torch.cat((h[5][0], h[5][0]), dim=2), model.doses)
                length = (32 * BLOCKS + 7) * f.FS
                raw = pcm(item)
                x = np.pad(raw, (0, max(0, length - len(raw))))[:length]
                for i in range(BLOCKS):
                    start = time.monotonic()
                    model.order = order.sample(arms[1:], len(arms) - 1)
                    front = packet(model, x, 32 * i, "cue")[0]
                    back = packet(model, x, 32 * i + 16, "cue")[0]
                    if model.cursor.position != (f.START + 32 * (i + 1)) * f.FS:
                        raise ValueError("Changed timeline")
                    state, pics = model.result
                    model.result = None
                    rgb = pics.cpu().numpy()
                    if not torch.equal(
                        state, model.cursor.state[5][0]
                    ) or not np.array_equal(back[::4], rgb[0]):
                        raise ValueError(
                            "Prefix or state mismatch after counterfactual decoding"
                        )
                    base = state[0].float().cpu().numpy()
                    head = front[::4].copy()
                    name = f"{job}-{clip}-{i}"
                    np.savez(f.ROOT / (name + ".npz"), base=base, head=head, rgb=rgb)
                    f.append(
                        "windows.jsonl",
                        {
                            "job": job,
                            "clip": clip,
                            "seed": seed,
                            "i": i,
                            "latent": sha(base),
                            "head": sha(head),
                            "rgb": sha(rgb),
                            "repeat": True,
                        },
                    )
                    n += 1
                    # Leave cooling time outside the measured region on the shared H100.
                    time.sleep(max(0.0, 2.0 - (time.monotonic() - start)))
                thermal.verify(before, thermal.sample())
                print(n, job, clip, f.check_temp(), flush=True)
    f.write(
        "complete.json",
        {
            "rows": n,
            "arms": arms,
            "dose": DOSE,
            "graphs": engine.stats(),
            "thermal_us": thermal.verify(before, thermal.sample()),
            "costs": costs,
            "release": False,
        },
    )
