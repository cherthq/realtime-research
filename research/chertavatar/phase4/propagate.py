"""One signed color intervention in recurrent history. No further corrections."""

import argparse
import json
import random
import time

import fixed as f
import history
import numpy as np
import torch

from phase3 import color_axis as axis
from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.axis_design import BLOCKS, CONFIRM
from phase3.axis_rollout import Branch, Prior, checked_weights
from phase3.graphs import streaming, streaming_options
from phase3.rollout import open_portrait, waveform

from .propagation_design import FORKS, GAINS, LENGTH, TRIALS, projection


def decode(model, z):
    axis.ensure(z)
    rng = torch.Generator(device=z.device).manual_seed(axis.SEED)
    with torch.autocast("cuda", dtype=z.dtype):
        (y,) = history.worker.decode_video(z, model, generator=rng)
    if y.shape != (25, 384, 512, 3) or y.dtype != torch.uint8:
        raise ValueError("Unexpected isolated decoder output")
    return pool(y)


def pool(y):
    """Keep one RGB mean per latent spatial location, separately by frame."""
    if y.ndim != 4 or y.shape[1:] != (384, 512, 3):
        raise ValueError("Expected full 4:3 output")
    return y.float().reshape(len(y), 12, 32, 16, 32, 3).mean((2, 4)).cpu().numpy()


def save_planes(job, idx, rgb, matched, z):
    """Keep the exact low-resolution history input for the detector study.

    The history update uses only the last sixteen pictures. Sum 8x8 uint8
    cells exactly, before the display adjustment. This adds no GPU work.
    """
    if rgb.shape != (32, 384, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected unmodified decoder output")
    sums = rgb[16:].reshape(16, 48, 8, 64, 8, 3).sum((2, 4), dtype=np.uint16)
    np.save(f.ROOT / f"{job}-{idx}.npy", sums, allow_pickle=False)
    # Preserve the exact raw bytes for an offline, matched state probe.
    # They stay with the private replays and are never exported to evidence.
    axis.ensure(z)
    raw = z.detach().cpu().contiguous().view(torch.uint8).numpy()
    if f.hasharr(raw) != matched["latent"]:
        raise ValueError("Saved state differs from reproduced state")
    raw.tofile(f.ROOT / f"{job}-{idx}.bin")
    f.append(
        "inputs.jsonl",
        {
            "job": job,
            "i": idx,
            "source": matched["latent"],
            "noise": matched["verified_noise"],
            "sha": f.hasharr(sums),
        },
    )


def pulse(z, w, method, sign):
    channel, which = GAINS[method]
    aim = axis.target(channel, z.device) * 0.6
    new = axis.mix(z, aim * sign, w, max_rms=0.08)
    if which is not None:
        seed = z.clone()
        seed[:, :, which] = new[:, :, which]
        new = seed
    changed = (z != new).any(dim=(0, 1, 3, 4)).nonzero().view(-1).cpu().tolist()
    if changed != (list(range(4)) if which is None else [which]):
        raise ValueError("Wrong temporal support")
    return new, aim.permute(0, 2, 3, 1)[0].cpu().numpy()


def advance(r, parent, x, i, reference, *, control):
    t = time.monotonic()
    left = x[32 * i * f.FS : (32 * i + 23) * f.FS].copy()
    right = x[(32 * i + 16) * f.FS : (32 * i + 39) * f.FS].copy()
    mid, a, _ = r.read(parent, left, "balance", None, None)
    end, c, _ = r.read(mid, right, "balance", None, None)
    if (
        end.condition is not None
        or end.observed.position != (f.START + 32 * (i + 1)) * f.FS
    ):
        raise ValueError("Missing or extra frame")
    z = end.observed.state[5][0]
    row = reference[i]
    if control and f.hasharr(z) != row["latent"]:
        raise ValueError(f"Different BF16 history at {row['portrait']} block {i}")
    # Legacy tied runs checked the RNG between arms but wrote the parent
    # experiment's seed hash to disk. Rebuild it only on a matching latent.
    noise = f.hasharr(r.b.generator.get_state())
    if control and row["verified_noise"] is None:
        row["verified_noise"] = noise
    if noise != row["verified_noise"]:
        raise ValueError(f"Random state changed at {row['portrait']} block {i}")
    time.sleep(max(0, 0.91 - (time.monotonic() - t)))
    return end, np.concatenate([a, c])


def sample(r, state, x, start, prior, *, control):
    # The direct readout is an instrument applied to the denoiser input.
    # The presented picture for this history is already committed.
    decoder = r.b.modules.video_decoder
    initial = (
        state.condition if state.condition is not None else state.observed.state[5][0]
    )
    isolated = [decode(decoder, initial)]
    played = []
    for i in range(start, start + LENGTH):
        state, y = advance(r, state, x, i, prior, control=control)
        played.append(pool(torch.from_numpy(y).to(initial.device)))
        isolated.append(decode(decoder, state.observed.state[5][0]))
    return np.stack(isolated), np.stack(played)


def fork(r, b, w, who, job, x, start, prior, state):
    z = state.observed.state[5][0]
    before = f.hasharr(z)
    base, live = sample(r, state, x, start, prior, control=True)
    names = list(GAINS)
    rng = random.Random(121800 + start)
    rng.shuffle(names)
    for method in names:
        seen = {}
        signs = [-1, 1]
        rng.shuffle(signs)
        for sign in signs:
            injected, goal = pulse(z, w, method, sign)
            copy = f.hasharr(injected)
            seen[sign] = sample(
                r, Branch(state.observed, injected), x, start, prior, control=False
            )
            if f.hasharr(injected) != copy:
                raise ValueError("The denoiser changed the perturbed state")
        for k, clean in enumerate([base, live]):
            for h in range(len(clean)):
                stats = projection(
                    clean[h], seen[1][k][h], seen[-1][k][h], goal, method == "luma"
                )
                f.append(
                    "responses.jsonl",
                    {
                        "job": job,
                        "key": who,
                        "tick": start,
                        "method": method,
                        "mode": "screen" if k else "latent",
                        "h": h + k,
                        **stats,
                    },
                )
        del seen
    again, frame = sample(r, state, x, start, prior, control=True)
    if not (
        np.array_equal(again, base)
        and np.array_equal(frame, live)
        and before == f.hasharr(z)
        and f.exact(b.sink, state.observed.state[4])
    ):
        raise ValueError("Control changed after counterfactual replay")
    f.append("proofs.jsonl", {"key": who, "tick": start, "job": job, "prior": before})
    print(job, start, f.check_temp(), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    args = p.parse_args()
    if f.WIDTH != 512 or not args.cue_cache or args.reuse_history != "plain":
        p.error("Use the same 512 graph and cues as the long-run screen")
    x = waveform(BLOCKS)
    b = f.start()
    w = checked_weights(b.device)
    graph = streaming(args)
    f.write(
        "protocol.json",
        {
            **vars(args),
            "jobs": TRIALS,
            "raw_blocks": BLOCKS,
            "phase": FORKS,
            "horizon": LENGTH,
            "methods": GAINS,
            "basis": f.hasharr(w),
            "pcm": f.hasharr(x),
        },
    )
    n = 0
    with f.sampler(b, 2):
        for j, job in enumerate(TRIALS):
            who, seed = CONFIRM[job]
            path = f.ROOT.parent / job
            protocol = json.loads((path / "protocol.json").read_text())
            if (
                protocol["pcm"] != f.hasharr(x)
                or protocol["seed"] != seed
                or not (path / "complete.json").is_file()
            ):
                raise ValueError("Reference run missing or changed")
            refs = [
                json.loads(line)
                for line in (path / "blocks.jsonl").read_text().splitlines()
            ]
            prior = {v["i"]: v for v in refs if v["method"] == "balance"}
            for v in prior.values():
                v["verified_noise"] = (
                    v["noise"] if protocol.get("recorded_noise") else None
                )
            if len(prior) != BLOCKS:
                raise ValueError("Incomplete control")
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, first = open_portrait(b, who, seed)
            if not np.array_equal(
                first, np.load(path / (who + ".npy"), allow_pickle=False)
            ):
                raise ValueError("Replayed reference changed")
            if not j:
                graph.prime(b)
                begin = thermal.sample()
            f.put(b, h)
            r = Prior(b, engine=graph, gain=1.0, appearance=cal.anchor.hook("balance"))
            state = Branch(r.cursor)
            for i in range(BLOCKS):
                state, raw = advance(r, state, x, i, prior, control=True)
                if b.generator.initial_seed() != seed:
                    raise ValueError("Unexpected generator seed")
                save_planes(job, i, raw, prior[i], state.observed.state[5][0])
                if i % 20 == 0:
                    thermal.verify(begin, thermal.sample())
                    print(job, i, f.check_temp(), flush=True)
                if i + 1 in FORKS:
                    fork(r, b, w, who, job, x, i + 1, prior, state)
                    n += 1
            if not f.exact(h[4], b.sink):
                raise ValueError("Reference image mutated")
    f.write(
        "complete.json",
        {
            "forks": n,
            "inputs": len(TRIALS) * BLOCKS,
            "thermal_us": thermal.verify(begin, thermal.sample()),
            "rows": n * len(GAINS) * (1 + 2 * LENGTH),
            "graphs": graph.stats(),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
