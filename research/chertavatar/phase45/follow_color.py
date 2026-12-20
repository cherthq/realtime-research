"""Diagnose color in the raw four-step path, never on a live call.

Replay two decodes and require the entire VAE input and next renderer state
to agree. Transfer only the previous video code across aligned audio cycles.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import boundary
from .horizon import audio

SOUND = "d3a729e350e966f6ad2ca661e26df5d4cce6602f01b9e95eb28d8b5fcdc13974"


def cover(y):
    """Full-rate, same sparse *spatial* grid as chroma.patches."""
    z = y[:, 2::4, 2::4].astype(np.int16)
    g = z[..., 1]
    flag = (g >= 192) & (g - z[..., 0] >= 96)
    return np.stack((flag.mean((1, 2)), flag[:, 24:72, 32:96].mean((1, 2))), axis=1)


def visual_only(target, source):
    import torch

    from .baseline import digest

    if target[0] == source[0] or (target[0] - source[0]) % (25 * 32 * 1920):
        raise ValueError("Not a different aligned position")
    if not np.array_equal(target[3], source[3]):
        raise ValueError("Different preceding speech")
    if not torch.equal(target[5][1], source[5][1]):
        raise ValueError("Different cached audio")
    video, other = target[5][0], source[5][0]
    if (
        video.shape != other.shape
        or video.dtype != other.dtype
        or video.device != other.device
        or torch.equal(video, other)
    ):
        raise ValueError("Incompatible video splice")
    result = (*target[:5], (other.clone(), target[5][1]), target[6])
    # Index 6 is the former visual tensor in baseline.digest.
    if [
        i for i, (a, b) in enumerate(zip(digest(target), digest(result))) if a != b
    ] != [6]:
        raise ValueError("Changed a field other than visual history")
    return result


def decode(b, g, x, i, h, trim):
    import fixed as f

    from phase3.engine import Renderer

    from .baseline import measure

    f.put(b, h)
    r = Renderer(b, engine=g, trim=trim)
    method = r.decode_window
    seen = []

    def capture(decoder, z, start, end, *args, **kw):
        seen.append([int(start), int(end), f.hasharr(z)])
        return method(decoder, z, start, end, *args, **kw)

    r.decode_window = capture
    end, y, _ = measure(b, h, x, i * 32, "fast", g, style=r, trim=trim)
    if len(seen) != 2 or y.shape != (32, 384, 512, 3):
        raise ValueError(("Wrong packet support", seen))
    return end, y, seen


def store(name, i, y, **info):
    import fixed as f

    path = f.ROOT / name
    path.mkdir(exist_ok=True)
    with (path / f"{i}.npy").open("xb") as out:
        np.save(out, y, allow_pickle=False)
    peaks = cover(y).max(0).tolist()
    f.append(
        "decodes.jsonl", dict(arm=name, i=i, sha=f.hasharr(y), green=peaks, **info)
    )
    return max(peaks)


def indexed(folder, who, x):
    import fixed as f

    prot = json.loads((folder / "protocol.json").read_text())
    logs = [json.loads(q) for q in (folder / "blocks.jsonl").read_text().splitlines()]
    if (
        prot["portrait"],
        prot["seed"],
        prot["mode"],
        prot["steps"],
        prot["guard"],
        prot["style"],
        prot["pcm"],
    ) != (who, 127135, "fast", 4, "plain", False, SOUND) or f.hasharr(x) != SOUND:
        raise ValueError("Incompatible inputs")
    if (
        len(logs) != 1407
        or not (folder / "complete.json").exists()
        or any(a["i"] != i for i, a in enumerate(logs))
    ):
        raise ValueError("Incomplete original run")
    return prot, logs


def reconstruct(b, g, h, x, logs, cool):
    """09 had no boundary tape. Reproduce its trajectory before branching."""
    import fixed as f

    from .baseline import measure

    stop = None
    for i, row in enumerate(logs):
        key = boundary.save(f.ROOT, i, h)
        h, y, _ = measure(b, h, x, i * 32, "fast", g)
        if f.hasharr(y) != row["sha"]:
            raise ValueError(("09 replay drift", i))
        green = cover(y).max(0).tolist()
        f.append(
            "replay.jsonl", {"i": i, "before": key, "green": green, "sha": row["sha"]}
        )
        row["before"] = key
        # The archived 09 reference has zero green coverage in both regions.
        if stop is None and i >= 25 and max(green) > 0.005:
            stop = i + 20
        if not i % 25 or i == stop:
            print("replay", i, green, stop, flush=True)
        if i == stop:
            return i - 20
        time.sleep(cool)
    return None


def main():
    import fixed as f
    import torch

    from phase3 import thermal
    from phase4.deferred import install

    from .baseline import digest, engine, measure, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("portrait", choices=["call04", "call09"])
    p.add_argument("--cool", type=float, default=0.27)
    p.add_argument("--replay", type=Path, help="Continue from a prior verified 09 tape")
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument(
        "--early-controls",
        action="store_true",
        help="Use a reference in the first two audio cycles",
    )
    args = p.parse_args()
    four = args.portrait == "call04"
    x = audio(1407)
    old = Path(os.environ["OLD45"]) / ("gridtape04" if four else "longc09")
    protocol, logs = indexed(old, args.portrait, x)
    f.write(
        "protocol.json",
        dict(
            protocol,
            transfer=args.transfer,
            preflight=args.preflight,
            cool=args.cool,
            early_controls=args.early_controls,
        ),
    )
    before = thermal.sample()
    b = f.start()
    with torch.inference_mode(), solver(b, 4):
        h, _, _ = pose(b, "call02", 127135)
        g = engine(b, (), 16, serial=True, preflight=args.preflight)
        install(g)
        g.defer_prefix = True
        measure(b, h, x, 0, "fast", g)
        base, _, _ = pose(b, args.portrait, 127135)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if four:
            tape = old
            windows = [(0, 52)] if args.early_controls else [(174, 186), (270, 318)]
            triggers = [290, 304]
            shift = 125
        else:
            if args.replay is None:
                tape = f.ROOT
                hit = reconstruct(b, g, base, x, logs, args.cool)
            else:
                tape = f.ROOT.parent / args.replay
                rows = [
                    json.loads(q)
                    for q in (tape / "replay.jsonl").read_text().splitlines()
                ]
                for i, row in enumerate(rows):
                    if row["i"] != i or row["sha"] != logs[i]["sha"]:
                        raise ValueError("Unmatched 09 tape")
                    logs[i]["before"] = row["before"]
                hit = next(
                    (r["i"] for r in rows if r["i"] >= 25 and max(r["green"]) > 0.005),
                    None,
                )
                if hit is not None and len(rows) < hit + 21:
                    raise ValueError("Missing 09 suffix")
            if hit is None:
                f.write(
                    "complete.json",
                    {"hit": None, "counters": thermal.verify(before, thermal.sample())},
                )
                return
            # Equal temporal separation in the real and sham transplants.
            # Decrease by whole audio cycles only for an early event.
            shift = min(125, 25 * ((hit - 1) // 50))
            if shift < 25:
                raise ValueError("Not enough history for matched controls")
            triggers = [hit + 1]
            windows = [
                (hit - shift - 5, hit - shift + 7),
                (max(hit - 20, hit - shift + 7), hit + 20),
            ]

        if args.early_controls and not four:
            windows = [(0, min(52, hit - 20)), (hit - 20, hit + 20)]

        def state(i):
            return boundary.restore(tape, i, base[4], logs[i])

        def verify(h, y, i):
            if f.hasharr(y) != logs[i]["sha"] or digest(h) != digest(state(i + 1)):
                raise ValueError(("Plain trajectory drift", i))

        def paired(i):
            h = state(i)
            a, y, sa = decode(b, g, x, i, h, False)
            verify(a, y, i)
            time.sleep(args.cool)
            c, z, sc = decode(b, g, x, i, h, True)
            if sa != sc or digest(a) != digest(c):
                raise ValueError(("Different VAE input or recurrent state", i))
            peaks = []
            for method, pixels in [("plain", y), ("trim", z)]:
                peaks.append(store(method, i, pixels, latents=sa, state=digest(a)))
            if i % 5 == 0 or min(peaks) > 0.005:
                print("paired", i, peaks, flush=True)
            time.sleep(args.cool)
            return peaks

        peaks = {i: paired(i) for a, z in windows for i in range(a, z)}
        trials = []
        if args.transfer:
            for dest in triggers:
                if dest - 1 not in peaks:
                    peaks[dest - 1] = paired(dest - 1)
                if min(peaks[dest - 1]) <= 0.005:
                    print("skip, no shared alarm", dest, flush=True)
                    continue
                donor, sham = dest - shift, dest - 2 * shift
                if args.early_controls:
                    donor = (dest - 2) % 25 + 2
                    sham = donor + 25
                    if sham >= dest:
                        raise ValueError("No early sham available")
                for k in (donor - 1, sham - 1):
                    if k not in peaks:
                        peaks[k] = paired(k)
                if max(*peaks[donor - 1], *peaks[sham - 1]) > 0.005:
                    print("skip, alarm on control", dest, flush=True)
                    continue
                for name, left, right in [
                    ("restart", dest, dest),
                    ("healthy", dest, donor),
                    ("reverse", donor, dest),
                    ("sham", donor, sham),
                    ("control", donor, donor),
                ]:
                    h = state(left)
                    if left != right:
                        if not np.array_equal(
                            x[left * 32 * f.FS : (left * 32 + 39) * f.FS],
                            x[right * 32 * f.FS : (right * 32 + 39) * f.FS],
                        ):
                            raise ValueError("Wrong current soundtrack")
                        h = visual_only(h, state(right))
                    label = f"{name}-{dest}"
                    print("trial", label, left, right, flush=True)
                    for step in range(12):
                        i = left + step
                        h, y, _ = measure(b, h, x, i * 32, "fast", g)
                        if left == right:
                            verify(h, y, i)
                        if not torch.equal(h[2], state(i + 1)[2]):
                            raise ValueError("Generator diverged")
                        store(label, i, y, source=right, recipient=left, step=step)
                        time.sleep(args.cool)
                    trials.append(label)
        f.write(
            "complete.json",
            {
                "windows": windows,
                "pairs": len(peaks),
                "trials": trials,
                "peak": torch.cuda.max_memory_allocated(),
                "counters": thermal.verify(before, thermal.sample()),
            },
        )


if __name__ == "__main__":
    main()
