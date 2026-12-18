"""Matched recodes and controls under both continuation types, no data fitting."""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .repair import (
    CUTS,
    FS,
    SEED,
    TRIALS,
    FUTURES,
    audio_slots,
    back,
    front,
    prefix_input,
)
from .unheard import (
    DEVELOPMENT,
    TRANSFER,
    audible,
    audio_at,
    projection,
    render,
)


def ident(data):
    import fixed as f

    # Concatenate all GPU slots only for integrity checking, outside timing.
    import torch

    grid = [
        y.contiguous().view(torch.uint8).view(-1) for k in sorted(data) for y in data[k]
    ]
    return f.hasharr(torch.cat(grid))


def check(p, side):
    import fixed as f
    from .baseline import digest

    if side == "back":
        d = digest(p)
        return d[3], d[6], d[7], d[8], None
    return (
        f.hasharr(p.pcm),
        f.hasharr(p.latents[0]),
        f.hasharr(p.latents[1]),
        str(p.state[6]),
        ident(audio_slots(p.kv)),
    )


def snapshot(b, g, h, x, side, hold):
    import fixed as f
    from phase3.engine import Renderer

    if side == "front":
        f.put(b, h)
        r = Renderer(b, engine=g, trim=False)
        tail = r.render(x[16 * FS :], 2, None)
        return tail, r.cursor, r
    _, tail, state = render(b, g, h, (hold, x[16 * FS :]))
    return tail, state, None


def project_silence(b, g, h):
    zeros = np.zeros(39 * FS, np.int16)
    _, p, _ = snapshot(b, g, h, zeros, "front", None)
    bank = {k: tuple(t.clone() for t in pair) for k, pair in audio_slots(p.kv).items()}
    return bank


def proceed(b, g, r, p, follow):
    import fixed as f
    from phase3.engine import Renderer

    if r is None:
        f.put(b, p)
        r = Renderer(b, engine=g, trim=False)
    else:
        r.restore(p)
    img = r.render(follow, 3, None)
    return img, r.cursor


def after(cursor):
    from .baseline import digest

    fields = digest(cursor.state)
    if len(cursor.pcm):
        fields.extend(check(cursor, "front"))
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def controls(b, g, h, x, again, name, side, folder, donor, order, cool):
    import fixed as f
    from .baseline import digest

    def encode(pcm):
        return projection(b, h[3], pcm, front=side == "front")

    hold = x[: 23 * FS]
    record = digest(h)
    old, actual, r = snapshot(b, g, h, x, side, hold)
    start = check(actual, side)
    raw = x[: 32 * FS] if r is None else x[16 * FS : 32 * FS]
    data = x if r is None else prefix_input(x)
    if start[0] != f.hasharr(raw) or (
        r is not None and start[2] != f.hasharr(encode(data))
    ):
        raise ValueError("Original state does not match the packet")
    if r is None and not actual[5][1][:, :, 16:].equal(encode(x)):
        raise ValueError("Wrong original acoustic history")
    time.sleep(cool)
    prior = f.hasharr(old)
    n = 0
    for ms in CUTS:
        y = audible(x, ms)
        shown, alt, alt_r = snapshot(b, g, h, y, side, hold)
        expected = check(alt, side)
        if r is None and not alt[5][1][:, :, :16].equal(actual[5][1][:, :, :16]):
            raise ValueError("Committed prefix changed")
        oracle = audio_slots(alt.kv) if r is not None else None
        truth = f.hasharr(shown)
        time.sleep(cool)
        labels = [(k, m) for k in FUTURES for m in TRIALS[side]]
        order.shuffle(labels)
        original = {}
        for future, mode in labels:
            follow = np.zeros_like(again) if future == "idle" else again
            if mode == "heard":
                packet, picture, owner, fix = alt, shown, alt_r, 0.0
            else:
                picture, owner = old, r
                if side == "front":
                    packet, fix = f.timed(
                        front,
                        actual,
                        x,
                        ms,
                        mode,
                        encode,
                        oracle if mode == "oracle" else donor,
                    )
                    if (
                        packet.cache is not actual.cache
                        or packet.state is not actual.state
                        or any(
                            pair is not actual.kv[k]
                            for k, pair in packet.kv.items()
                            if k[1] % 4 in (0, 3)
                        )
                    ):
                        raise ValueError("Changed a committed visual key or entry")
                else:
                    packet, fix = f.timed(back, actual, x, ms, mode, encode)
            (img, out), cost = f.timed(proceed, b, g, owner, packet, follow)
            end = after(out)
            raw, visual, sound, cue, kv = check(packet, side)
            prev = f.hasharr(picture)
            if mode == "heard":
                if prev != truth:
                    raise ValueError("Reference changed")
            else:
                if prev != prior or visual != start[1] or cue != start[3]:
                    raise ValueError("Changed previously displayed state")
                if raw != (start if mode in ("archive", "full") else expected)[0]:
                    raise ValueError("Incorrect protected samples")
                if mode not in ("late", "flush", "full") and sound != expected[2]:
                    raise ValueError("Wrong corrected acoustic code")
                if mode == "oracle" and kv != expected[4]:
                    raise ValueError("Incomplete oracle")
                if mode in ("recode", "full") and kv != start[4]:
                    raise ValueError("Unexpected change to prefix")
            if mode == "full":
                original[future] = f.hasharr(img), end
            stack = np.concatenate((picture[-1:], img))
            file = f"{name}-{ms}-{future}-{mode}.npy"
            np.save(folder / file, stack, allow_pickle=False)
            f.append(
                "branches.jsonl",
                dict(
                    id=name,
                    side=side,
                    mode=mode,
                    future=future,
                    cut=ms,
                    previous=prev,
                    video=visual,
                    pcm=raw,
                    audio=sound,
                    cue=cue,
                    kv=kv,
                    after=end,
                    repair=fix,
                    packet=cost,
                    total=fix + cost,
                    follow=f.hasharr(follow),
                    new=f.hasharr(img),
                    sha=f.hasharr(stack),
                    file=file,
                ),
            )
            del out, packet, owner
            time.sleep(cool * 0.7)
            n += 1
        if check(actual, side) != start or digest(h) != record:
            raise ValueError("Old checkpoint mutated")
        for future in FUTURES:
            follow = again if future == "next" else np.zeros_like(again)
            img, out = proceed(b, g, r, actual, follow)
            if original[future] != (f.hasharr(img), after(out)):
                raise ValueError("Branch was not restorable")
            del out
            time.sleep(cool)
        del alt, alt_r, oracle
    return n


def score(dest, tmp, count):
    with (dest / "branches.jsonl").open() as stream:
        batch = [json.loads(s) for s in stream][-count:]
    if len(batch) != count or len(list(tmp.glob("*.npy"))) != count:
        raise ValueError("Bad file count")
    (tmp / "batch.json").write_text(json.dumps(batch))
    subprocess.run(
        [
            "bash",
            str(Path(__file__).with_name("run.sh")),
            "cpu",
            "mesh",
            "repair_faces",
        ],
        env={**os.environ, "CHERT_LIMIT": "600", "CHERT_OUTPUT": str(tmp)},
        check=True,
    )
    if json.loads((tmp / "mesh/complete.json").read_text()) != {"count": count}:
        raise ValueError("Unverified images")
    out = dest / "tracks.csv"
    first = not out.exists()
    with (tmp / "mesh/tracks.csv").open() as inp, out.open("a", newline="") as fp:
        lines = csv.reader(inp)
        writer = csv.writer(fp, lineterminator="\n")
        header = next(lines)
        if first:
            writer.writerow(header)
        writer.writerows(lines)


def main():
    import fixed as f
    import torch
    from inputs import cases
    from phase1_sweep import pcm
    from phase3 import thermal
    from phase4.cut_trial import positions

    from .baseline import engine, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("side", choices=TRIALS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--cool", type=float, default=0.23)
    a = p.parse_args()
    sources = cases()[::2]
    if len(sources) != 4 or len({r["pcm_sha"] for r in sources}) != 4:
        raise ValueError("Expected four source records")
    sounds = [
        audio_at(pcm(row), positions(row)[i % 2]) for i, row in enumerate(sources)
    ]
    for x in sounds:
        for ms in CUTS:
            audible(x, ms)
    people = DEVELOPMENT[:1] if a.pilot else TRANSFER
    f.write(
        "protocol.json",
        dict(
            **vars(a),
            people=people,
            seed=SEED,
            pcm=[f.hasharr(v) for v in sounds],
            cuts=CUTS,
            follow=[f.hasharr(v[16 * FS :]) for v in sounds],
            modes=TRIALS[a.side],
        ),
    )
    b = f.start()
    order = random.Random(SEED)
    n = 0
    with torch.inference_mode(), solver(b, 4):
        warm, _, _ = pose(b, "call02", SEED)
        g = engine(b, serial=True, preflight=a.resident, resident=a.resident)
        y = np.zeros(23 * FS, np.int16)
        render(b, g, warm, (y, y))
        render(b, g, warm, (sounds[0][: 23 * FS], sounds[0][16 * FS :]))
        torch.cuda.empty_cache()
        ready = thermal.sample()
        for who in people:
            if shutil.disk_usage(f.ROOT).free < 91_000_000_000:
                raise RuntimeError("Insufficient transient space")
            start = n
            with TemporaryDirectory(dir=f.ROOT) as path:
                h, _, _ = pose(b, who, SEED + int(who[-2:]))
                bank = None
                if a.side == "front":
                    bank, t = f.timed(project_silence, b, g, h)
                    f.append(
                        "banks.jsonl",
                        dict(
                            portrait=who,
                            ms=t,
                            sha=ident(bank),
                            size=sum(
                                t.numel() * t.element_size()
                                for pair in bank.values()
                                for t in pair
                            ),
                        ),
                    )
                for i in range(1 if a.pilot else 4):
                    name = f"{who}-{i}"
                    cont = sounds[(i + 1) % 4][16 * FS :]
                    n += controls(
                        b,
                        g,
                        h,
                        sounds[i],
                        cont,
                        name,
                        a.side,
                        Path(path),
                        bank,
                        order,
                        a.cool,
                    )
                    print(name, n, flush=True)
                    thermal.verify(ready, thermal.sample())
                score(f.ROOT, Path(path), n - start)
        f.write(
            "complete.json",
            dict(
                count=n,
                peak=torch.cuda.max_memory_allocated(),
                side=a.side,
                people=people,
                verified=True,
            ),
        )


if __name__ == "__main__":
    main()
