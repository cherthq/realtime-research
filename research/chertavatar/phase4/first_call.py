"""Measure prefix construction, use and every first spoken continuation."""

import argparse
import gc
import hashlib
import json
import random
import threading
import time
from dataclasses import replace
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import pcm, shifted
from realtime.contracts import AudioChunk
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.codec_probe import decoded
from research.chertavatar.phase2.proof import footprint
from research.chertavatar.phase2.stream import Edge, Paired, Request

from phase3 import thermal
from phase3.graphs import streaming, streaming_options

from .encoded import encode
from .prefix import BOOT, FS, HALF, PAIRS, Opening, quiet

TREATMENTS = ("direct", "hot", "compact")
REPETITIONS = 6


def usage(table):
    poses = [p for entry in table.data.values() for p in entry.poses]
    tiny = [p for p in poses if not len(p.pcm)]
    return {
        "resident": footprint(
            [
                (
                    p,
                    getattr(p.cache, "projections", None),
                    getattr(p.cache, "video_bank", None),
                )
                for p in poses
            ]
        ),
        "small": footprint(tiny),
        "raw": table.host_bytes,
        "wire": table.wire_bytes,
    }


def start(table, mode):
    owner = object()
    b = table.source
    if mode == "direct":
        return table.factory(b, owner, 7)
    return table.bind(b, owner, 7, compact=mode == "compact", lazy=mode == "sealed")


def produce(table, mode, end, *, checks=None):
    """Run the actual session and codec and return the last eligible parent."""
    bank = start(table, mode)
    here = Edge(0, 0)
    prev = None
    wire = []
    steps = []
    seen = 0
    while True:
        a, req = quiet(bank.session, here, len(steps) * 2 + 1)
        batch, ms = f.timed(bank.render, a, req)
        allowed = 0
        if req.children[0].position <= end:
            allowed = 1
        if req.children[-1].position <= end:
            allowed = len(batch)
        if not allowed:
            raise ValueError("A branch missed its checkpoint")
        elapsed = 0.0
        for part in batch[:allowed]:
            item = Paired(part, 0, 0)
            t0 = time.perf_counter()
            data, prev = encode(item, prev, True, "stream7")
            elapsed += 1000 * (time.perf_counter() - t0)
            stop = 4 + int.from_bytes(data[:4], "big")
            meta = json.loads(data[4:stop])
            if (
                meta["start"] != seen
                or meta["audioSize"]
                or meta["epoch"]
                or any(meta["speech"])
            ):
                raise ValueError("Unexpected initial speech")
            seen += len(part.frames)
            wire.append(data[stop:])
        steps.append(
            {
                "method": mode,
                "tick": here.position // FS,
                "render_ms": ms,
                "encode_ms": elapsed,
            }
        )
        for got, expected in zip(batch, table.data[here.position].pixels, strict=True):
            if checks is not None:
                checks.append((got.frames, expected))
            elif not np.array_equal(got.frames, expected):
                raise ValueError("Offline startup changed RGB")
        here = req.children[allowed - 1]
        if here.position == end:
            if seen * FS != end or getattr(bank, "hits", 0) != (
                0 if mode == "direct" else len(steps)
            ):
                raise ValueError("Lost samples or a cold call on the hot path")
            return bank, here, prev, b"".join(wire), steps


def signature(p):
    h = hashlib.sha256()
    h.update(str((p.position, p.state[0], p.state[1], p.state[-1])).encode())
    for value in [
        p.state[2],
        p.state[3],
        *p.state[4],
        *p.state[5],
        p.pcm,
        *(p.latents or ()),
        p.decoder_context,
    ]:
        if value is not None:
            h.update(f.hasharr(value).encode())
    return h.digest()


def branch(table, mode, end, source, *, stage=None):
    bank, here, prev, prev_bytes, steps = produce(table, mode, end)
    committed = prev_bytes
    idle = hashlib.sha256(committed).digest()
    speech_epoch = 9
    a = hashlib.sha256()
    rgb = hashlib.sha256()
    costs = []
    if stage is not None:
        stage(bank, here)
    for i in range(2):
        pos = i * HALF
        x = source[pos : pos + HALF + 7 * FS]
        part = AudioChunk("talk", speech_epoch, here.position, x[:HALF], HALF, x[HALF:])
        if not np.any(part.pcm) or len(part.lookahead) != 7 * FS:
            raise ValueError("Missing speech signal")
        child = Edge(200 + i, here.position + HALF)
        req = Request(bank.session, here, (child,), (here,), listening_cues=True)
        (got,), ms = f.timed(bank.render, part, req)
        costs.append(ms)
        if got.audio is not part or got.frames.shape != (16, 384, 512, 3):
            raise ValueError("Unsupported branch result")
        item = Paired(got, pos, HALF)
        data, prev = encode(item, prev, True, "stream7")
        stop = 4 + int.from_bytes(data[:4], "big")
        header = json.loads(data[4:stop])
        if (
            header["epoch"] != speech_epoch
            or not header["audioSize"]
            or header["start"] * FS != here.position
        ):
            raise ValueError("Missing speech payload")
        audio = data[stop : stop + header["audioSize"]]
        a.update(audio)
        rgb.update(got.frames.tobytes())
        committed += data[stop + len(audio) :]
        here = child
    expected = end // FS + 32
    arrived = 0
    decoded_prefix = hashlib.sha256()
    for pic in decoded(committed):
        if arrived < end // FS:
            decoded_prefix.update(pic.tobytes())
        arrived += 1
    rebuilds = getattr(bank, "rebuilds", 0)
    if arrived != expected or rebuilds != int(
        mode == "compact" and (end - BOOT) % (2 * HALF) != 0
    ):
        raise ValueError("Lost or duplicated speech video or unexpected restore")
    core = getattr(bank, "base", bank)
    checks = (
        idle,
        decoded_prefix.digest(),
        a.digest(),
        rgb.digest(),
        signature(core.saved[here]),
    )
    return checks, {
        "method": mode,
        "tick": end // FS,
        "first": costs[0],
        "next_ms": costs[1],
        "rebuilds": rebuilds,
        "decoded": arrived,
        "wire": len(committed),
        "lead_ms": sum(s["render_ms"] + s["encode_ms"] for s in steps),
    }


def guard(table, mode="hot"):
    bank = start(table, mode)
    a, req = quiet(bank.session, Edge(0, 0), 1)
    stop = threading.Event()
    stop.set()
    test = [
        (replace(req, session=object()), ValueError),
        (replace(req, stop=stop), RenderAborted),
    ]
    for bad, error in test:
        try:
            bank.render(a, bad)
        except error:
            continue
        raise ValueError("Foreign or stopped request accepted")
    if bank.hits or bank.base.renderer is not None:
        raise ValueError("Invalid request altered startup")
    model = table.source
    original = model.prompt_contexts
    try:
        model.prompt_contexts = dict(
            original, quiet=tuple(t.clone() for t in original["quiet"])
        )
        try:
            bank.render(a, req)
        except ValueError:
            pass
        else:
            raise ValueError("Reused another prompt")
    finally:
        model.prompt_contexts = original
    current = bank.render(a, req)
    want = table.data[0].pixels[0][0, 0, 0].copy()
    if mode == "sealed":
        if bank.base.renderer is not None:
            raise ValueError("Unexpected eager cursor")
        for array in (current[0].frames, current[0].code.last):
            try:
                array.flags.writeable = True
            except ValueError:
                continue
            raise ValueError("Quiet frame became mutable")
    else:
        current[0].frames[0, 0, 0] ^= 255
    if not np.array_equal(table.data[0].pixels[0][0, 0, 0], want):
        raise ValueError("Caller modified shared video")
    # A single changed sample, even at the far end of lookahead, or a
    # cancelled epoch disables further entry. No shortcut after a miss.
    from .prefix import eligible

    a, req = quiet(bank.session, req.children[0], 3)
    if not eligible(a, req) or any(
        eligible(changed, req)
        for changed in (
            replace(a, epoch=1),
            replace(a, response_id="speech"),
            replace(a, lookahead=np.append(a.lookahead[:-1], np.int16(1))),
            replace(a, pcm=np.append(a.pcm[:-1], np.int16(1))),
        )
    ):
        raise ValueError("Missing guard")
    fresh = replace(a, epoch=2)
    bank.render(fresh, req)
    if bank.hits != 1 or bank.tip is not None:
        raise ValueError("Unexpected reuse after cancellation")


def run(b, graphs, who, source):
    f.session(b, who, 12029)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    table, prime = f.timed(Opening, b, graphs, who)
    mem = usage(table)
    guard(table)
    rng = random.Random(9136)
    modes = list(TREATMENTS)
    for repeat in range(REPETITIONS):
        rng.shuffle(modes)
        hashes = set()
        records = []
        for mode in modes:
            bank, _, _, wire, rows = produce(table, mode, table.end)
            hashes.add(hashlib.sha256(wire).digest())
            records.extend(dict(r, repeat=repeat, key=who) for r in rows)
            del bank
        if len(hashes) != 1:
            raise ValueError("The compressed prefix changed")
        for r in records:
            f.append("requests.jsonl", dict(r, pixels=True, coded=True))
        print(who, "prefix", repeat, f.check_temp(), flush=True)
    cuts = list(range(25, 26 + 32 * PAIRS, 16))
    rng.shuffle(cuts)
    for tick in cuts:
        rng.shuffle(modes)
        results = [branch(table, m, tick * FS, source) for m in modes]
        base = {row["method"]: check for check, row in results}["direct"]
        for checks, row in results:
            flags = dict(
                zip(
                    ["quiet", "decoded_prefix", "audio", "speech", "cursor"],
                    (x == y for x, y in zip(base, checks, strict=True)),
                    strict=True,
                )
            )
            f.append("branches.jsonl", dict(key=who, **row, **flags))
            if not all(flags.values()):
                raise ValueError("Divergent continuation")
        print(who, "branch", tick, f.check_temp(), flush=True)
        time.sleep(0.5)
    f.append(
        "storage.jsonl",
        dict(key=who, prime=prime, peak=torch.cuda.max_memory_allocated(), **mem),
    )


@torch.inference_mode()
def main(run_trial=run, methods=TREATMENTS, *, repeats=REPETITIONS):
    p = argparse.ArgumentParser()
    streaming_options(p)
    args = p.parse_args()
    d = shifted(cases()[0], 0)
    source = pcm(d)[(d["offset"] + d["restart"]) * FS :]
    names = ["call07", "call02"]
    f.write(
        "protocol.json",
        dict(
            arms=methods,
            pairs=PAIRS,
            repeats=repeats,
            people=names,
            **vars(args),
            sources={i.name: digest(i) for i in Path(__file__).parent.glob("*.py")},
        ),
    )
    b = f.start()
    with f.sampler(b, 2):
        f.fresh(b, names[0], 12029)
        graphs = streaming(args)
        graphs.prime(b)
        before = thermal.sample()
        for who in names:
            run_trial(b, graphs, who, source)
            gc.collect()
            torch.cuda.empty_cache()
    f.write(
        "complete.json",
        dict(thermal_us=thermal.verify(before, thermal.sample()), **graphs.stats()),
    )


if __name__ == "__main__":
    main()
