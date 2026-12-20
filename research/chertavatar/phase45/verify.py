"""Compare matched four-step renderers on one GPU with no private inputs."""

import argparse
import hashlib
import json
import time

import numpy as np


def audio(blocks):
    # A deterministic tone between two quiet intervals exercises cue changes.
    # The tone is for parity checks only. It says nothing about speech quality.
    fs = 48000
    pcm = np.zeros((32 * blocks + 7) * (fs // 25), dtype=np.int16)
    t = np.arange(2 * fs) / fs
    tone = 4096 * np.sin(2 * np.pi * 180 * t)
    # Revisit both cue changes in longer runs, without changing the six-block case.
    for offset in range(fs, len(pcm), 6 * 32 * (fs // 25)):
        target = pcm[offset : offset + len(tone)]
        target[:] = tone[: len(target)]
    return pcm


def engine(backend, width, *, compact=False):
    from phase3.graphs import GraphEngine
    from phase3.pixels import PixelFusion
    from phase3.rms import ExactNorm
    from phase4.deferred import install

    graph = GraphEngine(
        projected=False,
        norm=ExactNorm(rotate=True),
        shared=True,
        group_rows=True,
        affine=True,
        av_rows=True,
        workspace=True,
        reuse_history="single",
        schedule=True,
        prepared_audio="graph",
        cue_cache=True,
        normalized_text=True,
        swap_cues=not compact,
    )
    graph.window = width
    graph.pixels = PixelFusion()
    if width == 16:
        warm_decoder(backend, graph)
    if compact:
        from .resident import SingleBank

        SingleBank().prime(graph, backend)
    else:
        graph.prime(backend, reclaim=True)
    if width == 16:
        install(graph)
    return graph


def warm_decoder(b, graph):
    """Qualify the decoder before graph pools compete with its FP32 reference."""
    import gc

    import fixed as f
    import torch

    from phase3.engine import Engine, Renderer

    saved = f.take(b)
    eager = Engine()
    eager.pixels = graph.pixels
    try:
        pcm = np.full(23 * f.FS, 1024, dtype=np.int16)
        for trim in (False, True):
            f.put(b, saved)
            renderer = Renderer(b, engine=eager, trim=trim)
            for _ in range(2):
                renderer.render(pcm, 1, "speaking")
            f.put(b, saved)
            Renderer(b, engine=eager, trim=trim).render(np.zeros_like(pcm), 1, "quiet")
        torch.cuda.synchronize()
    finally:
        f.put(b, saved)
    del renderer
    gc.collect()
    torch.cuda.empty_cache()


def digest(state):
    import fixed as f

    position, chunk, rng, sound, sink, history, cue = state
    return (
        position,
        chunk,
        f.hasharr(rng),
        f.hasharr(sound),
        *(f.hasharr(item) for pair in (sink, history) for item in pair),
        str(cue),
    )


def block(b, saved, data, start, width, graph):
    import fixed as f
    import torch
    from research.chertavatar.phase2.windows import WindowRenderer

    from phase3.engine import Renderer

    f.put(b, saved)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    if width == 32 and graph is None:
        frames = f.gen(b, f.feed(data, start, width)).frames
    else:
        renderer = (
            WindowRenderer(b)
            if graph is None
            else Renderer(b, engine=graph, trim=False)
        )
        frames = renderer.render(data[: (width + 7) * f.FS], 2, None)
        if width == 16:
            tail = renderer.render(data[width * f.FS :], 2, None)
            frames = np.concatenate((frames, tail))
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - begin)
    if b.position != (f.START + start + 32) * f.FS or not f.exact(b.sink, saved[4]):
        raise ValueError("Unexpected clock or modified reference")
    return f.take(b), frames, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("whole", "split", "compact"),
        help="compact uses the split renderer with a single active prompt bank",
    )
    parser.add_argument(
        "--blocks", type=int, choices=range(4, 33), default=6, metavar="4..32"
    )
    args = parser.parse_args()

    import fixed as f
    import torch

    from phase3 import thermal

    width = 32 if args.mode == "whole" else 16
    data = audio(args.blocks)
    b = f.start(teacher_only=True)
    with torch.inference_mode(), f.sampler(b, 4):
        initial = f.fresh(b, "call02", 313743)
        # Keep the eager decoder's large temporary allocations out of the
        # graph pool. Retain only digests while replaying the second pass.
        before = thermal.sample()
        reference = []
        changes = []
        times = {"eager": [], "graph": []}
        g = None
        for name, samples in times.items():
            f.put(b, initial)
            torch.cuda.empty_cache()
            if name == "graph":
                g = engine(b, width, compact=args.mode == "compact")
            block(b, initial, data[: 39 * f.FS], 0, width, g)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start_count = g.replays if g else 0
            state = initial
            for i in range(args.blocks):
                start = i * 32
                pcm = data[start * f.FS : (start + 39) * f.FS]
                prior = g.slots.switches if g else 0
                state, frames, ms = block(b, state, pcm, start, width, g)
                if g:
                    changes.append(g.slots.switches - prior)
                samples.append(ms)
                signature = (f.hasharr(frames), digest(state))
                if g is None:
                    reference.append(signature)
                elif signature != reference[i]:
                    raise ValueError(f"RGB or saved state mismatch on block {i}")
                time.sleep(0.38)
            del state, frames
        if g.replays - start_count != args.blocks * 4 * (32 // width):
            raise ValueError("Not every evaluation used the captured graph")
        if args.mode == "compact" and g.slots.checks != 3 * 192 * 4:
            raise ValueError("Incomplete quiet/onset/speaking projection check")
        counters = thermal.verify(before, thermal.sample())
        report = {
            "mode": args.mode,
            "exact": args.blocks,
            "block_ms": times,
            "medians_ms": {
                key: float(np.median(value)) for key, value in times.items()
            },
            "graph_peak_bytes": torch.cuda.max_memory_allocated(),
            "prompt_bytes": g.stats()["text_bytes"],
            "switches": sum(changes),
            "switches_by_block": changes,
            "p95_ms": {k: float(np.percentile(v, 95)) for k, v in times.items()},
            "thermal_counters": counters,
            "pcm_sha256": f.hasharr(data),
            "trace_sha256": hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
            "checked_projections": getattr(g.slots, "checks", 0),
        }
        print(report)
        f.write("complete.json", report)


if __name__ == "__main__":
    main()
