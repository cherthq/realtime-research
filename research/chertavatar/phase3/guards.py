"""GPU invariants for graph scratch, immutable prefixes and alternative tails."""

import argparse
import threading

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm, shifted
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.proof import compare, footprint

from .engine import Renderer


def measured_bytes(checkpoint):
    # The GPU replay adds banks dynamically to the vendor dataclass.
    # Traverse them explicitly in the same pass to avoid double-counting.
    return footprint(
        (
            checkpoint,
            getattr(checkpoint.cache, "video_bank", None),
            getattr(checkpoint.cache, "projections", None),
        )
    )


def check(b, graphs, h, d):
    f.put(b, h)
    stream = Renderer(b, engine=graphs, gain=1.0)
    x = pcm(d)
    t = d["offset"] + d["restart"]
    speech = x[t * f.FS : (t + 23) * f.FS].copy()
    quiet = np.zeros_like(speech)
    assert np.any(speech) and len(speech) == 23 * f.FS
    front, tail, end = stream.render(quiet, 1, "speaking", idle_pair=True)
    mid = stream.cursor
    context = mid.decoder_context.clone()
    assert end.position == mid.position + 16 * f.FS
    assert not torch.equal(context, end.decoder_context)
    base = stream.render(speech, 2, "speaking")
    expected = stream.cursor
    assert not np.array_equal(tail, base)
    if graphs.cue_cache:
        original = b.prompt_contexts["speaking"]
        previous = graphs.eager
        try:
            b.prompt_contexts["speaking"] = tuple(t.clone() for t in original)
            stream.restore(mid)
            assert np.array_equal(stream.render(speech, 2, "speaking"), base)
            assert graphs.eager == previous + 2
        finally:
            b.prompt_contexts["speaking"] = original
        for profile in ("quiet", "onset", "speaking"):
            stream.restore(mid)
            candidate = stream.render(speech, 2, profile)
            f.put(b, h)
            direct = Renderer(b, gain=1.0)
            direct.render(quiet, 1, "speaking")
            assert np.array_equal(candidate, direct.render(speech, 2, profile))
            compare(stream.cursor.state, direct.cursor.state)
    # Overwrite graph scratch from unrelated inputs and prompts on both
    # halves, including a continuation past a speculative listening block.
    stream.restore(end)
    stream.render(speech, 3, "quiet")
    stream.render(quiet, 3, "quiet")
    stream.restore(mid)
    stop = threading.Event()
    stop.set()
    try:
        stream.render(speech, 2, "speaking", stop=stop)
        raise AssertionError("Cancelled step produced a frame")
    except RenderAborted:
        assert stream.cursor is mid
        compare(f.take(b), mid.state)
    after = stream.render(speech, 2, "speaking")
    assert np.array_equal(base, after)
    compare(expected.state, stream.cursor.state)
    assert torch.equal(context, mid.decoder_context)
    assert torch.equal(expected.decoder_context, stream.cursor.decoder_context)
    # With and without pairing, the same silent prefix is irreversible.
    f.put(b, h)
    fresh = Renderer(b, engine=graphs, gain=1.0)
    assert np.array_equal(fresh.render(quiet, 1, "speaking"), front)
    assert np.array_equal(fresh.render(speech, 2, "speaking"), base)
    compare(expected.state, fresh.cursor.state)
    try:
        fresh.restore(mid)
        raise AssertionError("Accepted another session's checkpoint")
    except ValueError:
        pass
    # A fresh eager execution must agree to all bytes after graph replay.
    f.put(b, h)
    eager = Renderer(b, gain=1.0)
    assert np.array_equal(eager.render(quiet, 1, "speaking"), front)
    eager_spoken = eager.render(speech, 2, "speaking")
    assert np.array_equal(eager_spoken, base)
    compare(expected.state, eager.cursor.state)
    f.append(
        "guards.jsonl",
        {
            "key": d["key"],
            "state_bytes": measured_bytes(mid),
            "tail_sha": f.hasharr(base),
            "idle_sha": f.hasharr(tail),
            "context_bytes": footprint(mid.decoder_context),
            "prefix_exact": True,
            "cancel_restored": True,
            "repeat_exact": True,
            "eager_exact": True,
            "foreign_rejected": True,
        },
    )


def check_quarters(b, graphs, h, d, *, draft=False, variable=False):
    """Cancel and replace at every saved quarter after overwriting scratch."""
    from .engine import Engine

    f.put(b, h)
    t = d["offset"] + d["restart"]
    width = 19 if variable else 15
    source = pcm(d)[t * f.FS : (t + width) * f.FS].copy()
    silence = np.zeros_like(source)
    assert len(source) == width * f.FS and np.any(source[: 15 * f.FS])

    def prepare(engine):
        r = Renderer(b, engine=engine, gain=1.0, quarter_fill=method)
        if variable:
            from phase4.quarter_input import BUDGETS, attach

            attach(r, BUDGETS["startMore"], [0] * 4)
        return r

    def quiet(r):
        return silence[: (8 + r.look) * f.FS]

    engine = Engine()
    engine.window = 8
    engine.query_extent = getattr(graphs, "query_extent", None)
    method = "qDraft" if draft else None
    stream = prepare(graphs)
    saved = [stream.cursor]
    idle = []
    for _ in range(4):
        idle.append(stream.render(quiet(stream), 1, "speaking"))
        saved.append(stream.cursor)
    assert [c.position for c in saved] == [h[0] + v * 8 * f.FS for v in range(5)]
    contexts = [c.decoder_context.clone() for c in saved[1:]]
    if draft:
        assert [c.decoder_draft is not None for c in saved] == [
            False,
            True,
            True,
            False,
            False,
        ]
        snapshot = saved[1].decoder_draft.codes.clone()
        assert saved[1].decoder_draft is saved[2].decoder_draft
    if variable:
        idle.append(stream.render(quiet(stream), 1, "speaking"))
    stream.render(source[: (8 + stream.look) * f.FS], 2, "speaking")
    for n in (4, 3, 1, 2) if variable else (3, 1, 2):
        mid = saved[n]
        # Choose the expected length independently of the restored cursor.
        speech = source[: (width if n == 4 else 15) * f.FS]
        if draft:
            assert torch.equal(snapshot, saved[1].decoder_draft.codes)
            stream.restore(mid)
            assert np.array_equal(stream.render(quiet(stream), 1, "speaking"), idle[n])
        assert torch.equal(mid.decoder_context, contexts[n - 1])
        stop = threading.Event()
        stop.set()
        stream.restore(mid)
        try:
            stream.render(speech, 2, "speaking", stop=stop)
        except RenderAborted:
            assert stream.cursor is mid
            compare(f.take(b), mid.state)
        else:
            raise AssertionError("Cancelled quarter returned a frame")
        changed = stream.render(speech, 2, "speaking")
        after = stream.cursor
        assert not np.array_equal(changed, idle[n])
        assert after.decoder_draft is None
        stream.restore(mid)
        repeated = stream.render(speech, 2, "speaking")
        assert np.array_equal(repeated, changed)
        compare(after.state, stream.cursor.state)
        # Unknown profile goes through eager execution. Graph addresses may
        # now contain another epoch and a different prefix length.
        stream.restore(mid)
        old = graphs.eager
        eager = stream.render(speech, 2, "quiet")
        assert graphs.eager == old + 2
        f.put(b, h)
        raw = prepare(engine)
        for front in idle[:n]:
            assert np.array_equal(raw.render(quiet(raw), 1, "speaking"), front)
        prev = raw.cursor
        assert np.array_equal(raw.render(speech, 2, "speaking"), changed)
        compare(after.state, raw.cursor.state)
        assert torch.equal(raw.cursor.decoder_context, after.decoder_context)
        raw.restore(prev)
        assert np.array_equal(eager, raw.render(speech, 2, "quiet"))
        try:
            raw.restore(mid)
        except ValueError:
            pass
        else:
            raise ValueError("Accepted a foreign quarter")
        f.append(
            "parts.jsonl",
            {
                "key": d["key"],
                "tick": 8 * n,
                "input_ticks": len(speech) // f.FS,
                "state_bytes": measured_bytes(mid),
                "agreement": True,
                "prefix": f.hasharr(np.concatenate(idle[:n])),
                "output": f.hasharr(changed),
            },
        )


@torch.inference_mode()
def main():
    from .graphs import streaming, streaming_options

    cli = argparse.ArgumentParser()
    streaming_options(cli)
    cli.add_argument("--quarters", action="store_true")
    cli.add_argument("--draft", action="store_true")
    cli.add_argument("--predict-rest", action="store_true")
    cli.add_argument("--variable-right", action="store_true")
    args = cli.parse_args()
    if args.variable_right and not args.predict_rest:
        cli.error("Variable lookahead requires a refreshed draft")
    if args.draft and not args.quarters:
        cli.error("--draft needs --quarters")
    if args.quarters and not (args.workspace and args.freeze_text):
        cli.error("Quarter proof requires fixed prompt and shared scratch")
    graphs = streaming(args)
    if args.quarters:
        graphs.window = 8
    if args.predict_rest:
        if args.draft or not args.quarters:
            cli.error("Use the refreshed estimates only on quarter boundaries")
        from phase4.provisional import forecast

        graphs.query_extent = forecast
    f.write("protocol.json", vars(args))
    b = f.start()
    from . import thermal

    before = thermal.sample()
    with f.sampler(b, 2):
        for i, d in enumerate(cases()[:4]):
            h = f.fresh(b, d["who"], d["seed"])
            if not i:
                graphs.prime(b)
            if args.quarters:
                check_quarters(
                    b,
                    graphs,
                    h,
                    shifted(d, 0),
                    draft=args.draft,
                    variable=args.variable_right,
                )
            else:
                check(b, graphs, h, shifted(d, 0))
            print(d["key"], f.check_temp())
    if graphs.workspace and (
        not graphs.workspace.hits or not graphs.workspace.restores
    ):
        raise AssertionError("Expected both reuse and restore")
    if not graphs.replays or (graphs.freeze_text and not graphs.eager):
        raise AssertionError("Did not exercise the expected paths")
    f.write(
        "complete.json",
        {
            "branches": 16 if args.variable_right else 12 if args.quarters else 4,
            "thermal_us": thermal.verify(before, thermal.sample()),
            **graphs.stats(),
        },
    )


if __name__ == "__main__":
    main()
