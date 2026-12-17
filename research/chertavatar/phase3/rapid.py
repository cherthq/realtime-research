"""Within-session factorial ablation. Check outputs before accepting speedups."""

import argparse
import gc
import random

import fixed as f
import torch
from inputs import cases
from phase1_sweep import shifted

from . import thermal
from .bench import capture
from .condition import InactiveChannel, ReferenceChannel
from .engine import Renderer
from .graphs import GraphEngine
from .rms import ExactNorm

ARMS = {
    "graph": (False, False),
    "text": (False, True),
    "fuse": (True, False),
    "together": (True, True),
    "fold": (True, True),
    "rotary": (True, True),
    "all": (True, True),
    "shared": (True, True),
    "groups": (True, True),
    "dynamic": (True, False),
    "staged": (True, True),
    "swap": (True, True),
    "within": (True, True),
    "affine": (True, True),
    "avrows": (True, True),
    "schedule": (True, True),
    "channel": (True, True),
    "inactive": (True, True),
    "scratch": (True, True),
    "pixels": (True, True),
    "plain": (True, True),
    "mixed": (True, True),
    "single": (True, True),
}


class WithinWindow(GraphEngine):
    """Ablate self K/V reuse between two evaluations of *one* window.

    The prefix and suffix see different matrix shapes. Each first evaluation
    therefore records its own projections. Never carry them to the next
    window, or substitute one cross-modal noise level for another. This is
    a diagnostic. Reusing a mathematically equal tensor can still change
    the final RGB if the GEMM on the remaining rows rounds differently.
    """

    def prepare(self, cache, key, left, q, k, v):
        step, index = key
        if index % 4 >= 2:
            return q, k, v
        if step == 0:
            self.pending[index] = k[:, :left], v[:, :left]
            return q, k, v
        previous_k, previous_v = self.pending[index]
        return q, torch.cat([previous_k, k], 1), torch.cat([previous_v, v], 1)

    def compute(self, step, run, video, audio, cache, prefix, result):
        if not step:
            self.pending = {}
            outputs = run(video, audio, cache, prefix, result)
            if len(self.pending) != 96:
                raise ValueError("Incomplete self-attention history")
            if self.capturing:
                # Graph 1 reads graph 0's buffers, which must stay alive
                # after Python returns from recording each branch.
                self.branches[prefix is not None].hold = self.pending
            return outputs
        original = []
        try:
            for block in cache.block_caches:
                for name in (
                    "video_self_history",
                    "audio_self_history",
                    "video_self_history_pe",
                    "audio_self_history_pe",
                ):
                    original.append((block, name, getattr(block, name)))
                    setattr(block, name, None)
            return run(video, audio, cache, prefix, result)
        finally:
            for block, name, value in original:
                setattr(block, name, value)
            self.pending = {}


def release():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=list(ARMS), default=list(ARMS)[:4])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--pace", action="store_true")
    p.add_argument("--group-rows", action="store_true")
    args = p.parse_args()
    cues = bool(set(args.methods) & {"dynamic", "staged", "swap"})
    if (
        cues
        and set(args.methods) not in ({"dynamic", "staged"}, {"staged", "swap"})
        or args.group_rows
        and not cues
    ):
        p.error("Compare dynamic and staged separately from fixed text")
    if not 1 <= args.repeats <= 4:
        raise ValueError("Require bounded repetitions")
    b = f.start()
    which = cases()
    norm = ExactNorm() if any(ARMS[a][0] for a in args.methods) else None
    f.write(
        "protocol.json",
        {**vars(args), "cases": [0, 1]},
    )
    n = 0
    pixels = None
    if "pixels" in args.methods:
        from .pixels import PixelFusion

        pixels = PixelFusion()
    before = thermal.sample() if args.pace else None
    with f.sampler(b, 2):
        initial = {
            i: (f.fresh(b, d["who"], d["seed"]), b.reference)
            for i, d in enumerate(which[:2])
        }
        for rep in range(args.repeats):
            order = list(args.methods)
            random.Random(736).shuffle(order)
            if rep % 2:
                order.reverse()
            for name in order:
                use, txt = ARMS[name]
                release()
                f.put(b, initial[0][0])
                b.reference = initial[0][1]
                history = name if name in ("plain", "mixed", "single") else None
                grouped = bool(history) or name in (
                    "groups",
                    "within",
                    "affine",
                    "avrows",
                    "schedule",
                    "channel",
                    "inactive",
                    "scratch",
                    "pixels",
                )
                shared = grouped or name == "shared"
                if use:
                    norm.rotate = cues or shared or name in ("rotary", "all")
                engine_cls = WithinWindow if name == "within" else GraphEngine
                engine = engine_cls(
                    norm=norm if use else None,
                    freeze_text=txt and not cues,
                    cue_cache=name in {"staged", "swap"},
                    swap_cues=name == "swap",
                    normalized_text=shared or name in ("fold", "all", "staged", "swap"),
                    shared=cues or shared,
                    group_rows=args.group_rows or grouped,
                    affine=name
                    in ("affine", "avrows", "schedule", "channel", "inactive"),
                    schedule=name == "schedule",
                    av_rows=name == "avrows",
                    workspace=name == "scratch",
                    reuse_history=history,
                )
                _, ms = f.timed(engine.prime, b)
                c = engine.stats()["text_bytes"]
                print("prime", name, ms, c, flush=True)
                f.append("setup.jsonl", {"method": name, "prime": ms, "text": c})
                if norm:
                    f.write(
                        "normalization.json",
                        {str(k): v for k, v in norm.counts.items()},
                    )
                for i in (0, 1):
                    h, b.reference = initial[i]
                    b.seed = which[i]["seed"]
                    d = shifted(which[i], 8 * rep)
                    channel = None
                    if name == "channel":
                        channel = ReferenceChannel(engine.model)
                    elif name == "inactive":
                        channel = InactiveChannel(engine.model)
                    for warm in (True, False):
                        f.put(b, h)
                        times = capture(
                            b,
                            d,
                            Renderer(b, engine=engine, gain=1.0, channel=channel),
                            name,
                            1 if warm else 5,
                            warm,
                            period_ms=1280 if args.pace else 0,
                            cue_trial=cues,
                            pixels=pixels if name == "pixels" else None,
                        )
                    print(
                        rep,
                        name,
                        i,
                        round(sum(times) / 5, 1),
                        f.check_temp(),
                        flush=True,
                    )
                    if channel is not None:
                        f.append(
                            "channel.jsonl", {"rep": rep, "case": i, **channel.stats()}
                        )
                    n += 1
                if engine.embedding_cache is not None:
                    f.append(
                        "schedule.jsonl", {"rep": rep, **engine.embedding_cache.stats()}
                    )
                if cues:
                    f.append(
                        "cues.jsonl", {"method": name, "rep": rep, **engine.stats()}
                    )
                    if engine.eager or (
                        name in {"staged", "swap"} and engine.slots.switches < 2
                    ):
                        raise ValueError("Did not exercise the cue transition path")
                del engine
    if norm:
        f.write("normalization.json", {str(k): v for k, v in norm.counts.items()})
    if pixels:
        f.write("pixels.json", pixels.summary())
    change = thermal.verify(before, thermal.sample()) if before is not None else None
    f.write("complete.json", {"clips": n, "thermal_us": change})


if __name__ == "__main__":
    main()
