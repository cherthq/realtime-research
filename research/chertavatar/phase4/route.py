"""Run a quiet prompt on only the mouth queries that can use it.

Two fixed 3 x 3 groups fit one CUDA graph. Everything else, including the
ordinary text read at those same sites, stays live. This is for the 512
research renderer with a serialized GPU owner and independent checkpoints.
"""

import argparse
from collections import Counter
from functools import partial
from weakref import ref

import numpy as np

from phase3.regions import GAINS, maps

from .phaseangle import RESTART

# The ordinary engine participates on both sides of the controlled tests.
# The two suffixes distinguish a full pass and a per-packet decision.
ROUTES = {
    "plain": ("plain", False),
    "dense": ("dense", False),
    "gather": ("gather", False),
    "dispatch": ("dense", True),
    "routed": ("gather", True),
}


def indices(region):
    positions = np.flatnonzero(maps(region)["mouthCue"])
    if len(positions) != 9:
        raise ValueError("Expected one three by three mouth mask")
    return np.concatenate((positions, positions + 192)).astype(np.int64)


def choose(method, profile, code):
    if profile not in ("quiet", "speaking", "onset") or not 0 <= code <= 3:
        raise ValueError("Unknown timing state")
    graph, bypass = ROUTES[method]
    return "plain" if bypass and (profile == "quiet" or not code) else graph


def compact(*, per_tick=False):
    import torch

    from phase3.interval_cues import RegionCue, section

    class MouthRows(RegionCue):
        def __init__(self, device):
            super().__init__(device)
            self.rows = torch.arange(18, device=device)
            self.weight = self.mask.new_zeros((1, 18, 1))

        def locate(self, rows):
            if rows.shape != self.rows.shape or rows.dtype != torch.long:
                raise ValueError("Use indices for both mouth regions")
            self.rows.copy_(rows)

        def select(self, profile):
            if self.pending_name not in (None, "joint0", "mouthCue", *GAINS):
                raise ValueError("Cannot discard an active location outside the mouth")
            super().select(profile)
            self.weight.copy_(self.mask.view(1, -1, 1).index_select(1, self.rows))

        def wrap(self, original, quiet_k, quiet_v):
            def read(q, k, v, heads, mask=None):
                if (
                    mask is not None
                    or q.ndim != 3
                    or q.size(0) != 1
                    or k.shape != quiet_k.shape
                    or v.shape != quiet_v.shape
                    or q.dtype != quiet_k.dtype
                    or v.dtype != quiet_v.dtype
                ):
                    raise ValueError("Unsupported projected text layout")
                base = original(q, k, v, heads, mask)
                active = section(q.size(1))
                small = q[:, active].index_select(1, self.rows)
                if per_tick:
                    # One sequence per tick. Shares K/V storage. On the measured
                    # H100 this preserves the split-KV rounding of the full read.
                    qs = small.reshape(2, 9, small.shape[-1])
                    quiet = original(
                        qs,
                        quiet_k.expand(2, -1, -1),
                        quiet_v.expand(2, -1, -1),
                        heads,
                        None,
                    ).reshape_as(small)
                else:
                    quiet = original(small, quiet_k, quiet_v, heads, None)
                target = base[:, active]
                old = target.index_select(1, self.rows)
                mixed = torch.lerp(old.float(), quiet.float(), self.weight)
                update = torch.where(self.weight > 0, mixed.to(old.dtype), old)
                target.index_copy_(1, self.rows, update)
                return base

            return read

    return MouthRows


class PacketRoute:
    """All three graphs have identical embedding, audio and decoder paths.

    Keep the default for operations outside the transformer. A saved prefix
    belongs to a checkpoint, irrespective of the graph that produced it.
    On changing graphs the destination Workspace must acquire the prefix
    using the ordinary restore path. Never route on CUDA values.
    """

    def __init__(self, graphs, method, masks, query_rows, log):
        self.graphs = graphs
        self.method = method
        self.owner = graphs["plain"]
        self.selected = None
        self.pending = None
        self.log = log
        kind, _ = ROUTES[method]
        self.cue = graphs[kind].interval_cue
        if self.cue is not None:
            self.cue.regions = masks
            if kind == "gather":
                self.cue.locate(query_rows)

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def stage(self, observed):
        if self.pending is not None:
            raise RuntimeError("Previous cue not consumed")
        if self.cue is None:
            self.pending = 0
        else:
            self.cue.stage("mouthCue", observed.reshape(23, 1920))
            self.pending = self.cue.pending[0]

    def select(self, b, profile):
        if self.pending is None:
            raise RuntimeError("Missing current audio")
        profile = b.warm_profile or profile
        kind = choose(self.method, profile, self.pending)
        self.selected = self.graphs[kind]
        self.log.append((profile, self.pending, kind))
        self.pending = None
        if self.cue is not None and kind == "plain":
            # Consume metadata even on a miss. No CUDA graph can read this mask.
            self.cue.pending_name = None
            self.cue.pending = (0, 0.0)
        self.selected.select(b, profile)
        if not self.selected.eligible:
            raise ValueError("Cannot change text or schedule during routing")

    def execute(self, *args, **kwargs):
        if self.selected is None:
            raise RuntimeError("No graph for this packet")
        return self.selected.execute(*args, **kwargs)


class TestRoutes:
    methods = tuple(ROUTES)
    natural = True

    def __init__(self):
        self.events = []
        self.table = {}
        self.graphs = {}
        self.cost = {}
        self.per_tick = False

    def prime(self, b, args):
        import fixed as f
        import torch

        from phase3.graphs import streaming
        from phase3.interval_cues import RegionCue

        self.per_tick = not args.pilot
        for name, ctor in (
            ("plain", None),
            ("dense", RegionCue),
            ("gather", compact(per_tick=not args.pilot)),
        ):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            start = torch.cuda.memory_allocated()
            g = streaming(args)
            if ctor:
                g.interval_cue = ctor(b.device)
            _, ms = f.timed(
                partial(g.prime, b, reclaim=True, text_owner=self.graphs.get("plain"))
            )
            self.cost[name] = (torch.cuda.memory_allocated() - start, ms)
            self.graphs[name] = g
        self.engine = self.graphs["plain"]

    def observe(self, b):
        from phase3.lip_attention import LipAudio

        LipAudio(b).check_layout(b)

    def load(self, data, who):
        self.current = who
        return {"cells": 9}

    def stage(self, arm):
        import torch

        from phase3.lip_attention import location

        name = self.current.rsplit("-", 1)[1]
        if name not in self.table:
            pos = location(name)
            device = self.b.device
            self.table[name] = (
                self.graphs["dense"].interval_cue.materialize(pos),
                torch.tensor(indices(pos), device=device),
            )
        log = []
        self.events.append((self.current, arm, log))
        return PacketRoute(self.graphs, arm, *self.table[name], log)

    def configure(self, runner, arm):
        method = runner.render.__func__

        def render(p, pcm, *args, **kwargs):
            obj = p()
            obj.engine.stage(pcm)
            return method(obj, pcm, *args, **kwargs)

        runner.render = partial(render, ref(runner))

    def verify(self):
        import fixed as f

        counts = Counter()
        for i, (key, arm, log) in enumerate(self.events):
            if i < len(self.methods):
                if len(log) != 2:
                    raise ValueError("Missing warmup")
                continue
            counts[arm] += len(log)
            f.append("routes.jsonl", {"key": key, "method": arm, "decisions": log})
        return {"prime": self.cost, "calls": dict(counts), "per_tick": self.per_tick}


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if (
        not args.cue_cache
        or args.freeze_text
        or args.swap_cues
        or (f.WIDTH, f.HEIGHT) != (512, 384)
    ):
        p.error("Requires shared frozen 512 cue projections")
    args.family = "sparse8" if args.pilot else "sparse32"
    # Used only for paired arm order. Input seeds are in shifted(cases()).
    args.seed = 12879 if args.pilot else 19403
    args.seed_offset = 86203
    args.cases = list(range(8))
    args.shifts = list(RESTART[:1] if args.pilot else RESTART)
    args.period_ms = 1280
    args.rest_ms = 500
    with torch.inference_mode():
        execute(args, TestRoutes())


if __name__ == "__main__":
    main()
