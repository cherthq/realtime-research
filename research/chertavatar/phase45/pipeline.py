"""Keep a separate static address for each step, update on a true cue switch.

On a non-default stream, bring back only the *later* solver projections
while the first solver evaluation computes. Never update in the middle
of a packet. Single serialized renderer with synchronized cancellation.
The pinned banks are immutable after their initial round-trip check.
"""

from pathlib import Path
from unittest.mock import patch

import torch

from .resident import same, size

SPLITS = {"overlap1": 1, "overlap2": 2, "overlap3": 3}
MODES = ("warm", "cold", "serial", "late2", "late1", *SPLITS)


def reserve(count):
    available = (
        int(
            next(
                x.split()[1]
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    if available < 2 * count or count > 14 * 2**30:
        raise RuntimeError("Insufficient RAM for private prompt banks")


def pack(targets):
    first = targets[0]
    if any(
        x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device != first.device
        for x in targets
    ):
        raise ValueError("Expected contiguous BF16 rows")
    buf = torch.empty(
        size(targets) // 2, dtype=first.dtype, device="cpu", pin_memory=True
    )
    views = buf.split([x.numel() for x in targets])
    for src, dst in zip(targets, views, strict=True):
        dst.copy_(src.reshape(-1), non_blocking=True)
    return buf


class Pipeline:
    """The graph still consumes the original KV layout at each solver level."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Unknown staging mode")
        self.mode = mode
        self.first = {"cold": 0, "late2": 2, "late1": 3, **SPLITS}.get(mode, 1)
        self.armed = False
        self.request = None
        self.submitted = 0
        self.profile = "speaking"
        self.switches = 0
        self.checks = 0
        self.bytes = 0
        self.pending = {}

    def allocate(self, cache, profiles, *, swap):
        names = list(profiles)
        if set(profiles) != {"speaking", "quiet", "onset"} or not swap:
            raise ValueError("Expected exactly three prompt profiles")
        sources = cache.projections
        if len(sources) != 192 or any(p.steps != 4 or not p.frozen for p in sources):
            raise ValueError("Unexpected sampler")

        def tensors(s, name):
            return [p.outputs[name, s] for p in sources]

        self.stream = torch.cuda.Stream()
        self.logical = cache.bytes
        self.stash = {}
        self.slots = {}
        self.device_bytes = 0
        self.pinned = 0
        reserve(self.logical * (4 - self.first) // 4)
        if self.first:

            def retained(name):
                return [t for s in range(self.first) for t in tensors(s, name)]

            self.head = retained(self.profile)
            self.alts = {p: retained(p) for p in names if p != self.profile}
            self.flip = swap(self.head, self.alts)
            self.device_bytes += size(self.head) * len(names)
        # Work one solver level at a time. Do not copy a row from another
        # sigma, or alias a transfer with storage already used by the DiT.
        for s in range(self.first, 4):
            targets = tensors(s, self.profile)
            flat = targets[0].new_empty(size(targets) // 2)
            self.slots[s] = flat
            self.device_bytes += size([flat])
            views = [
                dst.view_as(src)
                for src, dst in zip(
                    targets, flat.split([x.numel() for x in targets]), strict=True
                )
            ]
            for key in names:
                expected = tensors(s, key)
                host = pack(expected)
                self.pinned += size([host])
                self.stash[key, s] = host
                flat.copy_(host, non_blocking=True)
                for v, y in zip(views, expected, strict=True):
                    same(v, y)
                    self.checks += 1
            flat.copy_(self.stash[self.profile, s], non_blocking=True)
            for p, view in zip(sources, views, strict=True):
                for key in names:
                    p.outputs[key, s] = view
        if self.checks != 192 * (4 - self.first) * 3:
            raise RuntimeError("Incomplete bank")
        torch.cuda.current_stream().synchronize()
        print("staged", self.mode, self.device_bytes, self.pinned, self.checks)
        return self

    def stage(self, profile):
        if profile == self.profile:
            return
        before, self.profile = self.profile, None
        if before is None or (profile, self.first) not in self.stash:
            raise RuntimeError("Invalid or incomplete cue")
        if self.armed:
            # The worker synchronizes the device between selecting the cue
            # and entering the first solver level. Hold only the name here.
            self.request = profile
        else:
            self.submit(profile)
        if self.first:
            other = self.alts.pop(profile)
            self.flip(self.head, other)
            self.alts[before] = other
        self.profile = profile
        self.switches += 1

    def submit(self, profile):
        origin = torch.cuda.current_stream()
        tx = self.stream if self.mode != "serial" else origin
        # If an earlier packet stopped after any solver call, this stream
        # orders against the reads which did happen, and its own older writes.
        if tx != origin:
            tx.wait_stream(origin)
        with torch.cuda.stream(tx):
            for step, dst in self.slots.items():
                dst.copy_(self.stash[profile, step], non_blocking=True)
                self.pending[step] = tx.record_event()
        self.submitted += 1

    def ready(self, step):
        if self.profile is None:
            raise RuntimeError("Interrupted cue")
        if self.request is not None:
            if step != 0 or self.profile != self.request:
                raise RuntimeError("Solver bypassed a requested cue")
            self.submit(self.request)
            self.request = None
        event = self.pending.pop(step, None)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)


def prime(g, b, mode):
    from phase3 import graphs

    if not g.cue_cache or g.interval_cue is not None or hasattr(g, "sound_reuse"):
        raise ValueError("Unsupported cue combination")
    pipeline = Pipeline(mode)
    with patch.object(graphs, "CueSlots", pipeline.allocate):
        g.prime(b, reclaim=True)
    pipeline.armed = mode in SPLITS
    old = g.stats
    execute = g.execute

    def await_level(step, *args, **kwargs):
        pipeline.ready(step)
        return execute(step, *args, **kwargs)

    def stats():
        return dict(
            old(),
            text_bytes=pipeline.device_bytes,
            logical_bytes=pipeline.logical,
            pinned_bytes=pipeline.pinned,
            checked=pipeline.checks,
            transfer_policy=pipeline.mode,
            submissions=pipeline.submitted,
            armed=pipeline.armed,
        )

    g.execute = await_level
    g.stats = stats
