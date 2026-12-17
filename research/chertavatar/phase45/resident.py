"""One full projection bank with captured, on-demand profile changes.

All active K/V storage has a stable address because the main transformer
graphs read it directly. On a change the backend reconstructs exactly the
same K/V rows on that stream from much smaller conditioning inputs. Start
from the usual three banks, verify every element of every profile and only
then release the redundant outputs. This reduces steady state storage.
The startup high water includes all three banks and the verification.
"""

from contextlib import contextmanager
from unittest.mock import patch

import torch


def size(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def same(x, y):
    if not torch.equal(
        x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)
    ):
        raise ValueError("Changed projection bits")


class SingleBank:
    def __init__(self):
        self.recorded = {}
        self.switches = 0
        self.checks = 0
        self.profile = None

    def tap(self, original, video):
        def observe(
            x,
            context,
            attn,
            scale_shift_table,
            prompt_scale_shift_table,
            timestep,
            prompt_timestep,
            context_mask,
            cross_attention_adaln=False,
        ):
            k = attn.to_k
            if not self.profile and not k.frozen:
                branch = int(attn is not video)
                key = (k.profile, branch, k.step)
                values = (
                    (context, prompt_timestep) if cross_attention_adaln else (context,)
                )
                if key not in self.recorded:
                    self.recorded[key] = [t.detach().clone() for t in values]
                else:
                    for a, b in zip(values, self.recorded[key], strict=True):
                        same(a, b)
            return original(
                x,
                context,
                attn,
                scale_shift_table,
                prompt_scale_shift_table,
                timestep,
                prompt_timestep,
                context_mask,
                cross_attention_adaln,
            )

        return observe

    @contextmanager
    def setup(self, b):
        from phase3 import graphs

        self.blocks = b.modules.transformer.velocity_model.transformer_blocks
        probe = self.blocks[0]
        with (
            patch.object(graphs, "CueSlots", self.allocate),
            patch.object(
                probe,
                "_apply_text_cross_attention",
                self.tap(probe._apply_text_cross_attention, probe.attn2),
            ),
        ):
            yield

    def allocate(self, cache, profiles, *, swap):
        if set(profiles) != {"speaking", "quiet", "onset"} or self.profile is not None:
            raise ValueError("Expect one owner and all profiles")
        self.steps = cache.projections[0].steps
        if self.steps != 4 or len(self.blocks) != 48 or len(cache.projections) != 192:
            raise ValueError("Qualify each sampler separately")
        self.keys = [(kind, step) for kind in (0, 1) for step in range(self.steps)]
        if len(self.recorded) != 3 * len(self.keys):
            raise ValueError(("Incomplete observation", list(self.recorded)))
        self.static = {
            k: [torch.empty_like(x) for x in self.recorded["speaking", *k]]
            for k in self.keys
        }
        self.active = [
            p.outputs["speaking", s]
            for p in cache.projections
            for s in range(self.steps)
        ]
        self.bytes = size(
            q for values in self.recorded.values() for q in values
        ) + size(q for values in self.static.values() for q in values)
        self.logical = cache.bytes
        self.resident = size(self.active) + self.bytes
        self.compare_sigma = sum(
            torch.equal(p.outputs["speaking", 0], p.outputs["speaking", 1])
            for p in cache.projections
        )

        # During this qualification each source output is still available.
        # Do not mutate speaking until its equality has been checked.
        def project(write):
            for i, layer in enumerate(self.blocks):
                tables = (
                    getattr(layer, "prompt_scale_shift_table", None),
                    getattr(layer, "audio_prompt_scale_shift_table", None),
                )
                for (branch, step), data in self.static.items():
                    ctx = data[0]
                    if len(data) == 2:
                        ts = data[1]
                        raw = tables[branch][None, None].to(dtype=ctx.dtype)
                        shift, scale = (
                            raw + ts.reshape(ctx.shape[0], ts.shape[1], 2, -1)
                        ).unbind(dim=2)
                        ctx = ctx * (1 + scale) + shift
                    for kv in (0, 1):
                        j = i * 4 + branch * 2 + kv
                        slot = self.active[j * self.steps + step]
                        value = cache.projections[j].source(ctx)
                        if value.shape != slot.shape or value.dtype != slot.dtype:
                            raise ValueError("Unexpected projected text")
                        if write:
                            slot.copy_(value)
                        else:
                            same(value, slot)
                            self.checks += 1

        self.send("speaking")
        project(False)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            project(True)
        # Speaking was checked before overwriting it. Compare both other
        # profiles against their independently captured banks.
        for profile in ("quiet", "onset"):
            self.send(profile)
            self.graph.replay()
            for j, p in enumerate(cache.projections):
                for s in range(self.steps):
                    dst = self.active[j * self.steps + s]
                    same(dst, p.outputs[profile, s])
                    self.checks += 1
                    p.outputs[profile, s] = dst
        self.send("speaking")
        self.graph.replay()
        self.profile = "speaking"
        if self.checks != 2304 or self.resident >= self.logical:
            raise ValueError("Bad compact bank")
        print(
            "resident bank",
            self.resident,
            self.logical,
            self.compare_sigma,
            self.checks,
        )
        return self

    def send(self, profile):
        for k in self.keys:
            for dest, src in zip(
                self.static[k], self.recorded[profile, *k], strict=True
            ):
                dest.copy_(src)

    def stage(self, profile):
        if not self.profile:
            raise RuntimeError("Uninitialized or interrupted cue replacement")
        if profile == self.profile:
            return
        self.profile = None
        self.send(profile)
        self.graph.replay()
        self.profile = profile
        self.switches += 1


def prime(g, b):
    if not g.cue_cache or g.interval_cue is not None or hasattr(g, "sound_reuse"):
        raise ValueError("Require the unchanged three-profile transformer")
    resident = SingleBank()
    with resident.setup(b):
        g.prime(b, reclaim=True)
    old = g.stats

    def stats():
        s = old()
        return dict(
            s,
            text_bytes=resident.resident,
            logical_bytes=resident.logical,
            checked=resident.checks,
            sigma_equal=resident.compare_sigma,
        )

    g.stats = stats
