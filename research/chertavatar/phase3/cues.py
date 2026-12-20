"""Keep one captured graph for multiple immutable prompt profiles.

The worker already supports caching text K/V for each solver step. A
captured graph cannot follow a reassigned Python tensor. Copy a new
profile into the existing graph addresses only on a true cue transition.
All copies are enqueued before graph replay on the same CUDA stream.
"""


class CueSlots:
    def __init__(self, cache, profiles, *, swap=None):
        if set(profiles) != {"speaking", "quiet", "onset"}:
            raise ValueError("Need all three renderer profiles")
        self.source = {name: [] for name in profiles}
        if swap is not None:
            del self.source["speaking"]
        self.active = []
        self.profile = "speaking"
        self.switches = 0
        for projection in cache.projections:
            if (
                not projection.frozen
                or projection.steps not in (2, 4)
                or projection.steps != cache.projections[0].steps
            ):
                raise ValueError("Prime all solver steps before staging")
            for step in range(projection.steps):
                slot = projection.outputs[self.profile, step]
                self.active.append(slot)
                for name, src in self.source.items():
                    value = projection.outputs[name, step]
                    if (slot.shape, slot.dtype, slot.device) != (
                        value.shape,
                        value.dtype,
                        value.device,
                    ):
                        raise ValueError("Incompatible prompt projection layouts")
                    # The original speaking tensors retain their captured
                    # addresses. Save immutable originals before any overwrite.
                    src.append(value.clone() if name == self.profile else value)
        if not self.active:
            raise ValueError("No projected text")
        self.bytes = sum(x.numel() * x.element_size() for x in self.active)

        self.exchange = None
        if swap is not None:
            self.exchange = swap(self.active, self.source)
            self.bytes = 0  # active storage already counted in FixedPromptCache

    def stage(self, profile):
        if profile == self.profile:
            return
        if profile not in self.source:
            raise ValueError("Unqualified cue")
        previous, self.profile = self.profile, None
        if self.exchange is None:
            for dst, src in zip(self.active, self.source[profile], strict=True):
                dst.copy_(src)
        else:
            # The active addresses stay in the graph. Swapping leaves
            # the previous profile in the slot just vacated by the new one.
            if previous is None:
                raise RuntimeError("A failed exchange invalidated the bank")
            incoming = self.source.pop(profile)
            self.exchange(self.active, incoming)
            self.source[previous] = incoming
        self.profile = profile
        self.switches += 1
