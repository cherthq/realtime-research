"""Candidate for cross-sigma reuse with fresh cross-attention modulation.

Only the sound path is eligible. For each selected layer refresh its hidden
rows immediately before the bidirectional read. When the next solver level
reuses the sound rows, the video still computes its query and reads the
cached input through *current* cross-sigma scales, keys, and values. Reuse
never spans two packets, two utterances, or two graph owners.
"""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

SCHEDULES = {
    "capture": (),
    "first": (1,),
    "middle": (2,),
    "initial": (1, 2, 3),
    "alternating": (1, 3),
    "late": (2, 3),
}


class SoundReuse:
    def __init__(self, schedule, until=48, start=0):
        if not 0 <= start < until <= 48:
            raise ValueError("Invalid layer interval")
        self.layers = range(start, until)
        self.skip = SCHEDULES[schedule]
        self.anchors = {}
        self.saved = {}
        self.replayed = {}
        self.next_step = 0
        self.active = False

    def absent(self, step):
        if not self.active or step not in self.skip:
            return set()
        return {(step, 4 * i + j) for i in self.layers for j in (1, 3)}

    def store(self, block, i):
        def save(fn):
            def hook(x, context, attn, *a, **kw):
                update = fn(x, context, attn, *a, **kw)
                if attn is block.audio_attn2:
                    if i in self.saved or x.shape[1] not in (96, 32):
                        raise ValueError("Unexpected audio read")
                    self.saved[i] = (x[:, -32:] + update[:, -32:]).contiguous()
                return update

            return hook

        def end(module, args, out):
            if i == self.layers.stop - 1:
                self.tail = out[1].x[:, -32:].clone()

        return save(block._apply_text_cross_attention), end

    def replace(self, block, i):
        forward = block.forward

        def read(*, video, audio, **kw):
            if (
                not audio.enabled
                or kw.get("ar_cache_mode") != "reuse"
                or i in self.replayed
            ):
                raise ValueError("Require current active audio and retained history")
            cached = self.anchors[i]
            if cached.shape != audio.x.shape:
                raise ValueError("Invalid hidden extent")
            v, _ = forward(
                video=video, audio=replace(audio, enabled=False, x=cached), **kw
            )
            self.replayed[i] = True
            # The following selected layer takes its own refreshed acoustic
            # input. Restore the saved hidden output at the splice to an
            # ordinary unmodified layer, or to the final projection.
            z = replace(audio, x=self.boundary) if i == self.layers.stop - 1 else audio
            return v, z

        return read

    def attach(self, g):
        if hasattr(g, "sound_reuse") or g.window != 32:
            raise ValueError("Already bound")
        g.sound_reuse = self
        ordinary = g.compute

        def compute(step, *args):
            if step != self.next_step or len(g.model.transformer_blocks) != 48:
                raise RuntimeError("Unexpected schedule")
            self.next_step = (step + 1) % 4
            # Prime every required projection once, including the rows that
            # are absent in the steady-state graph. PromptCache checks all
            # profiles and sigma slots before it can construct CueSlots.
            self.active = g.slots is not None
            if not self.active:
                if g.capturing:
                    raise ValueError("Missing projection bank")
                return ordinary(step, *args)
            # Step zero refreshes even on repeated content. Reuse is local
            # to this scene and cannot reach an adjacent block's audio.
            refresh = step not in self.skip and (step + 1 in self.skip or not self.skip)
            if not refresh and step not in self.skip:
                return ordinary(step, *args)
            self.saved = {}
            self.replayed = {}
            self.tail = None
            with ExitStack() as st:
                for i in self.layers:
                    block = g.model.transformer_blocks[i]
                    if refresh:
                        fn, hook = self.store(block, i)
                        st.enter_context(
                            patch.object(block, "_apply_text_cross_attention", fn)
                        )
                        st.enter_context(block.register_forward_hook(hook))
                    else:
                        st.enter_context(
                            patch.object(block, "forward", self.replace(block, i))
                        )
                result = ordinary(step, *args)
            if refresh:
                if set(self.saved) != set(self.layers) or self.tail is None:
                    raise ValueError("Missing read")
                self.anchors = self.saved
                self.boundary = self.tail
            elif set(self.replayed) != set(self.layers):
                raise ValueError("Missing activation")
            return result

        g.compute = compute
