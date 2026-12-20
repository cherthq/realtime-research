"""CPU guards for the four-step research renderer."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from phase3.support import segment
from phase45.verify import audio


class FourStepTest(unittest.TestCase):
    def test_whole_graph_has_no_suffix(self):
        self.assertEqual(segment(32, 0, 768), 0)
        with self.assertRaises(ValueError):
            segment(32, 384, 768)

    def test_trial_has_both_cue_transitions_and_lookahead(self):
        pcm = audio(4)
        self.assertEqual(pcm.shape, ((32 * 4 + 7) * 1920,))
        self.assertEqual(pcm.dtype, np.int16)
        self.assertFalse(pcm[: 23 * 1920].any())
        self.assertTrue(pcm[32 * 1920 : 64 * 1920].any())
        self.assertFalse(pcm[96 * 1920 :].any())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class FourStepTorchTest(unittest.TestCase):
    def test_four_step_cues_preserve_addresses_and_order(self):
        import torch

        from phase3.cues import CueSlots

        profiles = ("speaking", "quiet", "onset")
        rows = {
            (name, i): torch.tensor([4 * j + i])
            for j, name in enumerate(profiles)
            for i in range(4)
        }
        projection = SimpleNamespace(outputs=rows, frozen=True, steps=4)
        cache = SimpleNamespace(projections=[projection])
        slots = CueSlots(cache, profiles)
        pointers = [v.data_ptr() for v in slots.active]
        for name in ("quiet", "onset", "onset", "speaking"):
            slots.stage(name)
            start = 4 * profiles.index(name)
            self.assertEqual(
                [v.item() for v in slots.active], list(range(start, start + 4))
            )
            self.assertEqual([v.data_ptr() for v in slots.active], pointers)
        self.assertEqual(slots.switches, 3)
        cache.projections.append(SimpleNamespace(steps=2, frozen=True))
        with self.assertRaises(ValueError):
            CueSlots(cache, profiles)

    def test_four_step_history_has_no_student_hooks(self):
        import torch

        from phase3.selective import HistoryReuse

        blocks = [
            SimpleNamespace(
                attn1=SimpleNamespace(
                    to_k=torch.nn.Identity(), to_v=torch.nn.Identity()
                )
            )
            for _ in range(48)
        ]
        model = SimpleNamespace(transformer_blocks=blocks)
        reuse = HistoryReuse(model, "single", steps=4)
        self.assertEqual(len(reuse.slots), 48)
        k = torch.arange(2).reshape(1, 2, 1)
        cache = SimpleNamespace(video_bank={(0, 0): (k, k)})
        for step in (2, 3):
            out, _ = reuse.splice(cache, (step, 0), 2, 2, k + 4, k + 4, (k + 2, k + 2))
            self.assertEqual(out.flatten().tolist(), list(range(6)))
        with self.assertRaises(ValueError):
            HistoryReuse(model, "mixed", steps=4)
        blocks[0].attn1.to_k.register_forward_hook(lambda m, a, b: b)
        with self.assertRaises(ValueError):
            HistoryReuse(model, "single", steps=4)

    def test_schedule_refuses_a_partial_or_unknown_solve(self):
        import torch

        from phase3.schedule_cache import Schedule

        def preprocessor():
            return SimpleNamespace(prepare=lambda *_: None)

        m = SimpleNamespace(
            training=False,
            video_args_preprocessor=preprocessor(),
            audio_args_preprocessor=preprocessor(),
        )
        with self.assertRaises(ValueError):
            Schedule(m, steps=3)
        memo = Schedule(m, steps=4)
        with (
            torch.inference_mode(),
            self.assertRaisesRegex(ValueError, "sampler schedule"),
            memo.install(m),
        ):
            pass
