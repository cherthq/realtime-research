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

    def test_repeated_workload_includes_cue_changes_and_partial_tail(self):
        half = 6 * 32 * 1920
        track = audio(12)
        self.assertTrue(np.array_equal(track[:half], track[half : 2 * half]))
        self.assertTrue(np.array_equal(audio(8), track[: (8 * 32 + 7) * 1920]))
        self.assertFalse(track[-7 * 1920 :].any())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class FourStepTorchTest(unittest.TestCase):
    def test_compact_bank_checks_bits_and_skips_repeated_cues(self):
        import torch

        from phase45.resident import SingleBank, same

        with self.assertRaises(ValueError):
            same(torch.tensor([0.0]), torch.tensor([-0.0]))
        bank = SingleBank()
        bank.profile = "speaking"
        bank.keys = [(0, s) for s in range(4)]
        bank.static = {key: [torch.zeros(1)] for key in bank.keys}
        bank.recorded = {
            ("quiet", *key): [torch.tensor([key[1] + 1.0])] for key in bank.keys
        }
        calls = []
        bank.graph = SimpleNamespace(replay=lambda: calls.append("replay"))
        bank.stage("quiet")
        bank.stage("quiet")
        self.assertEqual(calls, ["replay"])
        self.assertEqual(
            [bank.static[key][0].item() for key in bank.keys], [1, 2, 3, 4]
        )
        with self.assertRaises(ValueError):
            bank.stage("not-a-cue")
        self.assertEqual(bank.profile, "quiet")

    def test_interrupted_projection_requires_a_fresh_bank(self):
        from phase45.resident import SingleBank

        bank = SingleBank()
        bank.keys = []
        bank.profile = "quiet"

        def cancel():
            raise RuntimeError("cancelled")

        bank.graph = SimpleNamespace(replay=cancel)
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            bank.stage("onset")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            bank.stage("quiet")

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

    def test_prompt_capture_without_priming_uses_backend_schedule(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import torch

        def attention():
            return SimpleNamespace(
                to_k=torch.nn.Identity(),
                to_v=torch.nn.Identity(),
                k_norm=torch.nn.Identity(),
            )

        # The attentive cue trial captures prompts without priming CUDA graphs.
        root = str(Path(__file__).resolve().parents[2])
        fixed = SimpleNamespace(FS=1920, WIDTH=512, HEIGHT=384)
        history = SimpleNamespace(MAP=("vv", "aa", "va", "av"))
        with (
            patch.object(sys, "path", [root, *sys.path]),
            patch.dict(sys.modules, fixed=fixed, history=history),
        ):
            from phase3.graphs import GraphEngine

            block = SimpleNamespace(attn2=attention(), audio_attn2=attention())
            for steps in (2, 4):
                with self.subTest(steps=steps):
                    backend = SimpleNamespace(
                        sigmas=range(steps + 1), prompt_contexts={"speaking": object()}
                    )
                    helper = GraphEngine(freeze_text=True, normalized_text=True)
                    helper.model = SimpleNamespace(transformer_blocks=[block])
                    with helper.capture_text(backend):
                        projections = backend.prompt_cache.projections
                        self.assertEqual([p.steps for p in projections], [steps] * 4)
                    self.assertIsNone(backend.prompt_cache)
