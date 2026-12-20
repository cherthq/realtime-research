import importlib.util
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from background.report import DATA, groups, paired


class Evidence(unittest.TestCase):
    def test_recorded_pairs(self):
        panels = groups()
        expected = {
            (512, 16, "drift1"): (9.53, 3.40),
            (512, 32, "drift1"): (7.74, 2.89),
            (640, 32, "drift1"): (10.22, 2.77),
            (512, 16, "passage1"): (10.63, 3.82),
            (512, 16, "passage2"): (8.56, 3.07),
        }
        self.assertEqual(set(panels), set(expected))
        for key, records in panels.items():
            with self.subTest(key=key):
                values, interval = paired(records, "rms")
                np.testing.assert_allclose(values.mean(0), expected[key], atol=0.0051)
                self.assertTrue((values[:, 1] < values[:, 0]).all())
                self.assertLess(interval[1], 0)
                for name in (
                    "median_ms",
                    "p95_ms",
                    "brightness",
                    "p99_step",
                    "ambiguous",
                ):
                    values, _ = paired(records, name)
                    self.assertTrue((values >= 0).all())

    def test_missing_and_duplicate_pair(self):
        lines = DATA.read_text().splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.csv"
            for altered in (lines[:-1], [*lines, lines[-1]]):
                path.write_text("".join(altered))
                with self.assertRaises(ValueError):
                    groups(path)

    def test_two_step_adapter_is_always_verified(self):
        from background.render import checked_adapter

        fixed = SimpleNamespace(
            AP="sampler.pt", ADAPTER="pinned", sha=lambda _: "different"
        )
        with self.assertRaisesRegex(ValueError, "Unexpected two-step adapter"):
            checked_adapter(fixed)
        fixed.sha = lambda _: "pinned"
        self.assertEqual(checked_adapter(fixed), "pinned")

    def test_equal_scoring_horizons(self):
        from background.measure import compare

        paths = ["baseline", "mixed"]
        with (
            patch("background.measure.measure", side_effect=[(89, 13), (57, 7)]),
            self.assertRaisesRegex(ValueError, "same number of frames"),
        ):
            compare(paths, None)
        with patch("background.measure.measure", side_effect=[(89, 13), (89, 7)]):
            self.assertEqual(
                compare(paths, None), [("baseline", 89, 13), ("mixed", 89, 7)]
            )

    @unittest.skipUnless(
        importlib.util.find_spec("cv2"), "Needs the scoring environment"
    )
    def test_local_change_removes_color_shift_and_ignores_subject(self):
        from background.measure import residual

        opening = np.zeros((2, 2, 3), dtype=np.float32)
        mask = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        frame = opening + [7, 13, 32]
        frame[1] = 255
        self.assertEqual(residual(frame, opening, mask), 0)
        frame[0, 1] += 10
        self.assertAlmostEqual(residual(frame, opening, mask), 5)


@dataclass(frozen=True)
class Video:
    latent: object
    ar_current_slice: slice
    ar_feature_cache: object


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Needs the renderer environment"
)
class Mixing(unittest.TestCase):
    def setUp(self):
        import torch

        from background.mix import condition

        self.torch = torch
        self.condition = condition
        self.exterior = torch.tensor([True, False])
        self.cache = SimpleNamespace(populated=False)
        self.video = Video(
            torch.arange(24, dtype=torch.bfloat16).view(1, 24, 1),
            slice(16, 24),
            self.cache,
        )

    def test_exterior_only(self):
        x = self.video.latent.clone()
        # The exterior opening sites are 0, 2, 4 and 6. Excluding 0 gives 4.
        expected = x.clone()
        expected[0, 8:16:2, 0] = self.torch.tensor([6, 7, 8, 9], dtype=x.dtype)
        for _ in range(2):
            y = self.condition(self.video, self.exterior)
            self.assertTrue(self.torch.equal(y.latent, expected))
            self.assertEqual(y.latent.dtype, x.dtype)
            self.assertIs(y.ar_feature_cache, self.cache)
            self.assertTrue(self.torch.equal(self.video.latent, x))

    def test_skip_startup_and_populated_cache(self):
        for end in (8, 16):
            v = Video(self.video.latent[:, :end], slice(end - 8, end), self.cache)
            self.assertIs(self.condition(v, self.exterior), v)
        self.cache.populated = True
        self.assertIs(self.condition(self.video, self.exterior), self.video)

    def test_reject_incompatible_layout(self):
        with self.assertRaises(ValueError):
            self.condition(
                Video(self.video.latent, slice(8, 16), self.cache), self.exterior
            )
        with self.assertRaises(ValueError):
            self.condition(self.video, self.exterior[:1])

    def test_forward_restored_on_failure(self):
        from background.mix import opening_mix

        token = object()

        def core(video, audio, perturbations):
            self.assertIs(audio, token)
            self.assertIsNone(perturbations)
            self.assertEqual(video.latent[0, 8, 0].item(), 6)
            raise RuntimeError("cancel")

        transformer = SimpleNamespace(forward=core)
        backend = SimpleNamespace(
            reference=self.torch.zeros(1, 2),
            device="cpu",
            modules=SimpleNamespace(transformer=transformer),
        )
        with (
            self.assertRaisesRegex(RuntimeError, "cancel"),
            opening_mix(backend, [[False, True]]),
        ):
            transformer.forward(self.video, token)
        self.assertIs(transformer.forward, core)
        with self.assertRaises(ValueError), opening_mix(backend, [[True, True]]):
            self.fail("No exterior")
