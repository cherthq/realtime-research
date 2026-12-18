"""No checkpoint or recording required."""

import unittest
from dataclasses import dataclass

import numpy as np
from importlib.util import find_spec

from phase45 import cadence, photometry, visibility


@dataclass(frozen=True)
class Cue:
    speech_chunks: int
    epoch: int = 2
    profile: str = "quiet"


class Coverage(unittest.TestCase):
    def test_decision_length(self):
        x = np.zeros(23 * 1920, np.int16)
        x[16 * 1920 :] = 1000
        for arm in cadence.ARMS[:-1]:
            self.assertEqual(cadence.decide(arm, None, Cue(0), x, 0).profile, "quiet")
        self.assertEqual(
            cadence.decide("oracle", None, Cue(0), x, 0, True).profile, "onset"
        )
        with self.assertRaisesRegex(ValueError, "Only the offline"):
            cadence.decide("timed", None, Cue(0), x, 0, True)
        x[0] = -32768
        for arm, expected in [("timed", "onset"), ("brief", "speaking")]:
            self.assertEqual(
                cadence.decide(arm, Cue(2), Cue(3), x, 0).profile, expected
            )
        self.assertEqual(
            cadence.decide("grouped", Cue(2), Cue(3), x, 1).speech_chunks, 2
        )
        self.assertEqual(
            cadence.decide("grouped", Cue(2, 1), Cue(1), x, 1).speech_chunks, 1
        )
        self.assertEqual(
            cadence.decide("grouped", Cue(0), Cue(1), x, 1).speech_chunks, 1
        )

    def test_front_middle_back(self):
        for branch, n in [(1, 32), (2, 768)]:
            self.assertEqual(visibility.part(3 * n, branch), 2 * n)
            self.assertEqual(visibility.part(n, branch), 0)
            self.assertIsNone(visibility.part(n // 2, branch))
            with self.assertRaises(ValueError):
                visibility.part(n + 1, branch)

    @unittest.skipUnless(find_spec("pandas"), "paired table checks need pandas")
    def test_receiver_holds(self):
        import pandas as pd
        from phase45.receiver import interrupted

        r = dict(
            stale_video_ms=200,
            idle_ms=285,
            cut_ms=300,
            phase=10,
            packets=[[0, 16, 24000, 0, 0, 12, 3], [16, 16, 0, 17400, 2040, 15, 4]],
            gaps_ms=85,
            cut_error_ms=0.2,
            mute_dispatch_ms=0.05,
            residual_peak=0,
            mode="flow0",
            name="pulse",
        )

        def one():
            return next(interrupted("demo", pd.DataFrame([r])))

        self.assertEqual(one()["held_ms"], 85)
        self.assertEqual(one()["other_gap_ms"], 0)
        r["packets"][-1][3] -= 1
        with self.assertRaisesRegex(ValueError, "packet"):
            one()


@unittest.skipUnless(find_spec("torch"), "torch is optional for summary tests")
class Projection(unittest.TestCase):
    def test_basis_isolates_dimming(self):
        import torch

        m = torch.zeros(5, 128)
        m[2:, :3] = -0.5 * torch.eye(3)
        m[1] = m[2:].sum(0)
        for one in [True, False]:
            d, p = photometry.directions(m, one)
            loss = 0.4 * torch.sum(d, dim=0)
            loss[24] = 2
            estimate = loss @ p
            torch.testing.assert_close(estimate, torch.full_like(estimate, 0.4))
            self.assertEqual((loss - estimate @ d)[24], 2)
            with self.assertRaises(ValueError):
                photometry.directions(m * 0, one)
        self.assertEqual(len(photometry.factors()), 5)

    def test_history_and_old_keys(self):
        import torch

        # Every output is a mean of its value support.
        def mean(q, k, v, heads, mask):
            return q * 0 + v.mean(1, keepdim=True)

        k = torch.arange(96, dtype=torch.float32).view(1, 96, 1)
        q = torch.ones(1, 2304, 1)
        for arm, expected in [
            (0.0, 47.5),
            (1.0, 39.5),
            (0.5, 43.5),
            (-1.0, 45.9),
            (0.25, 45.5),
            (-0.25, 47.1),
            (0.125, 46.5),
            (0.375, 44.5),
        ]:

            def selected(weight, arm=arm):
                return visibility.attend(
                    mean, q, k, k, 1, None, 1536, torch.tensor(arm), weight
                )

            y = selected(None)
            torch.testing.assert_close(y, selected(arm), rtol=0, atol=0)
            self.assertEqual(y[0, 1535, 0], 47.5)
            self.assertAlmostEqual(y[0, 1536, 0].item(), expected, places=4)
        self.assertTrue(torch.equal(k, torch.arange(96).reshape_as(k)))
        with self.assertRaises(ValueError):
            visibility.visible(k[:, :95], False)
