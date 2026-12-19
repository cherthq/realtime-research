import unittest
from importlib.util import find_spec

import numpy as np
from phase45.prior import ARMS, voiced, forecast, Pending
from phase45.sequence import FS


class Prior(unittest.TestCase):
    def test_no_future_or_historical_gate(self):
        x = np.full(23 * FS, 32767, dtype=np.int16)
        x[-2 * FS :] = 0
        self.assertFalse(voiced(x))
        x[-2 * FS :] = -32768
        self.assertTrue(voiced(x))
        with self.assertRaises(ValueError):
            Pending(np.append(x, x[:1]), "near")

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_direction_and_restoration(self):
        import torch

        x = torch.zeros(1, 32, 3, dtype=torch.bfloat16)
        x[:, :8] = -1
        x[:, 8:16] = 1
        for arm in ARMS:
            z = forecast(x, arm)
            self.assertTrue(torch.equal(z[:, :16], x[:, :16]))
            self.assertFalse(x[:, 16:].any())
        y = forecast(x, "near")
        self.assertTrue(torch.equal(y[:, 16:], -forecast(x, "earlier")[:, 16:]))
        self.assertTrue(torch.equal(y[:, 16:], -forecast(x, "away")[:, 16:]))
        self.assertEqual(float(y[0, 16, 0]), 0.5)
        self.assertEqual(float(y[0, 24, 0]), 0.25)

    @unittest.skipUnless(find_spec("pandas"), "needs pandas")
    def test_reject_audio_rollback_failure(self):
        from phase45.prior_report import score, summarize
        import pandas as pd

        panel = [
            dict(
                portrait=p,
                i=i,
                method=m,
                front=400,
                back=300,
                reads=[
                    dict(available=23, active=True, protected=True),
                    dict(
                        available=39,
                        original=1,
                        proposed=0.8 if m == "near" else 1,
                        audio="same",
                    ),
                ],
            )
            for p in ("call02", "call07")
            for i in range(24)
            for m in ARMS
        ]
        gate = pd.DataFrame(
            [
                dict(arm="r" + m, portrait=p, passed=1, interior8=1.03)
                for p in ("call02", "call07")
                for m in ARMS
            ]
        )
        d = score(panel)
        self.assertEqual(summarize(d, gate).query("selected").arm.tolist(), ["near"])
        gate.loc[gate.arm == "rnear", "passed"] = 0
        self.assertFalse(summarize(d, gate).selected.any())
        with self.assertRaises(ValueError):
            score(panel[:-1])
        panel[-1]["reads"][-1]["audio"] = "contaminated"
        with self.assertRaises(ValueError):
            score(panel)
