import unittest


class RowpackTest(unittest.TestCase):
    def test_paired_rotations(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("needs pandas")
        from phase45.rowpack_report import analysis

        rows = []
        id = 0
        for n in (16, 32, 96, 384, 768, 600, 1200, 3000, 3600):
            for width in (2048, 4096):
                for layout in ("normal", "swapped", "bias", "residual"):
                    rot = layout in ("normal", "swapped")
                    for h in ([16, 32] if width == 2048 else [64]) if rot else [None]:
                        for rep in range(12):
                            for turn, mode in enumerate(
                                [0, 2, 4, 8] if rot else [0, 1]
                            ):
                                cost = {0: 100.0, 1: 96.0, 2: 94.0, 4: 90.0, 8: 90.0}[
                                    mode
                                ]
                                if n < 600 and mode == 8:
                                    cost = 5
                                rows.append(
                                    dict(
                                        site=id,
                                        task="rotate" if rot else "scale",
                                        rows=n,
                                        width=width,
                                        layout=layout + str(h) if rot else layout,
                                        mode=mode,
                                        turn=turn,
                                        rep=rep,
                                        us=cost,
                                    )
                                )
                        id += 1
        self.assertEqual(id, 90)
        frame = pd.DataFrame(rows)
        d = analysis(frame)
        self.assertEqual(d[d.chosen]["mode"].tolist(), [4, 0])
        with self.assertRaises((AssertionError, ValueError, RuntimeError)):
            analysis(frame.iloc[1:])

    def test_tail_still_counts(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("needs pandas")
        from phase45.rowpack_report import evaluate

        rows = [
            dict(
                arm=arm,
                group="screen",
                portrait="a",
                i=i,
                equal=True,
                front=front,
                back=380,
                total=front + 380,
            )
            for arm, front in [("rgb640", 628), ("candidate", 622)]
            for i in range(24)
        ]
        self.assertTrue(next(evaluate(pd.DataFrame(rows)))["passed"])
        rows[-1]["back"] = 641
        self.assertFalse(next(evaluate(pd.DataFrame(rows)))["passed"])
