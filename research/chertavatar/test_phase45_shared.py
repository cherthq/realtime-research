from collections import Counter
import unittest

from phase45.design import TRANSFER
from phase45.shared import groups, plan, MS


class SharedTest(unittest.TestCase):
    def test_counterbalance(self):
        n, cells = groups("short")
        self.assertEqual((n, len(cells)), (24, 16))
        counts = Counter()
        for shift, pair in cells:
            self.assertEqual(len(set(x[0] for x in pair)), 2)
            self.assertEqual(len(set(x[1] for x in pair)), 2)
            for x in pair:
                counts[shift, *x] += 1
        self.assertEqual(len(counts), 8 * 2 * 2)
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual({k[1] for k in counts}, set(TRANSFER))

    def test_same_schedule_over_long_run(self):
        n, orig = groups("long")
        self.assertGreaterEqual(n * MS, 300000)
        self.assertEqual(n, 235)
        pair = orig[0][1]
        tasks = list(plan(0, pair, n))
        self.assertEqual(len(tasks), 470)
        self.assertEqual([q[-1] for q in tasks[:4]], [0, 0, 1280, 1280])
        for index, (_, track) in enumerate(pair):
            single = groups(track)
            solo = list(plan(0, single[1][0][1], n))
            self.assertEqual([x[2:] for x in solo], [x[2:] for x in tasks[index::2]])
        with self.assertRaises(ValueError):
            list(plan(640, pair[:1] * 2, n))

    def test_delivery_must_include_queue(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("needs pandas")
        from phase45.shared_report import summary

        n, cells = groups("long")
        x = []
        for i, r, p, t, due in plan(0, cells[0][1], n):
            x.append(
                dict(
                    case="long",
                    trial=0,
                    shift=0,
                    i=i,
                    rank=r,
                    portrait=p,
                    track=t,
                    due=due,
                    queue=r * 501,
                    ms=499,
                    service=500,
                    late=False,
                )
            )
        data = pd.DataFrame(x)
        self.assertEqual([r["total"] for r in summary(data)], [500, 1001])
        data.loc[len(x) - 1, "queue"] = 900
        with self.assertRaises((AssertionError, RuntimeError, ValueError)):
            list(summary(data))
        data.loc[len(x) - 1, "late"] = True
        self.assertEqual(list(summary(data))[1]["late"], 1)
        data.loc[1, "queue"] = 401
        with self.assertRaises((AssertionError, RuntimeError, ValueError)):
            list(summary(data))
