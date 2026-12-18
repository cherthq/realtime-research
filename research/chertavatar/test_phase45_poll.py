import unittest

from phase45.poll_report import FS, handoff, receipt


class PollingTests(unittest.TestCase):
    def test_counts_only_winning_packet(self):
        requests = [
            (57 * FS, 1, 0, 16 * FS, 1, 39 * FS, 55, 1.1),
            (57 * FS, 2, 0, 16 * FS, 1, 25 * FS - 1, 110, 1.5),
        ]
        event = dict(
            event="sent_speech",
            sent=73 * FS,
            epoch=2,
            response_start=0,
            samples=16 * FS,
            prefix_ticks=0,
            time=2.5,
            requested=1.5001,
            rendered=1.9,
            encoded=2.2,
        )
        (packet,) = receipt(requests, [event])
        self.assertEqual(packet["extra_ticks"], 1)
        self.assertEqual(packet["nonzero"], 110)
        self.assertEqual(packet["front"], 1)
        with self.assertRaises(ValueError):
            list(receipt(requests[:1], [event]))
        with self.assertRaises(ValueError):
            list(receipt(requests, [event, event]))

    def test_split_gap_spans_cancel(self):
        r = dict(
            packets=[[0, 25, 0, 0, 0, 300, 0], [25, 16, 100, 26400, 2400, 400, 1]],
            wire_seams=dict(
                origin=20,
                cut=21.06,
                sent=[[0, 0, 19.9, 20, 20.1], [25 * FS, 24000, 21.06, 21.1, 21.12]],
                slow=[[20.98, 21.14, 0.002, 0.001]],
            ),
            marker_ms=700,
            delay_ms=240,
            cut_ms=120,
            cut_error_ms=0,
            gaps_ms=100,
            max_poll_interval_ms=160,
        )
        measured = handoff(r)
        self.assertAlmostEqual(measured["pre_ms"], 60)
        self.assertAlmostEqual(measured["post_ms"], 40)
        self.assertAlmostEqual(measured["overlap_ms"], 60)
        self.assertEqual(measured["encoder_late"], 1)
        self.assertEqual(measured["after_encode"], 0)
        r["wire_seams"]["sent"][-1][2] = 20.97
        self.assertEqual(handoff(r)["after_encode"], 1)
        r["wire_seams"]["cut"] = None
        self.assertAlmostEqual(handoff(r)["pre_ms"], 100)
        with self.assertRaises(ValueError):
            handoff(dict(r, gaps_ms=0))
