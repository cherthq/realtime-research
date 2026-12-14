import unittest

import numpy as np

from protocol import (
    DEFAULT_CUT,
    TICKS,
    gap_summary,
    restart,
    signals,
    timeline,
)


class ProtocolTests(unittest.TestCase):
    def test_cut_preserves_speech_and_an_entire_silent_block(self):
        voice = np.arange(1, 151, dtype="<i2")
        for cut in range(40, 120):
            out = timeline(voice, cut, 1)
            self.assertEqual(len(out), TICKS + 7)
            end = restart(cut)
            self.assertGreaterEqual(end - cut, 33)
            self.assertEqual(end % 32, 0)
            np.testing.assert_array_equal(out[:cut], voice[:cut])
            self.assertFalse(out[cut:end].any())
            np.testing.assert_array_equal(
                out[end : end + len(voice) - cut], voice[cut:]
            )

    def test_uncut(self):
        x = np.ones(150 * 2, "<i2")
        out = timeline(x, 0, 2)
        np.testing.assert_array_equal(out[:300], x)
        self.assertFalse(out[300:].any())
        self.assertIsNone(gap_summary([0.1] * TICKS, 0))

    def test_missing_landmarks_cannot_close(self):
        cut = DEFAULT_CUT
        self.assertIsNone(gap_summary([0.1] * (restart(cut) - 1), cut))
        s = gap_summary([None] * TICKS, cut)
        for metric in ["close_ms", "open_pct", "reopened"]:
            self.assertIsNone(s[metric])

    def test_three_ticks_and_reopening(self):
        v = [0.2] * TICKS
        v[64:67] = [0.02, 0.02, 0.08]
        v[67:73] = [0.04] * 6
        s = gap_summary(v, 64)
        self.assertEqual(s["close_ms"], 120)
        self.assertEqual(s["open_pct"], round(100 * 55 / 56, 1))
        self.assertTrue(s["reopened"])

    def test_open_ended_pause_excludes_resumed_speech(self):
        v = [0.18] * TICKS
        v[119:160] = [0.01] * 41
        s = gap_summary(v, 119)
        self.assertEqual(s["close_ms"], 0)
        self.assertFalse(s["reopened"])
        self.assertEqual(s["open_pct"], 0)


class ConversationTests(unittest.TestCase):
    def test_frame_boundaries_and_speech(self):
        frames = np.array([0, 255, 255], np.uint8).reshape(3, 1, 1, 1)
        pcm = np.array([0, 300, -32768], np.int16)
        values, last = signals(frames, pcm)
        self.assertEqual(
            values, {"motion": [None, 100.0, 0.0], "speech": [False, True, True]}
        )
        self.assertEqual(signals(frames, pcm, last)[0]["motion"][0], 100.0)


if __name__ == "__main__":
    unittest.main()
