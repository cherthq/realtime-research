import unittest

import numpy as np

from phase45.revision import FS, decisions, incoming


class RevisionTests(unittest.TestCase):
    def test_activity_reads_no_extra_sound(self):
        pcm = np.arange(39 * FS, dtype=np.int16)
        a = incoming(pcm[:0], pcm[: 23 * FS], second=False)
        self.assertTrue(np.array_equal(a, pcm[: 16 * FS]))
        b = incoming(a, pcm[16 * FS :], second=True)
        self.assertTrue(np.array_equal(b, pcm[: 32 * FS]))
        with self.assertRaises(ValueError):
            incoming(a, pcm, second=True)
        with self.assertRaises(ValueError):
            incoming(a, pcm[-23 * FS :], second=False)

    def test_cue_and_attention_are_separate(self):
        self.assertEqual(decisions("plain"), (False, False))
        self.assertEqual(decisions("renew"), (True, False))
        self.assertEqual(decisions("recount"), (False, True))
        self.assertEqual(decisions("combined"), (True, True))
        with self.assertRaises(ValueError):
            decisions("unknown")
