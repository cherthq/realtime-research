import unittest
from unittest.mock import Mock

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch for the staging helper")
class PromptSwitch(unittest.TestCase):
    def test_preemption_and_delayed_submit(self):
        from phase45.pipeline import Pipeline

        for first in (1, 2, 3):
            p = Pipeline("overlap" + str(first))
            self.assertEqual(first, p.first)
            p.head = object()
            p.alts = {"quiet": object(), "onset": object()}
            p.stash = {
                (name, first): object() for name in ("quiet", "onset", "speaking")
            }
            p.submit = Mock()
            p.flip = Mock()
            p.armed = True
            p.stage("quiet")
            p.stage("onset")
            p.stage("onset")
            p.submit.assert_not_called()
            self.assertEqual(set(p.alts), {"quiet", "speaking"})
            self.assertEqual(p.switches, 2)
            with self.assertRaises(RuntimeError):
                p.ready(1)
            for step in range(4):
                p.ready(step)
            p.submit.assert_called_once_with("onset")
            p.stage("onset")
            p.ready(0)
            self.assertEqual(p.submit.call_count, 1)
            p.stage("speaking")
            p.ready(0)
            self.assertEqual(p.submit.call_count, 2)
            p.submit.assert_called_with("speaking")

    def test_failed_launch_does_not_clear_request(self):
        from phase45.pipeline import Pipeline

        p = Pipeline("overlap2")
        p.armed = True
        p.request = p.profile
        p.submit = Mock(side_effect=RuntimeError("transfer"))
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            p.ready(0)
        self.assertEqual(p.request, p.profile)


if __name__ == "__main__":
    unittest.main()
