import unittest
from importlib.util import find_spec
from types import SimpleNamespace


@unittest.skipUnless(find_spec("torch"), "Needs torch for graph checks")
class Bare(unittest.TestCase):
    def test_slot_comparability(self):
        from phase3.selective import HistoryReuse
        import torch.nn as nn

        def model(indices):
            blocks = []
            for i in range(48):
                key = nn.Identity()
                if i in indices:
                    key.register_forward_hook(lambda *args: None)
                blocks.append(
                    SimpleNamespace(attn1=SimpleNamespace(to_k=key, to_v=nn.Identity()))
                )
            return SimpleNamespace(transformer_blocks=blocks)

        plain = model([])
        standard = model([0, 24, 47])
        control = HistoryReuse(plain, "single", steps=2, bare=True)
        self.assertEqual(control.slots, HistoryReuse(standard, "single").slots)
        self.assertEqual(len(control.slots), 45)
        for x, extra in [
            (plain, {}),
            (standard, {"bare": True}),
            (plain, {"bare": True, "steps": 4}),
        ]:
            with self.assertRaises(ValueError):
                HistoryReuse(x, "single", **extra)
