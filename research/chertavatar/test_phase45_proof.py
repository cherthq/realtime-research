"""Regressions for the portable evidence checks. Input files are synthetic."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import find_spec

from phase45.provenance import identity
from phase45.intervals import exact


class Revision(unittest.TestCase):
    def test_crlf(self):
        self.assertEqual(identity(b"a\r\nb\r\n"), hashlib.sha256(b"a\nb\n").hexdigest())
        self.assertNotEqual(identity(b"a\r\nb"), identity(b"a b"))


@unittest.skipUnless(find_spec("pandas"), "evidence environment needs pandas")
class Proof(unittest.TestCase):
    def test_modified_outcome(self):
        import pandas as pd
        from phase45.evidence import verify_speed

        rows = [
            dict(
                job="example",
                key=k,
                i=i,
                control="split",
                trial="fast",
                steps=4,
                seed=22,
                rgb=1,
                latent=1,
                cue=1,
                state=1,
                a_ms=1000 + i,
                a_front=600 + i,
                a_back=400,
                b_ms=600 + i,
                b_front=350 + i,
                b_back=250,
            )
            for i in range(4)
            for k in ("x", "y")
        ]
        x = pd.DataFrame(rows)
        with TemporaryDirectory() as folder:
            csv = Path(folder) / "paired.csv"
            pd.DataFrame(exact(rows)).to_csv(csv, index=False)
            z = pd.read_csv(csv)
        self.assertEqual(verify_speed(x, z), 8)
        for key, value in [
            ("state", 0),
            ("rgb", 0),
            ("a_front", 420),
            ("b_ms", -1),
            ("steps", 2),
            ("i", 1),
        ]:
            broken = x.copy()
            broken.loc[0, key] = value
            with self.assertRaises((ValueError, AssertionError)):
                verify_speed(broken, z)

    def test_revision_hash(self):
        import pandas as pd
        import contextlib
        import io
        from phase45.evidence import ledger

        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = dict(
                job="job",
                revision="bc5b815",
                kind="cpu",
                task="drift",
                arguments="--help",
                exit=0,
                status="complete",
                values="{}",
            )
            source = dict(
                job="job",
                revision="bc5b815" + "0" * 33,
                tree_sha256="e" * 64,
                module="drift.py",
                source_sha256="a" * 64,
            )
            pd.DataFrame([run]).to_csv(root / "results.tsv", sep="\t", index=False)
            pd.DataFrame([source]).to_csv(root / "sources.csv", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ledger(root), {"job"})
            for key, value in [
                ("source_sha256", "short"),
                ("revision", "a" * 40),
                ("module", "other.py"),
            ]:
                pd.DataFrame([{**source, key: value}]).to_csv(
                    root / "sources.csv", index=False
                )
                with self.assertRaises(ValueError):
                    ledger(root)
