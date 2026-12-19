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

    def test_archive_covers_kernel_and_shared_renderer(self):
        import json
        from unittest.mock import patch
        from zipfile import ZipFile
        from phase45 import provenance as p

        with TemporaryDirectory() as d:
            root = Path(d)
            ledger = root / "jobs.tsv"
            archive = root / "study.zip"
            ledger.write_text("job\trevision\ttask\nsample\taaaaaaa\trowpack\n")
            files = {k: b"common" for k in p.SUPPORT}
            files.update(
                {"phase45/rowpack.py": b"code", "phase45/rowpack.cu": b"kernel"}
            )
            with (
                ZipFile(archive, "x") as out,
                patch.object(p, "revision", return_value=("a" * 40, files)),
            ):
                rows = list(p.manifest(root, ledger, out))
            self.assertEqual(p.verify_archive(archive, rows), 3)
            with ZipFile(archive) as f:
                table = json.loads(f.read("index.json"))["a" * 40]
            self.assertEqual(table["phase45/rowpack.cu"], identity(b"kernel"))
            for f in ("phase45/rowpack.cu", "playground/renderer.py"):
                self.assertNotEqual(
                    p.tree_digest({**table, f: identity(b"changed")}),
                    rows[0]["tree_sha256"],
                )
            with self.assertRaises(ValueError):
                p.tree_digest({**table, "../private.py": identity(b"unexpected")})
            with self.assertRaises(ValueError):
                p.verify_archive(archive, [{**rows[0], "tree_sha256": "1" * 64}])
            with ZipFile(archive, "a") as f:
                f.writestr("other", "unexpected")
            with self.assertRaises(ValueError):
                p.verify_archive(archive, rows)


@unittest.skipUnless(find_spec("pandas"), "evidence environment needs pandas")
class Proof(unittest.TestCase):
    def test_lit_periods_use_only_original_threshold(self):
        import numpy as np
        from phase45.durability import periods

        baseline = np.full(45024, 120.0)
        variant = np.full(45024, 190.0)
        variant[799] = 60
        baseline[800] = 59
        variant[44799] = 59
        variant[44800:] = 0
        self.assertEqual(list(np.nonzero(~periods(baseline, variant))[0]), [1, 55])
        with self.assertRaises(ValueError):
            periods(baseline[:-1], variant)

    def test_one_dominant_failure(self):
        import pandas as pd
        from phase45.durability import breakdown

        data = []
        for g, a, b in (("dev", 150, 3), ("shared", 40, 0), ("new", 0, 1)):
            data.append(
                dict(
                    group=g,
                    seed=1,
                    dark_a=a,
                    dark_b=b,
                    dark_saved=a - b,
                    jumps_saved=1,
                    black_a=0,
                    black_b=0,
                    actions=7,
                    blocks=100,
                    more_late=0,
                    more_frozen=0,
                    more_black_events=0,
                    in_range=True,
                    movement_8=1,
                    movement_32=1,
                    movement_64=1,
                )
            )
        transfer = list(breakdown(pd.DataFrame(data)))[-1]
        self.assertEqual(transfer["n"], 2)
        self.assertEqual(transfer["min_saved_excluding_one"], -1)
        self.assertEqual(transfer["new_dark"], 1)
        self.assertEqual(transfer["seeds"], 1)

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
