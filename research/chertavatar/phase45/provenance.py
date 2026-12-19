"""Record the exact source files read at an isolated revision.

Never include the text of a source file or private environment in this table.
This checks the research entry point, not dynamic shared libraries, inputs or
remote code outside the isolated study. Keep the matching source history.
"""

import argparse
import csv
import json
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path


def identity(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


# Files outside phase45 that differed between runs. Everything else in the
# base checkout is a prerequisite, alongside the worker and vendor packages.
ROOT = "research/chertavatar/"
SUPPORT = (
    "phase2/pace.py",
    "phase2/simulate.py",
    "phase2/windows.py",
    "phase3/cues.py",
    "phase3/graphs.py",
    "phase3/schedule_cache.py",
    "phase3/selective.py",
    "phase4/shoulder_path.py",
    "phase4/torso.py",
    "playground/renderer.py",
    "replay/fixed.py",
)


def allowed(key):
    return key in SUPPORT or re.fullmatch(r"phase45/[a-z0-9_]+\.(?:py|sh|html|cu)", key)


def tree_digest(index):
    if not index or not all(
        allowed(k) and re.fullmatch("[a-f0-9]{64}", v) for k, v in index.items()
    ):
        raise ValueError("Invalid study source entry")
    entries = "".join(f"{v}  {k}\n" for k, v in sorted(index.items()))
    return identity(entries.encode())


def revision(root, rev):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    if not re.fullmatch("[0-9a-f]{7,40}", rev):
        raise ValueError("Unrecognized revision")
    commit = git("rev-parse", "--verify", rev + "^{commit}").decode("ascii").strip()
    paths = [ROOT + k for k in ("phase45", *SUPPORT)]
    src = io.BytesIO(git("archive", "--format=tar", commit, "--", *paths))
    with tarfile.open(fileobj=src) as t:
        files = {
            k.name[len(ROOT) :]: t.extractfile(k).read().replace(b"\r\n", b"\n")
            for k in t
            if k.isfile() and k.name.startswith(ROOT) and allowed(k.name[len(ROOT) :])
        }
    if set(SUPPORT).difference(files):
        raise ValueError("Missing shared code")
    return commit, files


def manifest(base, ledger, archive=None):
    """Read each revision once. Include the CUDA source when present."""
    cache = {}
    index = {}
    seen = set()
    with ledger.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rev = row["revision"]
            if rev not in cache:
                commit, files = revision(base, rev)
                hashes = {k: identity(v) for k, v in files.items()}
                if archive:
                    for name, digest in hashes.items():
                        if digest not in seen:
                            archive.writestr("files/" + digest, files[name])
                            seen.add(digest)
                cache[rev] = commit, tree_digest(hashes), hashes
                index[commit] = hashes
            commit, total, hashes = cache[rev]
            name = row["task"] + ".py"
            yield dict(
                job=row["job"],
                revision=commit,
                tree_sha256=total,
                module=name,
                source_sha256=hashes["phase45/" + name],
            )
    if archive:
        archive.writestr("index.json", json.dumps(index, sort_keys=True))


def verify_archive(path, rows):
    """Reject unknown paths and check all archived code against the job table."""
    with ZipFile(path) as f:
        index = json.loads(f.read("index.json"))
        if set(index) != {r["revision"] for r in rows}:
            raise ValueError("Revisions differ from ledger")
        roots = {rev: tree_digest(files) for rev, files in index.items()}
        for row in rows:
            rev = row["revision"]
            table = index[rev]
            if (
                not re.fullmatch("[a-f0-9]{40}", rev)
                or roots[rev] != row["tree_sha256"]
                or table["phase45/" + row["module"]] != row["source_sha256"]
            ):
                raise ValueError("Archive does not match study source")
        files = {v for rev in index for v in index[rev].values()}
        for digest in files:
            if hashlib.sha256(f.read("files/" + digest)).hexdigest() != digest:
                raise ValueError("Corrupt archive member")
        paths = {"index.json"} | {"files/" + v for v in files}
        if set(f.namelist()) != paths or len(f.namelist()) != len(paths):
            raise ValueError("Unexpected archive member")
        return len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("ledger", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    if args.archive:
        with ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=9) as archive:
            rows = list(manifest(args.root, args.ledger, archive))
        print(verify_archive(args.archive, rows), "verified source files")
    else:
        rows = list(manifest(args.root, args.ledger))
    with args.output.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "jobs", len({x["revision"] for x in rows}), "revisions")


if __name__ == "__main__":
    main()
