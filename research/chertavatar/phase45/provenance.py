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


def revision(root, rev, relative):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    if not re.fullmatch("[0-9a-f]{7,40}", rev):
        raise ValueError("Unrecognized revision")
    commit = git("rev-parse", "--verify", rev + "^{commit}").decode("ascii").strip()
    src = io.BytesIO(git("archive", "--format=tar", commit, "--", relative))
    with tarfile.open(fileobj=src) as t:
        files = [
            k.name for k in t if k.isfile() and k.name.endswith((".py", ".sh", ".html"))
        ]
        hashes = {Path(k).name: identity(t.extractfile(k).read()) for k in files}
    if not files or len(hashes) != len(files):
        raise ValueError("Missing or ambiguous source history")
    payload = "".join(f"{digest}  {path}\n" for path, digest in sorted(hashes.items()))
    return commit, identity(payload.encode()), hashes


def manifest(base, ledger):
    folder = "research/chertavatar/phase45"
    cache = {}
    with ledger.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rev = row["revision"]
            if rev not in cache:
                cache[rev] = revision(base, rev, folder)
            commit, total, hashes = cache[rev]
            name = row["task"] + ".py"
            yield dict(
                job=row["job"],
                revision=commit,
                tree_sha256=total,
                module=name,
                source_sha256=hashes[name],
            )


def snapshot(root, rows, path):
    """Optional private archive of *study source only* for replay after host rotation."""
    rel = "research/chertavatar/phase45/"
    index = {}
    seen = set()
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=9) as dest:
        for row in rows:
            rev = row["revision"]
            if rev not in index:
                if not re.fullmatch("[a-f0-9]{40}", rev):
                    raise ValueError("Expected full revision")
                content = subprocess.check_output(
                    ["git", "-C", str(root), "archive", "--format=tar", rev, "--", rel]
                )
                table = {}
                with tarfile.open(fileobj=io.BytesIO(content)) as src:
                    for member in src:
                        if not member.isfile() or not member.name.startswith(rel):
                            continue
                        key = member.name[len(rel) :]
                        if not re.fullmatch(r"[a-z0-9_]+\.(py|sh|html)", key):
                            continue
                        code = src.extractfile(member).read().replace(b"\r\n", b"\n")
                        digest = identity(code)
                        if digest not in seen:
                            dest.writestr("files/" + digest, code)
                            seen.add(digest)
                        table[key] = digest
                index[rev] = table
            table = index[rev]
            tree = "".join(f"{v}  {k}\n" for k, v in sorted(table.items()))
            if (
                identity(tree.encode()) != row["tree_sha256"]
                or table[row["module"]] != row["source_sha256"]
            ):
                raise ValueError("Archive does not match study source")
        dest.writestr("index.json", json.dumps(index, sort_keys=True))
    print(len(index), "versions", len(seen), "unique files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("ledger", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    rows = list(manifest(args.root, args.ledger))
    with args.output.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if args.archive:
        snapshot(args.root, rows, args.archive)
    print(len(rows), "jobs", len({x["revision"] for x in rows}), "revisions")


if __name__ == "__main__":
    main()
