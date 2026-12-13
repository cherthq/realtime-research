"""Private inputs live outside the checkout. Match recordings by content."""

import hashlib
import json
import os
from pathlib import Path

ASSETS = Path(os.environ["CHERT_ASSETS"])
ROOT = Path(os.environ["CHERT_OUTPUT"]) / os.environ["CHERT_JOB"]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cases():
    rows = json.loads(Path(__file__).with_name("cases.json").read_text())
    folder = ASSETS / "continuous"
    found = {digest(path): path.parent.name for path in folder.glob("*/recorded.pcm")}
    for row in rows:
        if row["pcm_sha"] not in found:
            raise ValueError(f"Missing or changed source audio for {row['key']}")
        row["source"] = found[row["pcm_sha"]]
        if digest(folder / row["source"] / "reference.mp4") != row["video_sha"]:
            raise ValueError("Reference recording hash mismatch")
    return rows
