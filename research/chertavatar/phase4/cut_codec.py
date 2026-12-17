"""Counterfactual H.264 groups at the interruption with all RGB held fixed.

The actual baseline keeps the group. The original suffix repair starts a
new group. Replay each motion with both schedules before comparing them.
"""

import argparse
import hashlib
import json
import time

import numpy as np


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def frames(parent, name):
    x = np.load(parent / (name + ".npy"), allow_pickle=False)
    if digest(x) != name or x.shape != (32, 384, 512, 3) or x.dtype != np.uint8:
        raise ValueError("Mismatched RGB input")
    return x


def alternatives(images, prefix):
    from video_codec import encode

    from phase2.codec_probe import decoded

    from .continuity import packet

    original = encode(images[:16], True)
    head, token = packet(images[:8], 0, None)
    if prefix is not None and head != prefix:
        raise ValueError("Committed bytes changed")
    # Simulate the earlier encoder having consumed the rest of this group.
    # Rebuild on a clean encoder and verify the committed bytes before reuse.
    token.encoder = None
    start = time.perf_counter()
    body, state = packet(images[8:16], 8, token)
    elapsed = time.perf_counter() - start
    if state is None or head + body != original:
        raise ValueError("Unverified continuation")
    arm = head + encode(images[8:16], True)
    back = encode(images[16:], True)
    x, y = [np.stack(list(decoded(v + back))) for v in (original, arm)]
    if (
        x.shape != images.shape
        or y.shape != images.shape
        or not np.array_equal(x[:8], y[:8])
        or not np.array_equal(x[16:], y[16:])
    ):
        raise ValueError("Changed pictures outside replacement")
    return head, x, y, len(original), len(arm), elapsed * 1000


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from inputs import ROOT

    src = ROOT.parent / "cutjump"
    rows = [json.loads(l) for l in (src / "trials.jsonl").read_text().splitlines()]
    if (
        len(rows) != 32
        or len(rows) != json.loads((src / "complete.json").read_text())["rows"]
    ):
        raise ValueError("Incomplete interruption grid")
    n = 0
    for case in rows:
        prefix = None
        for m, arm in zip(case["methods"][:2], ("original", "repair"), strict=True):
            if m["method"] != arm:
                raise ValueError("Wrong repair order")
            rgb = frames(src, m["raw"])
            prefix, keep, reset, k, r, ms = alternatives(rgb, prefix)
            same = arm == "original"
            if (
                digest(keep if same else reset) != m["wire"]
                or (k if same else r) != m["split"]
                or k != m["whole"]
            ):
                raise ValueError("Original packet reproduction failed")
            with (ROOT / "recoded.jsonl").open("a") as f:
                for label, result, size in (("reset", reset, r), ("keep", keep, k)):
                    path = digest(result)
                    np.save(ROOT / (path + ".npy"), result, allow_pickle=False)
                    rec = {p: case[p] for p in ("key", "index", "phase", "tick")}
                    rec.update(
                        method=arm,
                        variant=label,
                        size=size,
                        replay_ms=ms,
                        wire=path,
                        verified=True,
                    )
                    print(json.dumps(rec, allow_nan=False), file=f)
                    n += 1
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    main()
