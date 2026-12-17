"""Verify the first coded picture with speech on the existing receiver clock."""

import argparse
import hashlib
import json
import re


def keyframe(frame):
    for value in re.findall(rb"\x00\x00\x01(.)", frame, flags=re.DOTALL):
        kind = value[0] & 31
        if kind in (1, 5):
            return kind == 5
    raise ValueError("Expected a coded H.264 picture")


def inspect(source, row):
    path = source / "{name}-{phase}-{mode}.h264".format(**row)
    packets = row["packets"]
    start = next(p[0] for p in packets if p[2])
    tick = 0
    reset = None
    with path.open("rb") as file:
        for p, size, expected in zip(
            packets, row["video_bytes"], row["video_digests"], strict=True
        ):
            if size <= 0 or p[0] != tick:
                raise ValueError("Video clock gap")
            data = file.read(size)
            if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Picture digest mismatch")
            if tick == start:
                reset = keyframe(data)
            tick += p[1]
        if file.read(1) or reset is None:
            raise ValueError("Trailing coded bytes or missing join")
    return path, start, tick, reset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+")
    jobs = parser.parse_args().jobs
    import score
    from inputs import ROOT

    written = 0
    for job in jobs:
        source = ROOT.parent / job
        for row in score.rows(source / "playback.jsonl"):
            _, start, _, reset = inspect(source, row)
            prior = next(p[1] for p in row["packets"] if p[0] + p[1] == start)
            score.append(
                "events.jsonl",
                {
                    "case": row["name"],
                    "mode": row["mode"],
                    "phase": row["phase"],
                    "tick": start,
                    "reset": reset,
                    "prior": prior,
                },
            )
            written += 1
    (ROOT / "complete.json").write_text(
        json.dumps({"jobs": jobs, "rows": written, "release": False})
    )


if __name__ == "__main__":
    main()
