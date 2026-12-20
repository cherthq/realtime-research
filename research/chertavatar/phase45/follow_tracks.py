"""Private input checks and non-identifying summaries for the silent-prefix study."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .face_report import spans
from .follow_mouth import PEOPLE, SEEDS
from .long_face import TICK, UNIFORM, duration, measured


def rows(p):
    return [json.loads(q) for q in p.read_text().splitlines()]


def identity(row):
    return row["portrait"], row["seed"], row["past"]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate(root):
    """Recompute matched identities from the underlying hashes, including repeats."""
    forks = root / "forks01"
    a = rows(forks / "clips.jsonl")
    b = rows(root / "forkwhole01" / "clips.jsonl")
    checks = rows(forks / "prefix.jsonl")
    variants = {(*identity(x), x["future"]): x for x in a}
    grid = set(itertools.product(PEOPLE, SEEDS, (0, 1), (0, 1)))
    if (
        len(variants) != len(a)
        or set(variants) != grid
        or len(b) != 16
        or len(checks) != 36
    ):
        raise ValueError("Incomplete comparison")
    controls = {(x["portrait"], x["seed"]): x for x in b}
    if set(controls) != set(itertools.product(PEOPLE, SEEDS)):
        raise ValueError("Missing control")
    verified = []
    for item in checks:
        k, s, h = identity(item)
        first, second, again = item["tests"]
        if first != again or any(
            first[key] != second[key] for key in ("prefix", "mid")
        ):
            raise ValueError("Unreliable replay or inconsistent prefix")
        if first["rgb"] == second["rgb"] or not first["mid"]["kv"]:
            raise ValueError("Invalid negative or positive control")
        if not item["pilot"]:
            quiet = variants[k, s, h, 0]
            voice = variants[k, s, h, 1]
            if (
                quiet["start"] != voice["start"]
                or quiet["start"][2] != variants[k, s, 1 - h, 0]["start"][2]
            ):
                raise ValueError("Inconsistent fork")
            if not h and quiet["start"] != controls[k, s]["start"]:
                raise ValueError("Unmatched whole-block control")
            for i, result in enumerate([first, second]):
                clip = variants[k, s, h, i ^ item["swap"]]
                if clip["sha"] != result["rgb"] or clip["end"] != result["end"]:
                    raise ValueError("Mismatched continuation")
        verified.append(
            {
                "portrait": k,
                "seed": s,
                "past": h,
                "pilot": item["pilot"],
                "same_replay": True,
                "same_prefix": True,
                "same_midpoint": True,
                "different_rgb": True,
                "prefix": first["prefix"],
                "midpoint": fingerprint(first["mid"]),
            }
        )
    keys = {(r["portrait"], r["seed"], r["past"]) for r in verified if not r["pilot"]}
    if keys != set(itertools.product(PEOPLE, SEEDS, (0, 1))):
        raise ValueError("Missing midpoint")
    return pd.DataFrame(verified), a, b


def closure(gap):
    """Milliseconds to four consecutive at/below threshold. Negative means censored."""
    v = next((a for a, b in spans(np.asarray(gap) <= 0.08) if b - a >= 4), None)
    return -1 if v is None else 40 * v


def scales(directory):
    refs = {}
    for k in PEOPLE:
        for mirror in (0, 1):
            x = measured(directory, "longc" + k[-2:], k, mirror, "mirror10")
            refs[k, mirror] = np.nanpercentile(
                x[UNIFORM & (TICK < 800), :2], 90, axis=0
            )
    return refs


def eyes(lid):
    return [(int(a), int(b)) for a, b in spans(lid < 0.65) if b - a >= 10]


def amount(u):
    return float(np.mean(abs(u[8:] - u[:-8])))


def starts(gap):
    """Exploratory check separating a real reopening from a decaying gap.

    Require four closed samples to arm, then four high samples.
    Yield the first high tick without interpreting it as speech.
    """
    closed = open_ticks = 0
    armed = False
    for i, value in enumerate(gap):
        if not np.isfinite(value):
            raise ValueError("Missing lip gap")
        closed = closed + 1 if value <= 0.08 else 0
        open_ticks = open_ticks + 1 if value > 0.08 else 0
        armed = armed or closed >= 4
        if armed and open_ticks >= 4:
            armed = False
            yield i - 3


def openings(gap):
    return sum(1 for _ in starts(gap))


def measure(x, obs, scale, flip):
    if not np.array_equal(x.i, np.arange(96)) or not x.ok.eq(1).all():
        raise ValueError("Incomplete face track. Check failures before pooling.")
    g = x.gape.to_numpy()
    lid = (x[["left", "right"]].to_numpy() / scale).mean(axis=1)
    head = x[["cx", "cy"]].to_numpy()
    if not np.isfinite(np.column_stack([g, lid, head])).all():
        raise ValueError("Non-finite observations")
    row = {k: obs[k] for k in ("arm", "portrait", "seed", "past", "future", "name")}
    return dict(
        **row,
        mirror=flip,
        valid=len(x),
        g0_320=amount(g[:32]),
        g16_320=amount(g[:16]),
        g96_320=amount(g),
        open0=np.mean(g[:32] > 0.08),
        open96=np.mean(g > 0.08),
        reopen0=openings(g[:32]),
        reopen96=openings(g),
        rise0=np.maximum(g[8:32] - g[:24], 0).mean(),
        fall0=np.maximum(g[:24] - g[8:32], 0).mean(),
        late_idle=amount(g[32:]),
        close0=closure(g[:32]),
        close54=closure(g[54:]),
        g2=g[2],
        g10=g[10],
        max0=g[:32].max(),
        speech=g[32:54].mean(),
        onset=g[34:42].mean(),
        peak=g[32:54].max(),
        head0=np.mean(np.linalg.norm(head[8:32] - head[:24], axis=1)),
        head96=np.mean(np.linalg.norm(head[8:] - head[:-8], axis=1)),
        lid=np.median(lid),
        low=np.mean(lid < 0.65),
        **duration(np.arange(96), lid),
    ), eyes(lid)


def compare(frame):
    for (k, seed, mirror), q in frame.groupby(["portrait", "seed", "mirror"]):
        (whole,) = q[q.arm == "whole"].itertuples()
        x = q[q.arm == "split"].set_index(["past", "future"])
        a = x.loc[0, 0]
        c = x.loc[1, 0]
        b = x.loc[0, 1]
        d = x.loc[1, 1]
        yield {
            "portrait": k,
            "seed": seed,
            "mirror": mirror,
            "quiet": a.g0_320,
            "after_talk": c.g0_320,
            "change": c.g0_320 - a.g0_320,
            "first16": c.g16_320 - a.g16_320,
            "quiet_open": a.open0,
            "talk_open": c.open0,
            "closes": c.close0,
            "after_word": b.close54,
            "after_both": d.close54,
            "whole": whole.g0_320,
            "split_effect": a.g0_320 - whole.g0_320,
            "split96": a.g96_320,
            "whole96": whole.g96_320,
            "split_effect96": a.g96_320 - whole.g96_320,
            "onset_quiet": b.onset - a.onset,
            "onset_talk": d.onset - c.onset,
            "speech_quiet": b.speech - a.speech,
            "speech_talk": d.speech - c.speech,
            "head_after": c.head0 - a.head0,
            "head_split": a.head96 - whole.head96,
            "low_split": a.low - whole.low,
            "lim0": a.g10 - a.g2,
            "lim1": c.g10 - c.g2,
        }


def match_body(root, tracks):
    """Retain low-coverage clips, so exclusions are visible for both clocks."""
    base = tracks.loc[
        tracks.mirror == 0, ["name", "portrait", "seed", "arm", "past", "future"]
    ]
    x = pd.read_csv(root / "body01" / "body.csv")
    keys = set(itertools.product(base.name, ("raw", "display")))
    if len(x) != len(keys) or set(zip(x.name, x.clock)) != keys:
        raise ValueError("Incomplete body grid")
    matched = x.merge(base, on="name", validate="m:1")
    if (
        (matched.n <= 2).any()
        or (matched.valid < 0).any()
        or (matched.valid > matched.n - 2).any()
    ):
        raise ValueError("Invalid shoulder counts")
    matched["coverage"] = matched.valid / (matched.n - 2)
    return matched


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    o = p.parse_args()
    o.out.mkdir(exist_ok=True, parents=True)
    checks, split, whole = validate(o.root)
    refs = scales(o.archive)
    records, events = [], []
    for folder, clips in [("faces01", split), ("faceswhole01", whole)]:
        t = pd.read_csv(o.root / folder / "tracks.csv")
        if len(t) != 192 * len(clips) or set(t.name) != {c["name"] for c in clips}:
            raise ValueError("Bad clip manifest")
        for item in clips:
            for flip in (0, 1):
                x = t[(t.name == item["name"]) & (t.flip == flip)]
                row, windows = measure(x, item, refs[item["portrait"], flip], flip)
                records.append(row)
                for start, stop in windows:
                    events.append(
                        {
                            "name": item["name"],
                            "mirror": flip,
                            "start": start,
                            "stop": stop,
                        }
                    )
    t = pd.DataFrame(records)
    for name, df in [
        ("prefix", checks),
        ("tracks", t),
        ("fork_pairs", pd.DataFrame(compare(t))),
        ("spells", pd.DataFrame(events, columns=["name", "mirror", "start", "stop"])),
    ]:
        df.to_csv(o.out / f"{name}.csv", index=False, float_format="%.8f")
    match_body(o.root, t).to_csv(
        o.out / "fork_body.csv", index=False, float_format="%.8g"
    )
    print("paired and verified", len(t), "tracks", len(events), "spells")


if __name__ == "__main__":
    main()
