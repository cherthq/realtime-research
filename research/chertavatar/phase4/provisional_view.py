"""Paired playback of short-window and recording × portrait replays."""

import argparse
import json

EXTRA = {
    "rasterview": (
        "papergrid",
        "768 × 512",
        "All three render the same speech. Compare the shoulder turn, the final syllable and movement during the pause. The third receives less audio before its first half. These are compressed offline clips with the same playback speed.",
    ),
    "againview": (
        "quartercheck",
        "Short packet repeat",
        "The left side uses 16 frames per commit. The right uses eight, with four more audio ticks on the first request in each block. Check the last syllable, the first word after the pause and shoulder motion.",
    ),
    "gridview": (
        "solver",
        "Which step?",
        "All four versions see the same audio and return whole blocks. The second skips the early evaluation. The third also omits the late evaluation. Only the fourth uses the learned correction. Compare the shoulders and speech at the pause.",
    ),
    "durationview": (
        "cueclock",
        "Speaking cue length",
        "The first two use the same two-packet onset rule. The shorter packet halves its duration. The third restores the time in speech. The fourth shares a decision across consecutive packets, with a release for a new sound.",
    ),
    "budgetview": (
        "budget",
        "More context",
        "All four commit eight frames. The numbers give the input available at each of four decisions, in 40 ms ticks. Compare the start of speech and shoulder motion. The replay excludes the time to wait for that input.",
    ),
}


def presentation(crossed, extra=None):
    """Each label maps to one job per timing panel, in display order."""
    if crossed:
        from .crossed import SCHEDULE
        from .generalization import PORTRAITS, SEED

        expected = {
            (f"case-{i}-{p}", shift)
            for i in range(1, 5)
            for p in PORTRAITS
            for shift, _ in SEED.values()
        }
        groups = [[] for _ in range(4)]
        for job, (_, steps, arms) in SCHEDULE.items():
            for method in arms:
                side = (
                    0
                    if steps == 4
                    else ("adaptive", "joint", "hold28").index(method) + 1
                )
                groups[side].append((job, method))
        labels = ["Four steps", "Two steps", "Split", "Split + cue"]
    else:
        from .phaseangle import CASES, RESTART
        from .provisional import TRIALS

        expected = {(k, o) for k in CASES for o in RESTART}
        groups = [
            [(job, arms[0])] for job, arms in {"cuelast": ("joint",), **TRIALS}.items()
        ]
        labels = ["16 ticks", "8 · Cached", "8 · Refreshed"]
    if extra is not None:
        if extra not in EXTRA or crossed != (extra == "gridview"):
            raise ValueError("Wrong comparison family")
        if crossed:
            groups = [
                [(prefix + c + suffix, "adaptive") for c in ("a", "b")]
                for prefix, suffix in (
                    ("cross", "4"),
                    ("grid", "late"),
                    ("grid", "bare"),
                    ("cross", "2"),
                )
            ]
            labels = ["4 steps", "3 steps", "2 · Base", "2 · Adapted"]
        elif extra == "rasterview":
            from .published_grid import JOBS, SHIFTS

            expected = {(k, o) for k in CASES for o in SHIFTS}
            groups = [[(job, arm)] for job, (_, arm) in JOBS.items()]
            labels = ["Four steps", "Two steps", "Two · Split"]
        elif extra == "againview":
            from .depth import OFF_GRID
            from .quarter_input import FRESH

            expected = {(k, o) for k in CASES for o in OFF_GRID}
            groups = [[(k, v[0])] for k, v in FRESH.items()]
            labels = ["16 · Original", "8 · Extended first input"]
        elif extra == "durationview":
            from .prompt_length import TRIALS as CUE

            groups = [groups[0], groups[2], *([(k, v[0])] for k, v in CUE.items())]
            labels = ["16 · 2 cues", "8 · 2 cues", "8 · 4 cues", "8 · Paired"]
        else:
            from .quarter_input import BUDGETS
            from .quarter_input import TRIALS as EXTENT

            groups = [
                groups[2],
                *([(k, EXTENT[k][0])] for k in ("qmiddle", "qfirst", "qfurther")),
            ]
            labels = [
                " / ".join(
                    str(8 * (i + 1) + look)
                    for i, look in enumerate(BUDGETS[pair[0][1]])
                )
                for pair in groups
            ]
    return expected, groups, labels


def gather(groups, expected, read):
    result = []
    for group in groups:
        left = {}
        for job, method in group:
            items = read(job, method)
            if items.keys() & left.keys():
                raise ValueError("Overlapping comparison rows")
            left.update({k: (job, v) for k, v in items.items()})
        if left.keys() != expected:
            raise ValueError("Incomplete comparison")
        result.append(left)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--crossed", action="store_true")
    cli.add_argument("--extra", choices=EXTRA)
    args = cli.parse_args()
    crossed = args.crossed
    import numpy as np
    import score
    from inputs import ASSETS, ROOT, cases

    from phase3.score_review import write

    from .generalization import roster
    from .wide_pair import clips

    expected, groups, _ = presentation(crossed, args.extra)
    shape = (512, 768, 3) if args.extra == "rasterview" else (384, 512, 3)
    sources = {r["key"]: r["source"] for r in (roster(cases()) if crossed else cases())}
    by = gather(groups, expected, lambda job, arm: clips(job, arm, all_cases=True))
    for key, shift in sorted(expected):
        entry = by[0][key, shift][1]
        inputs = []
        digests = []
        for group in by:
            job, current = group[key, shift]
            if key not in sources or any(
                entry[f] != current[f]
                for f in ("offset", "pause", "seed", "noise_sha", "stress")
            ):
                raise ValueError("Different source or random stream")
            sample = current["digest"]
            rgb = np.load(ROOT.parent / job / (sample + ".npy"), allow_pickle=False)
            if (
                score.sha(rgb) != sample
                or rgb.shape[1:] != shape
                or rgb.dtype != np.uint8
            ):
                raise ValueError("Image mismatch")
            inputs.append(rgb)
            digests.append(sample)
        name = f"{key}-{shift}"
        sound = ASSETS / "continuous" / sources[key] / "recorded.pcm"
        n = write(
            ROOT / (name + ".mp4"),
            np.concatenate(inputs, axis=2),
            entry,
            sound,
            cover=False,
        )
        score.append(
            "movies.jsonl",
            {
                "name": name,
                "key": key,
                "shift": shift,
                "shown": n,
                "ticks": len(inputs[0]),
                "digests": digests,
            },
        )
    (ROOT / "complete.json").write_text(json.dumps({"clips": len(expected)}))


if __name__ == "__main__":
    main()
