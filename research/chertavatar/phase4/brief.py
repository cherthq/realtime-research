"""Rebuild the short Markdown results from the audited Phase 4 tables."""

import argparse
from pathlib import Path

import pandas as pd

from . import (
    crossed_report,
    figure,
    provisional_report,
    quarter_budget,
    raster_report,
    sustain_report,
)


def playback(turns):
    fields = ["case", "phase"]
    marked = turns[turns.case != "search"]
    audio = figure.paired(turns, fields, "mode", "joint7", "calm7", "delay", 48)
    bounds = [
        figure.paired(marked, fields, "mode", "joint7", "calm7", name, 32)
        for name in ("answer_low", "answer_high")
    ]
    a, b = bounds
    if not (
        turns.exact.isin([True]).all()
        and turns.loc[turns.case == "search", ["answer_low", "answer_high"]]
        .isna()
        .all()
        .all()
        and a.index.equals(b.index)
        and a.gain.equals(b.gain)
        and (a[["trial", "control"]] <= b[["trial", "control"]]).all().all()
    ):
        raise ValueError("Audio or answer windows changed during a paired replay")
    return audio, a, b


def change(row):
    return f"{row.control.median():,.2f} → {row.trial.median():,.2f}"


def verdict(value):
    return "Pass" if value else "Fail"


def short_inputs(load):
    """Keep the measured quality gate and the optimistic timing model separate."""
    for panel, repeat in (("Development", False), ("New seed and starts", True)):
        compare = (
            provisional_report.repeat_check if repeat else provisional_report.check
        )
        timing = quarter_budget.observed(load, repeat=repeat).set_index("method")
        budget = timing.loc["startMore"]
        test, motion = compare(load)
        trial = test.loc["startMore"]
        reference = test.loc["joint"]
        span = motion.loc[("qagain" if repeat else "qfirst", "startMore", 8)]
        yield (
            f"| {panel} | {reference.p50:.0f} → {trial.p50:.0f} | "
            f"{int(reference.missed)} → {int(trial.missed)} | "
            f"{span.norm:.1%} | {verdict(trial.pass_test)} | "
            f"{budget.mean_gain:.0f} | {int(budget.later)} |"
        )


def results(root):
    def load(name):
        return pd.read_csv(root / (name + ".csv"))

    compute, _, opening, reply, _ = figure.measures(root)
    audio, a, b = playback(load("idle_turns"))
    cross, _, _ = crossed_report.check(load)
    split = cross.loc[("transfer", "joint")]
    four = cross.loc[("transfer", "base4")]
    raster = raster_report.check(load)
    sustained = sustain_report.check(load)

    yield "## Phase 4 · one H100, offline replays"
    yield ""
    yield (
        "**Reusing exact results made the checkpoint renderer "
        f"{compute.control.median() / compute.trial.median():.2f}× as fast.** "
        f"The first reply sound came at {reply.trial.median() / 1000:.2f} s "
        "with a cached opening. A faster first picture alone cannot remove "
        "the wait for speech."
    )
    yield ""
    yield "Median times in ms. Each row compares matched inputs within one study."
    yield ""
    yield "| Measurement | Pairs | Control → trial | Earlier / same / later |"
    yield "| --- | ---: | ---: | ---: |"
    for label, v in [
        ("Exact reuse, 32 ticks", compute),
        ("Cached opening, first listening packet", opening),
        ("Cached opening, first voiced sample", reply),
        ("Shorter quiet intervals, first voiced sample", audio),
    ]:
        counts = f"{v.gain.gt(0).sum()} / {v.gain.eq(0).sum()} / {v.gain.lt(0).sum()}"
        yield f"| {label} | {len(v)} | {change(v)} | {counts} |"
    yield ""
    yield (
        f"Shorter quiet intervals moved the marked answer earlier on "
        f"{a.gain.gt(0).sum()}/{len(a)} replays. The median window went from "
        f"{a.control.median():,.0f}–{b.control.median():,.0f} to "
        f"{a.trial.median():,.0f}–{b.trial.median():,.0f} ms. "
        f"The p95 changed from {a.control.quantile(0.95):,.0f}–{b.control.quantile(0.95):,.0f} "
        f"to {a.trial.quantile(0.95):,.0f}–{b.trial.quantile(0.95):,.0f} ms. "
        "The 32 replays cover two responses. Search has no answer mark. "
        "These times end at a simulated receiver. A timing gain still requires visual continuity and safe interruption."
    )
    yield ""
    yield (
        f"On {int(split.n)} starts outside the development portraits, "
        f"the 512 × 384 four-step and two-step split renderers took "
        f"{four.p50:.0f} and {split.p50:.0f} ms per block. The split retained "
        f"{split.torso:.0%} of shoulder displacement and changed the number "
        f"of missed ending samples by {int(split.last80):+d}."
    )
    yield ""
    yield "### Can we start with 760 ms of speech instead of 920?"
    yield ""
    yield "| 32 matched starts each | ms/block | Active misses | Shoulder at 320 ms | Quality and timing | Modeled mean gain, ms | Later / 24 |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    yield from short_inputs(load)
    yield ""
    yield (
        "Eight frames per commit versus 16. The last two columns assume future "
        "knowledge of arrivals, p95 service and 160 ms to hand off. They are "
        "estimates on the same 24 turns, with no playback measurement. "
        "Both panels must pass with at least 200 ms estimated mean gain "
        "and no later cases to advance to a paced test."
    )
    yield ""
    yield "### Speed and quality at 768 × 512"
    yield ""
    yield "| Split renderer | Compute ticks/s | Timing | Quality vs four steps |"
    yield "| --- | ---: | --- | --- |"
    for panel in ("primary", "repeat"):
        r = raster.loc[(panel, raster_report.SPLIT)]
        yield f"| {panel} | {r.rate:.2f} | {verdict(r.timing)} | {verdict(r.quality)} |"
    yield ""
    yield "This calculation excludes rests. The continuous test below includes release delay."
    yield ""
    yield "| Continuous test | Requests | p95 ms | Over 640 ms | Result |"
    yield "| --- | ---: | ---: | ---: | --- |"
    for row in sustained.itertuples():
        w, h = sustain_report.SIZES[row.Index]
        timing = (
            f"{row.p95:.1f} | {int(row.late)}"
            if row.clean
            else "thermal stop | unknown"
        )
        yield f"| {w} × {h} | {row.n} | {timing} | {verdict(row.passes)} |"
    yield ""
    yield "These are renderer tests. They do not measure phone delivery or establish a benchmark rank."
    yield ""
    yield "[Decisions and limitations](../../PHASE4.md) · [Reproduce the numbers](../../phase4/README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=figure.ROOT)
    cli.add_argument(
        "--write",
        action="store_true",
        help="Save results.md alongside the measurements",
    )
    args = cli.parse_args()
    report = "\n".join(results(args.root)) + "\n"
    if args.write:
        (args.root / "results.md").write_text(report, encoding="utf8", newline="\n")
    else:
        print(report, end="")
