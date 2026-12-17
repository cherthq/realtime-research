"""Pair the older checkpoint and optimized exact renderer with two encoder timings."""

from pathlib import Path

from phase3.pace import MODES, main

from .rewind import watch

STUDY = {
    "source7": "source7",
    "exact7": "exact7",
    "after7": "source7",
    "defer7": "exact7",
}


def install(label, runner):
    watch(runner, 1000 if STUDY[label] == label else 7)


if __name__ == "__main__":
    main(
        modes={key: MODES[value] for key, value in STUDY.items()},
        tune=install,
        extra_sources=(
            Path(__file__),
            Path(__file__).with_name("rewind.py"),
            Path(__file__).with_name("separate.py"),
        ),
    )
