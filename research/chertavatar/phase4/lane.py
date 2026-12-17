"""Hold the back half of a committed speech picture packet until its own deadline."""

from pathlib import Path

from phase3.deadline import configure
from phase3.pace import MODES, main

from .separate import Release, score_wire


def install(label, runner):
    configure(label, runner)
    runner.worker.score_wire = score_wire
    if label in ("chunks7", "split7"):
        runner.split_video = Release()


if __name__ == "__main__":
    main(
        modes={
            "carry7": MODES["carry7"],
            "chunks7": MODES["carry7"],
            "stitch7": MODES["stitch7"],
            "split7": MODES["stitch7"],
        },
        tune=install,
        extra_sources=(Path(__file__), Path(__file__).with_name("separate.py")),
    )
