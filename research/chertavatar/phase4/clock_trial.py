"""Matched playback with a complete response packet at an idle interior."""

import argparse
from functools import partial
from pathlib import Path

import fixed as f
from research.chertavatar.phase2 import pace
from video_codec import encode, encode_live

from phase3 import thermal
from phase3.cadence import packet
from phase3.graphs import streaming_options
from phase3.pace import MODES, prepare

from .onset import install
from .rebase import HALF
from .rebase_state import Remember

LABEL = "shiftD"
RESERVE = "reserveD"


def group(frames, tick, previous):
    # A short idle-only packet is one independent keyframe group. Never
    # continue an encoder based on pictures removed from the send queue.
    if len(frames) == HALF:
        return encode(frames, True), None
    return packet(frames, tick, previous, span=4)


def play(item, previous, h264, mode, *, sequence=group):
    if len(item.batch.frames) == HALF and item.speech_samples:
        raise ValueError("A speaking packet must stay intact")
    return encode_live(item, previous, h264, mode, sequence=sequence)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(parser)
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--reserve", action="store_true")
    options, argv = parser.parse_known_args()
    if options.reserve and not options.carry:
        parser.error("The reserve test compares both idle policies with group carry")
    modes = dict.fromkeys(("joint7", LABEL), MODES["joint7"])
    if options.reserve:
        modes[RESERVE] = MODES["joint7"]
    engines = []

    def setup(b):
        v = prepare(
            b,
            options=options,
            engines=engines,
            modes=modes,
            extra_sources=Path(__file__).parent.glob("*.py"),
        )
        for label in tuple(modes)[1:]:
            policy, create = v[label]
            v[label] = policy, partial(Remember, create)
        return v

    encoders = dict.fromkeys(modes, play)
    if options.carry:
        from . import continuity

        for label in tuple(modes)[1:]:
            encoders[label] = partial(play, sequence=continuity.packet)

    def configure(label, runner):
        if label == RESERVE:
            runner.prepare_idle = True
        policy = install(LABEL if label == RESERVE else label, runner)
        if options.carry:
            from .codec_fork import watch

            watch(runner.worker, group, label != "joint7", recovery=options.reserve)
        return policy

    pace.main(
        extra=modes,
        tune=configure,
        encoders=encoders,
        prepare=setup,
        argv=argv,
    )
    if engines:
        engine, before = engines[0]
        f.write(
            "counters.json",
            {**engine.stats(), "thermal_us": thermal.verify(before, thermal.sample())},
        )


if __name__ == "__main__":
    main()
