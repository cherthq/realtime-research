"""Use the verified decoder layout, readback and lazy copies on one worker.

Restrict this to a primed research engine and strictly serialized sessions.
Switching modes between calls is for paired replay. A call may never inherit
a previous session's held state, and an obsolete bank cannot use the GPU.
"""

from functools import partial

LABELS = ("joint7", "lean7")


class Bound:
    def __init__(self, owner, serial, bank):
        self.owner = owner
        self.serial = serial
        self.bank = bank
        self.session = bank.session

    def render(self, audio, request):
        if self.owner.serial != self.serial or request.session is not self.session:
            raise ValueError("Stale renderer session")
        return self.bank.render(audio, request)


class Pipeline:
    """Build once. Call bind on the worker that owns the original session bank."""

    def __init__(self, engine, decoder, width):
        from . import border, deferred, download

        if width != 512 or engine.pixels is None or engine.eager:
            raise ValueError("Require accelerated 512 research renderer")
        self.engine = engine
        self.plain = engine.pixels
        self.packed = border.Borders(decoder, border.launch(), channel=True)
        self.reader = download.Readback(width, locked=True, partial=False)
        self.original = engine.workspace
        self.workspace = deferred.install(engine)
        self.serial = 0
        self.records = []
        self.mode = None
        self.closed = False

    def finish(self):
        if not self.reader.free:
            raise RuntimeError("Cannot reuse a borrowed staging area")
        self.workspace.clear()
        if self.mode is not None:
            self.records.append(
                {
                    "mode": self.mode,
                    "bytes": self.reader.transferred,
                    **self.workspace.counts,
                }
            )
        self.mode = None
        self.serial += 1
        self.reader.transferred = 0
        for k in self.workspace.counts:
            self.workspace.counts[k] = 0

    def bind(self, create, label, b, session, look):
        if self.closed or label not in LABELS or look != 7:
            raise ValueError("Unqualified renderer or window")
        self.finish()
        candidate = label == LABELS[1]
        self.mode = label
        self.workspace.enabled = candidate
        self.engine.pixels = self.packed if candidate else self.plain
        bank = create(b, session, look)
        build = bank.factory

        def configured(*args):
            renderer = build(*args)
            if renderer.engine is not self.engine:
                raise RuntimeError("Wrong renderer engine")
            if candidate:
                renderer.readback = self.reader
            return renderer

        bank.factory = configured
        return Bound(self, self.serial, bank)

    def close(self):
        if not self.closed:
            self.finish()
            self.original.hits += self.workspace.hits
            self.original.restores += self.workspace.restores
            self.engine.workspace = self.original
            self.engine.pixels = self.plain
            self.closed = True


def main():
    import argparse
    from pathlib import Path

    import fixed as f
    from research.chertavatar.phase2 import pace

    from phase3 import thermal
    from phase3.cadence import play
    from phase3.graphs import streaming_options
    from phase3.pace import MODES, prepare

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(parser)
    parser.add_argument("--dissect", action="store_true")
    options, argv = parser.parse_known_args()
    modes = dict.fromkeys(LABELS, MODES["joint7"])
    engines = []
    pipeline = None

    def setup(b):
        nonlocal pipeline
        variants = prepare(
            b,
            options=options,
            engines=engines,
            modes=modes,
            extra_sources=Path(__file__).parent.glob("*.py"),
        )
        engine, _ = engines[0]
        pipeline = Pipeline(engine, b.modules.video_decoder, f.WIDTH)
        return {
            name: (policy, partial(pipeline.bind, create, name))
            for name, (policy, create) in variants.items()
        }

    tune = None
    if options.dissect:
        from .coded_test import watch

        tune = watch
    try:
        pace.main(
            tune=tune,
            extra=modes,
            encoders=dict.fromkeys(modes, partial(play, span=4)),
            prepare=setup,
            argv=argv,
        )
    finally:
        if pipeline is not None:
            pipeline.close()
    if pipeline is not None:
        engine, before = engines[0]
        f.write(
            "counters.json",
            {
                **engine.stats(),
                "thermal_us": thermal.verify(before, thermal.sample()),
                "work": pipeline.records,
                "packed": pipeline.packed.summary(),
                "staging_bytes": pipeline.reader.resident,
            },
        )


if __name__ == "__main__":
    main()
