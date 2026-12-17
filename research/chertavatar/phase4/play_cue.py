"""Single-owner test of a frozen regional prompt on real arrival clocks."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
from weakref import ref

from .closing import tail_type

ARMS = {"joint7": "joint", "exit7": "tailRamp", "upper7": "tailRamp"}


class PlaybackCue:
    def __init__(self, device, portrait):
        from phase3.lip_attention import location

        self.gate = tail_type()(device)
        self.gate.applied = Counter()
        self.gate.trace = Counter()
        self.gate.regions = self.gate.materialize(location(portrait))
        self.totals = Counter()

    def install(self, engine):
        if engine.interval_cue is not None:
            raise ValueError("Only one interval gate can own the prompt bank")
        engine.interval_cue = self.gate

    def call(self, arm, method, owner, observed, *args, **kwargs):
        c = self.gate
        if (
            c.treatment is not None
            or c.pending_name is not None
            or c.length is not None
        ):
            raise RuntimeError("Concurrent use or stale release weights")
        c.treatment = ARMS[arm]
        before = c.applied[c.treatment]
        try:
            c.prepare(c.treatment, observed.reshape(23, 1920))
            value = method(owner(), observed, *args, **kwargs)
            if c.length is not None or c.pending_name is not None:
                raise RuntimeError("Expected the same captured prompt bank")
            self.totals[arm, "packets"] += 1
            self.totals[arm, "weight"] += c.applied[c.treatment] - before
            return value
        finally:
            # Aborts must release the pending gate even if selection
            # never ran. A new packet completely rewrites the GPU mask.
            c.treatment = None
            c.pending_name = None
            c.length = None
            c.pending = (0, 0.0)

    def bind(self, create, arm, b, session, look):
        import fixed as f
        import torch

        from .face_color import FaceColor

        bank = create(b, session, look)
        if arm == "upper7":
            base = bank.calibrator
            region = json.loads(
                (f.ROOT.parent / "regions" / "regions.json").read_text()
            )["call07"]["region"]

            def head(initial):
                # Validate the original portrait and hold the existing output
                # transform constant. Only the residual policy is different.
                base(initial)
                return FaceColor(
                    torch.as_tensor(initial[-1:], device=b.device),
                    region,
                    mode="upper3",
                )

            bank.calibrator = head
        build = bank.factory

        def ready(model, step, look):
            if (step, look) != (16, 7):
                raise ValueError("Expected 16+7")
            r = build(model, step, look)
            r.render = partial(self.call, arm, r.render.__func__, ref(r))
            return r

        bank.factory = ready
        return bank


def main():
    import fixed as f
    from research.chertavatar.phase2 import pace

    from phase3 import thermal
    from phase3.cadence import play
    from phase3.graphs import streaming_options
    from phase3.pace import MODES, prepare

    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(p)
    options, argv = p.parse_known_args()
    if options.swap_cues or options.freeze_text or not options.cue_cache:
        p.error("Use the non-swapping frozen prompt bank")
    modes = dict.fromkeys(ARMS, MODES["joint7"])
    engines = []
    context = []

    def setup(b):
        rb = PlaybackCue(b.device, "call07")
        context.append(rb)
        versions = prepare(
            b,
            options=options,
            engines=engines,
            modes=modes,
            extra_sources=Path(__file__).parent.glob("*.py"),
            before_prime=rb.install,
        )
        return {
            k: (policy, partial(rb.bind, create, k))
            for k, (policy, create) in versions.items()
        }

    pace.main(
        extra=modes,
        prepare=setup,
        encoders=dict.fromkeys(modes, partial(play, span=4)),
        argv=argv,
    )
    if engines:
        engine, before = engines[0]
        rb = context[0]
        f.write(
            "counters.json",
            {
                **engine.stats(),
                "thermal_us": thermal.verify(before, thermal.sample()),
                "cues": {
                    k: {field: rb.totals[k, field] for field in ("packets", "weight")}
                    for k in ARMS
                },
            },
        )


if __name__ == "__main__":
    main()
