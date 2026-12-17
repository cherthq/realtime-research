"""Paired frozen-checkpoint tests using the replay's standard RGB and motion scorers."""

import argparse
import random
import time
from contextlib import nullcontext
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import shifted

from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.bench import backend, capture
from phase3.engine import VIDEO_TOKENS, Renderer
from phase3.graphs import streaming, streaming_options
from phase3.rollout import calibrate_exposure, open_portrait

from . import response
from .protect import Protected
from .reuse import Recorder
from .temperature import METHODS, Thermostat


class MeasuredTemperature:
    methods = METHODS

    def __init__(self):
        self.sweep = Thermostat()

    def observe(self, b):
        r = Renderer(b)
        r.engine.enhance = self.sweep.read
        r.render(np.zeros(f.FS * 23, np.int16), 2, "speaking")
        return self.sweep.finish()

    def load(self, data, who):
        self.data = data
        self.sweep.stage(data, "joint", self.b.device)
        return {"entropy": data.tolist()}

    def prime(self, b, args):
        self.engine = streaming(args)
        with self.sweep.install(self.engine):
            self.engine.prime(b)

    def stage(self, arm):
        self.sweep.stage(self.data, arm, self.b.device)
        return self.engine


class Precision:
    """Prime three graphs sharing the same frozen model and quantized weights."""

    from .studies import ARMS

    methods = ARMS["precision"]
    plan = None

    def observe(self, b):
        from .precision import Blocks
        from .studies import FOCUS_LAYERS

        first = self.plan is None
        if first:
            self.plan = Blocks(b.modules.transformer.velocity_model, FOCUS_LAYERS)
        return first

    def load(self, first, who):
        return {
            "built": first,
            "layers": list(self.plan.plans),
            "bytes": self.plan.bytes,
        }

    def install(self, model, method):
        return self.plan.install(model, method)

    def prime(self, b, args):
        self.graphs = {}
        for method in self.methods:
            engine = streaming(args)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if method == "joint":
                engine.prime(b, reclaim=True)
            else:
                with self.install(b.modules.transformer.velocity_model, method):
                    engine.prime(b, reclaim=True, text_owner=self.graphs["joint"])
            self.graphs[method] = engine
            print(
                "primed",
                method,
                torch.cuda.memory_allocated(),
                torch.cuda.memory_reserved(),
                flush=True,
            )
        self.engine = self.graphs["joint"]

    def stage(self, arm):
        return self.graphs[arm]


class Mixed(Precision):
    """An equal-cost reversed ranking controls for using fewer FP8 blocks."""

    from .studies import ARMS

    methods = ARMS["mixed"]

    def __init__(self):
        from .sensitivity_design import selection

        self.layers = selection(f.ROOT.parent)

    def install(self, model, method):
        return self.plan.install(model, "fast", selected=self.layers[method])

    def load(self, first, who):
        return {**super().load(first, who), "selection": self.layers}


class ThinReference:
    def __init__(self, count):
        items = response.read(f.ROOT.parent)
        adopted = response.select(
            [x for x in items if x["key"] in response.DESIGN], count=count
        )
        self.methods = ("joint", ("fixed", "one", "two")[count])
        self.reuse = Protected(adopted, count)

    def observe(self, b):
        tap = Recorder(VIDEO_TOKENS)
        with tap.collect(b.modules.transformer.velocity_model):
            Renderer(b).render(np.zeros(f.FS * 23, np.int16), 2, "speaking")
        return {
            k: v[0].clone() for k, v in tap.read().items() if k in self.reuse.selected
        }

    def load(self, data, who):
        self.reuse.stage(data, who)
        return {"eligible": self.reuse.selected, "bytes": self.reuse.bytes}

    def prime(self, b, args):
        self.control = streaming(args)
        self.control.prime(b, reclaim=True)
        self.engine = streaming(args)
        with self.reuse.install(b.modules.transformer.velocity_model):
            self.engine.prime(b, reclaim=True, text_owner=self.control)

    def stage(self, arm):
        return self.engine if arm != "joint" else self.control


def run(b, args, experiment):
    draws = 0
    rng = random.Random(args.seed)
    custom = getattr(experiment, "design", None)
    design = cases() if custom is None else custom(cases())
    experiment.b = b
    renderer = getattr(experiment, "renderer", "joint")
    natural = getattr(experiment, "natural", False)
    direct = renderer == "adaptive"

    def runner_for(b, arm, anchor, heads):
        if direct:
            return None
        r = backend(b, renderer, experiment.stage(arm), anchor, heads)
        if hasattr(experiment, "configure_anchored"):
            experiment.configure_anchored(r, arm, anchor)
        elif hasattr(experiment, "configure"):
            experiment.configure(r, arm)
        return r

    paired = getattr(experiment, "paired", None)
    # Cache immutable portraits, never an activation from the scored waveform.
    cache = {}
    for shift in args.shifts:
        for i in args.cases:
            d = shifted(design[i], shift)
            d["seed"] += args.seed_offset
            b.seed = d["seed"]
            if i not in cache:
                if custom is not None:
                    # A transfer panel can contain many more portraits than
                    # the small grid. The active case alone needs a snapshot.
                    cache.clear()
                anchor = Calibrate()
                with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                    anchor.observe
                ):
                    if renderer == "joint" or direct:
                        h, ref = open_portrait(
                            b, d["who"], d["seed"], include_heldout=custom is not None
                        )
                    else:
                        h = f.fresh(b, d["who"], d["seed"])
                heads = {}
                if renderer == "joint":
                    heads["joint"] = calibrate_exposure(
                        d["who"], ref, b.device, tracked=False, joint=True
                    )
                if (renderer == "joint" or direct) and hasattr(experiment, "calibrate"):
                    experiment.calibrate(b, d, ref)
                data, ms = f.timed(experiment.observe, b)
                cache[i] = (h, b.reference, anchor.anchor, heads, data, ms)
            h, b.reference, anchor, heads, data, ms = cache[i]
            f.put(b, h)
            record, install = f.timed(experiment.load, data, d["key"])
            if shift == args.shifts[0]:
                f.append(
                    "observations.jsonl",
                    {"key": d["key"], "ms": ms, "stage": install, **record},
                )
            if not draws:
                if not direct:
                    _, prep = f.timed(experiment.prime, b, args)
                    f.write("prime.json", {"ms": prep})
                for arm in experiment.methods:
                    f.put(b, h)
                    runner = runner_for(b, arm, anchor, heads)
                    capture(b, d, runner, arm, 1, True, natural_cues=natural)
                before = thermal.sample()
            end = (
                224
                if shift == 0 and not d["warnings"]
                else ((d["offset"] + d["restart"] + 26) // 32 + 1) * 32
            )
            order = list(experiment.methods)
            rng.shuffle(order)
            for arm in order:
                branch = (
                    paired(b, d, arm, h, anchor) if paired else nullcontext((h, anchor))
                )
                with branch as (entry, initial):
                    time.sleep(args.rest_ms / 1000)
                    f.put(b, entry)
                    runner = runner_for(b, arm, initial, heads)
                    times = capture(
                        b,
                        d,
                        runner,
                        arm,
                        end // 32,
                        period_ms=args.period_ms,
                        natural_cues=natural,
                    )
                draws += 1
                if draws % 8 == 0:
                    thermal.verify(before, thermal.sample())
                print(
                    draws,
                    d["key"],
                    shift,
                    arm,
                    round(sum(times) * 32 / end),
                    f.check_temp(),
                    flush=True,
                )
    f.write(
        "complete.json",
        {
            "clips": draws,
            "memory": {
                "allocated": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
            },
            "thermal_us": thermal.verify(before, thermal.sample()),
            "release": False,
            "graphs": {} if direct else experiment.engine.stats(),
            "interventions": experiment.verify()
            if hasattr(experiment, "verify")
            else {},
            "variants": {
                k: v.stats() for k, v in getattr(experiment, "graphs", {}).items()
            },
        },
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    p.add_argument(
        "family",
        choices=[
            "phaseangle",
            "exclude",
            "energy",
            "fixed",
            "one",
            "two",
            "precision",
            "mixed",
            "completepcm",
            "short",
            "regional",
            "offsets",
        ],
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=20191)
    p.add_argument("--seed-offset", type=int, default=30001)
    p.add_argument("--rest-ms", type=int, default=500)
    p.add_argument("--period-ms", type=int, default=1280)
    args = p.parse_args()
    if not args.freeze_text or args.cue_cache or (f.WIDTH, f.HEIGHT) != (512, 384):
        p.error("Use the 512 fixed speaking condition")
    args.cases = list(range(1 if args.smoke else 8))
    args.shifts = [0] if args.smoke else [0, 8, 16, 24]
    if args.family == "regional":
        from .regional_clock import RegionalClock

        exp = RegionalClock()
    elif args.family == "offsets":
        from .context_map import OffsetGrid

        exp = OffsetGrid()
    elif args.family == "completepcm":
        from .continuation import Completion

        exp = Completion()
    elif args.family == "short":
        from .context_map import ShortContext

        exp = ShortContext()
    elif args.family == "precision":
        exp = Precision()
    elif args.family == "mixed":
        exp = Mixed()
    elif args.family == "exclude":
        from .phaseangle import ProtectedPhase

        exp = ProtectedPhase()
    elif args.family == "phaseangle":
        from .phaseangle import Spatial

        exp = Spatial()
    elif args.family == "energy":
        exp = MeasuredTemperature()
    else:
        exp = ThinReference(("fixed", "one", "two").index(args.family))
    execute(args, exp)


def execute(args, exp):
    files = (
        Path(__file__).parent,
        Path(__file__).parent.parent / "phase3",
        Path(__file__).parent.parent / "phase2",
    )
    f.write(
        "protocol.json",
        {
            **vars(args),
            "methods": exp.methods,
            "width": f.WIDTH,
            "height": f.HEIGHT,
            "sources": {
                x.relative_to(files[0].parent).as_posix(): digest(x)
                for folder in files
                for x in folder.iterdir()
                if x.suffix in (".cu", ".py")
            },
        },
    )
    b = f.start()
    sampler = getattr(exp, "sampler", None)
    with (
        sampler(b, args) if sampler else f.sampler(b, getattr(args, "native_steps", 2))
    ):
        run(b, args, exp)


if __name__ == "__main__":
    main()
