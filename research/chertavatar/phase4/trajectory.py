"""Do changes in the initial phase accumulate when the caller pauses?"""

from . import lineage, repeated, rest

REPEAT = "restseed"
REPEAT_SEED = 3716598
STUDIES = {
    **dict.fromkeys(lineage.JOBS, lineage.METHODS),
    REPEAT: rest.ARMS,
    "quiet10": rest.ARMS,
    "rollgate": repeated.MODES,
    "guardseed": repeated.MODES,
    "transfer10": ("fixed", "coarse", "displaced"),
}


def roster(study):
    from .face_policy import TRIALS

    if study not in STUDIES:
        raise ValueError("Unknown trajectory")
    people, n, seed = TRIALS["fresh"]
    return people, n, REPEAT_SEED if study in (REPEAT, "guardseed") else seed


def axis(b, arms):
    from .phaseangle import Spatial

    z = Spatial().observe(b)
    return {k: None if k == "fixed" else z[k] for k in arms}


def main():
    import argparse
    import random
    import time
    from collections import Counter
    from contextlib import nullcontext
    from functools import partial

    import fixed as f
    import numpy as np
    import torch

    from phase3 import attentive, thermal
    from phase3.appearance import Calibrate
    from phase3.engine import Renderer
    from phase3.graphs import streaming, streaming_options
    from phase3.idle_point import detector
    from phase3.rollout import calibrate_exposure, open_portrait, waveform

    from .face_trial import run_pair
    from .phaseangle import RADIANS, RADIUS, install

    cli = argparse.ArgumentParser()
    streaming_options(cli)
    cli.add_argument("study", choices=STUDIES)
    cli.add_argument("--isolate", action="store_true")
    cli.add_argument("--switches", action="store_true")
    opts = cli.parse_args()
    modes = STUDIES[opts.study]
    react = opts.study in ("quiet10", REPEAT)
    if opts.isolate and not react:
        cli.error("Only use this with the two resting mouth trials")
    cue = opts.study in ("rollgate", "guardseed")
    if opts.switches and not cue:
        cli.error("Need a repeated cue trajectory")
    if (react or cue) and (
        opts.swap_cues or not opts.normalized_text or not opts.cue_cache
    ):
        cli.error("Need three fixed text banks")
    portraits, n, seed = roster(opts.study)
    x = waveform(n)
    draws = Counter()
    shuffle = random.Random(177601)
    f.write(
        "protocol.json",
        {
            **vars(opts),
            "portraits": portraits,
            "blocks": n,
            "seed": seed,
            "pcm": f.hasharr(x),
            "arms": modes,
            **(
                {"change": rest.CHANGE, "level": rest.LEVEL}
                if react
                else {"bands": [[16, 31], [28, 31]]}
                if cue
                else {"radians": RADIANS, "radius": RADIUS}
            ),
            "min_arm_period_ms": 1100,
        },
    )
    b, condition = attentive.prepare() if react else (f.start(), None)
    engine = streaming(opts)
    count = 0
    with (
        torch.inference_mode(),
        f.sampler(b, 2),
        detector(aperture=True) if react else nullcontext() as locate,
        detector(aperture=True, score_only=True)
        if opts.isolate
        else nullcontext() as read_gap,
    ):
        if opts.isolate:
            from .passage import Probe

            probe = Probe(opts.study, read_gap, x)
        for j, who in enumerate(portraits):
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, initial = open_portrait(b, who, seed + j, include_heldout=True)
            np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
            display = calibrate_exposure(who, initial, b.device, joint=True)
            if not j:
                if react:
                    rest.prime(b, engine, condition)
                elif cue:
                    repeated.prime(b, engine)
                else:
                    engine.prime(b, reclaim=True)
                before = thermal.sample()
            f.put(b, h)
            r = Renderer(
                b,
                engine=engine,
                gain=1.0,
                appearance=cal.anchor.hook("balance"),
                exposure=display,
            )
            if react:
                targets, prep = f.timed(rest.Feedback, locate)
            elif cue:
                targets, prep = f.timed(repeated.Repeat, engine, who)
            else:
                targets, prep = f.timed(axis, b, modes)
            parents = dict.fromkeys(modes, r.cursor)

            def execute(i, k, *, reader=r, states=parents, head=display, bank=targets):
                # run_pair invokes the same renderer twice. Install on each
                # invocation to verify one fresh draw per half, including idle.
                original = reader.render

                def guided(*args, **kwargs):
                    with install(bank[k], partial(draws.update, (k,))):
                        return original(*args, **kwargs)

                reader.render = (
                    partial(bank.render, reader, original, k)
                    if react or cue
                    else guided
                )
                try:
                    return run_pair(reader, head, states[k], x, i)
                finally:
                    del reader.render

            check = {}
            for k in modes:
                check[k] = execute(0, k)[1]["sha"]
                time.sleep(0.75)
            f.append(
                "guards.jsonl",
                {
                    "portrait": who,
                    "initial": f.hasharr(initial),
                    "seed": seed + j,
                    "proof": check,
                    "prep": prep,
                },
            )
            if opts.switches:
                from .attribution import walk

                r.restore(parents["fixed"])
                count += walk(b, h, r, opts.study, who, targets, execute, before)
                del r, parents, execute, display, targets
                continue
            if opts.isolate:
                for i in range(n):
                    probe.observe(who, i, r, parents, execute)
                    count += 2
                    if i % 8 == 0:
                        print(who, i, count, f.check_temp(), flush=True)
                        thermal.verify(before, thermal.sample())
                del r, parents, execute, display, targets
                continue
            for i in range(n):
                shared = set()
                for rank, mode in enumerate(shuffle.sample(modes, len(modes))):
                    started = time.monotonic()
                    rgb, row = execute(i, mode)
                    if i == 0 and row["sha"] != check[mode]:
                        raise ValueError("Nonrepeatable first block")
                    if not f.exact(h[4], b.sink):
                        raise ValueError("Changed source identity")
                    # Continue each arm from its own generated history.
                    parents[mode] = r.cursor
                    shared.add(row["noise"])
                    np.save(f.ROOT / f"{who}-{mode}-{i}.npy", rgb, allow_pickle=False)
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": who,
                            "method": mode,
                            "i": i,
                            "rank": rank,
                            "silence": n // 3 <= i < n // 2,
                            **row,
                        },
                    )
                    count += 1
                    time.sleep(max(0, 1.10 - (time.monotonic() - started)))
                if len(shared) != 1:
                    raise ValueError("Different random stream")
                if i % 8 == 0:
                    print(who, i, count, f.check_temp(), flush=True)
                    thermal.verify(before, thermal.sample())
            if react or cue:
                targets.record(who, n)
            del r, parents, execute, display, targets
    if not (react or cue) and dict(draws) != dict.fromkeys(
        modes, len(portraits) * (n + 1) * 2
    ):
        raise ValueError("Missing fresh draw")
    f.write(
        "complete.json",
        {
            "n": count,
            "draws": dict(draws),
            "thermal_us": thermal.verify(before, thermal.sample()),
            "graphs": engine.stats(),
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
