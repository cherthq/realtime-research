"""Reproduce a long quiet-period failure before changing any conditioning."""

import argparse
import json
import random
import time
from contextlib import nullcontext
from dataclasses import replace

import fixed as f
import numpy as np
import torch

from . import attentive, thermal, values
from .appearance import Calibrate
from .engine import Renderer
from .graphs import add_options, configured
from .idle_match import Listener
from .idle_point import detector
from .interval_cues import RegionCue
from .lip_attention import LipAudio, location
from .quiet_history import MIX, READOUTS, REGISTERED, QuietHistory
from .quiet_view import VIEWS, QuietView
from .regions import PAUSE, Anchor
from .rollout import open_portrait, packet, waveform

START = 76
END = 124
ARMS = ("balance", *MIX, *values.AREAS)


def display_trial(renderer, pcm, history, locate):
    """A single decoder pass, committing the observed statistics on success."""
    original = renderer.appearance
    saved = renderer.cursor
    change = []

    def view(layer, inputs, x):
        x = original(layer, inputs, x)
        state, y, active = history.advance(
            x, not np.any(pcm[: 16 * f.FS]), not np.any(pcm)
        )
        change.append((state, active))
        return y

    try:
        renderer.appearance = view
        frames = renderer.render(pcm, 2, None)
        ((state, active),) = change
        if isinstance(state, Listener):
            state = state.commit(frames[-1], locate)
        return state, frames, active
    except BaseException:
        renderer.restore(saved)
        raise
    finally:
        renderer.appearance = original


def trial(renderer, x, t, history, sink, arm, locate, regions=PAUSE):
    pcm = x[t * f.FS : (t + 23) * f.FS].copy()

    def step():
        if arm in READOUTS:
            return display_trial(renderer, pcm, history, locate)
        focus = arm in regions
        if focus:
            past, anchor = history
        else:
            past = history
        updated, branch, cue, changed = past.advance(
            pcm.reshape(23, f.FS),
            renderer.cursor,
            sink,
            arm,
            values.AREAS.keys() | attentive.VISUAL | set(regions),
        )
        before = renderer.cursor
        if focus:
            layer = renderer.engine.interval_cue
            layer.arm(arm if changed else None, anchor.bank)
            changed = changed and anchor.bank is not None
            cue = "quiet"
        renderer.engine.quiet_variant = cue
        try:
            renderer.restore(branch)
            frames = renderer.render(pcm, 2, None)
            # Sink substitution is confined to a block. All public
            # endpoints retain the true reference for future decisions.
            if not len(renderer.cursor.pcm):
                end = renderer.cursor
                renderer.cursor = replace(
                    end, state=(*end.state[:4], sink, *end.state[5:])
                )
            if focus:
                anchor = anchor.after(
                    past.consecutive,
                    updated.consecutive,
                    frames,
                    locate,
                    layer.materialize,
                )
                updated = (updated, anchor)
            return updated, frames, changed
        except BaseException:
            renderer.restore(before)
            raise
        finally:
            renderer.engine.quiet_variant = "quiet"

    result, ms = f.timed(step)
    return (*result, ms)


def original(folder):
    src = f.ROOT.parent / folder
    done = json.loads((src / "complete.json").read_text())
    spec = json.loads((src / "protocol.json").read_text())
    if (
        done["n"] != 720
        or spec["blocks"] != 240
        or done["thermal_us"] != {"HW": 0, "SW": 0}
    ):
        raise ValueError("Need the complete five-minute control")
    rows = [json.loads(v) for v in (src / "blocks.jsonl").read_text().splitlines()]
    ref = {r["i"]: r for r in rows if r["method"] == "balance"}
    if len(ref) != 240:
        raise ValueError("Missing controls")
    return spec, ref


def verify(b, ref, i, pixels):
    if (
        ref[i]["sha"] != f.hasharr(pixels)
        or ref[i]["noise"] != f.hasharr(b.generator.get_state())
        or ref[i]["latent"] != f.hasharr(b.previous[0])
    ):
        raise ValueError(f"Failed to reproduce the original block at {i}")


@torch.inference_mode()
def main(*, feedback=None, feedback_arms=()):
    regions = feedback_arms[1:] if feedback else PAUSE
    p = argparse.ArgumentParser()
    p.add_argument("--from-run", choices=["marathon", "longface"], required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=(*ARMS, *READOUTS, *sorted(attentive.VISUAL), *regions),
        default=ARMS,
    )
    p.add_argument("--rest-ms", type=int, default=1250)
    add_options(p)
    args = p.parse_args()
    if (
        not args.cue_cache
        or args.swap_cues
        or not 1000 <= args.rest_ms <= 2000
        or args.arms[0] != "balance"
        or len(set(args.arms)) != len(args.arms)
        or len(args.arms) < 2
    ):
        p.error("Need the previous settings, a control and distinct conditions")
    spec, ref = original(args.from_run)
    (person,) = spec["portraits"]
    x = waveform(240)
    if f.hasharr(x) != spec["pcm"]:
        raise ValueError("Source changed")
    f.write(
        "protocol.json",
        {
            **vars(args),
            "blocks": END - START,
            "start": START,
            "portraits": [person],
            "seed": spec["seed"],
            "pcm": spec["pcm"],
        },
    )
    regional = bool(set(regions) & set(args.arms))
    steer = regional or bool(attentive.VISUAL & set(args.arms))
    bands = (
        attentive.STAGES
        if args.arms == ["balance", *attentive.STAGES]
        else attentive.BANDS
    )
    if regional:
        bands = {"attendMiddle": attentive.BANDS["attendMiddle"]}
    wanted = ["balance", *bands, *PAUSE] if regional else ["balance", *bands]
    if feedback:
        wanted = list(feedback_arms)
    if (steer or feedback) and (not args.normalized_text or args.arms != wanted):
        p.error(
            "Use all visual cue controls, the baseline and normalized text together"
        )
    b, alternate = attentive.prepare() if steer else (f.start(), None)
    engine = configured(args)
    count = 0
    if regional:
        LipAudio(b).check_layout(b)
        engine.interval_cue = RegionCue(b.device, long_pause=True)
    probe = (
        detector(aperture=bool(feedback))
        if regional or set(REGISTERED).intersection(args.arms)
        else nullcontext()
    )
    with f.sampler(b, 2), probe as locate:
        cal = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(cal.observe):
            h, initial = open_portrait(b, person, spec["seed"])
        engine.prime(b)
        if steer:
            proof, cost = f.timed(attentive.stage, b, engine, alternate, bands)
            if regional:
                layer = engine.interval_cue
                layer.bind(engine.slots)
                proof["graph_bytes"] = sum(
                    x.numel() * x.element_size() for x in layer.held.values()
                )
            f.write("listening.json", dict(proof, ms=cost))
        if any(k in values.AREAS for k in args.arms):
            f.write("edits.json", values.build(engine.slots))
        before = thermal.sample()
        np.save(f.ROOT / (person + ".npy"), initial, allow_pickle=False)
        f.append("guards.jsonl", {"portrait": person, "initial": f.hasharr(initial)})

        def branch():
            return Renderer(
                b, engine=engine, gain=1.0, appearance=cal.anchor.hook("balance")
            )

        f.put(b, h)
        renderer = branch()
        # Generate the common history only once. Render the first control
        # arm with exactly the same state as its siblings at each split.
        for i in range(START):
            tick = time.monotonic()
            a, _ = packet(renderer, x, 32 * i, "cue")
            z, _ = packet(renderer, x, 32 * i + 16, "cue")
            verify(b, ref, i, np.concatenate((a[::4], z[::4])))
            if i % 16 == 0:
                print("prefix", i, f.check_temp(), flush=True)
            time.sleep(max(0, 1.28 - (time.monotonic() - tick)))
        start = f.take(b)
        if renderer.cursor.position != start[0]:
            raise ValueError("Unaligned branch")
        children = {}
        for name in args.arms:
            f.put(b, start)
            child = branch()
            child.cursor = replace(
                child.cursor, decoder_context=renderer.cursor.decoder_context.clone()
            )
            if name in REGISTERED:
                history = Listener(name)
            elif name in regions:
                history = (QuietHistory(), feedback(name) if feedback else Anchor())
            elif name in VIEWS:
                history = QuietView(location(person), name)
            else:
                history = QuietHistory()
            children[name] = child, history
        order = list(args.arms)
        prng = random.Random(190417)
        for i in range(START, END):
            time.sleep(args.rest_ms / 1000)
            if i % 4 == 0:
                print("paired", i, f.check_temp(), flush=True)
                thermal.verify(before, thermal.sample())
            prng.shuffle(order)
            for name in order:
                r, state = children[name]
                state, a, active1, front = trial(
                    r, x, i * 32, state, start[4], name, locate, regions
                )
                state, z, active2, back = trial(
                    r, x, i * 32 + 16, state, start[4], name, locate, regions
                )
                children[name] = r, state
                sampled = np.concatenate((a[::4], z[::4]))
                if name in READOUTS:
                    if f.hasharr(b.previous[0]) != ref[i]["latent"]:
                        raise ValueError(
                            "Display-only arm contaminated the model latent"
                        )
                    if not (active1 or active2):
                        verify(b, ref, i, sampled)
                if name == "balance" or i < 83:
                    verify(b, ref, i, sampled)
                if (
                    r.cursor.position != (f.START + 32 * (i + 1)) * f.FS
                    or not f.exact(start[4], r.cursor.state[4])
                    or f.hasharr(b.generator.get_state()) != ref[i]["noise"]
                ):
                    raise ValueError("Unexpected sink, timeline or generator")
                np.save(
                    f.ROOT / f"{person}-{name}-{i - START}.npy",
                    sampled,
                    allow_pickle=False,
                )
                f.append(
                    "blocks.jsonl",
                    {
                        "portrait": person,
                        "method": name,
                        "i": i - START,
                        "sha": f.hasharr(sampled),
                        "front": front,
                        "back": back,
                        "active": active1 or active2,
                        "noise": ref[i]["noise"],
                        "latent": f.hasharr(b.previous[0]),
                        "silence": ref[i]["silence"],
                    },
                )
                count += 1
            for name in set(args.arms).intersection(READOUTS):
                if not torch.equal(
                    children[name][0].cursor.decoder_context,
                    children["balance"][0].cursor.decoder_context,
                ):
                    raise ValueError(
                        "Display-only arm changed the next decoder context"
                    )
        f.write(
            "complete.json",
            {
                "n": count,
                "prefix": START,
                "checked": END,
                "thermal_us": thermal.verify(before, thermal.sample()),
                **engine.stats(),
            },
        )


if __name__ == "__main__":
    main()
