"""One 10-minute, paced, two-step render with matched picture controls.

Render a single trajectory. Capture the view immediately before applying
the optional picture correction, on device. This keeps pose, seed, latent
history and the audio cue identical. Include the clone in measured time.
Local encode and decode measure headroom, not arrival on a device.
"""

import argparse
import time

import av
import fixed as f
import numpy as np
import torch
from inputs import ASSETS, cases

from . import cadence, program, thermal
from .appearance import Calibrate
from .engine import Renderer
from .graphs import streaming, streaming_options
from .rollout import calibrate_exposure, open_portrait, packet


class Both:
    def __init__(self, correction):
        self.correction = correction
        self.prior = None

    def __call__(self, frames):
        if self.prior is not None or len(frames) not in (16, 32):
            raise RuntimeError("Expect exactly one committed packet")
        self.prior = frames[:16].clone()
        return self.correction(frames)

    def collect(self):
        value, self.prior = self.prior, None
        if value is None:
            raise RuntimeError("Missing matched control")
        return value.cpu().numpy()


def audio():
    ids = list(dict.fromkeys(r["source"] for r in cases()))
    waves = [
        np.fromfile(ASSETS / "continuous" / k / "recorded.pcm", dtype="<i2")
        for k in ids
    ]
    return program.schedule(waves)


def prepare(r, x, display):
    proof = []
    for t in range(0, 64, 16):
        y, _ = packet(r, x, t, "cue")
        if display is not None:
            y = display.collect()
        proof.append(f.hasharr(y))
    return proof + [f.hasharr(r.cursor.state[5][0]), f.hasharr(r.cursor.state[2])]


def observe(codec, bitstream):
    """The packet carries one length for each coded tick, with no B-frames."""
    cursor = 0
    count = 0
    while cursor < len(bitstream):
        size = int.from_bytes(bitstream[cursor : cursor + 4], "big")
        cursor += 4
        if not 0 < size <= len(bitstream) - cursor:
            raise ValueError("Truncated H.264")
        (frame,) = codec.decode(av.Packet(bitstream[cursor : cursor + size]))
        if (frame.width, frame.height) != (512, 384):
            raise ValueError("Changed presentation size")
        count += 1
        cursor += size
    if count != 16:
        raise ValueError("Dropped picture in decoder")


def record(who, i, views, costs, b, silent):
    for arm in program.ARMS:
        rgb = np.concatenate(views[arm])
        if rgb.shape != (32, 384, 512, 3) or rgb.dtype != np.uint8:
            raise ValueError("Incomplete interval")
        samples = rgb[::4].copy()
        np.save(f.ROOT / f"{who}-{arm}-{i}.npy", samples, allow_pickle=False)
        f.append(
            "blocks.jsonl",
            {
                "portrait": who,
                "method": arm,
                "i": i,
                "sha": f.hasharr(samples),
                "full_sha": f.save(rgb) if program.collect(i) else None,
                "front": costs[0],
                "back": costs[1],
                "noise": f.hasharr(b.generator.get_state()),
                "latent": f.hasharr(b.previous[0]),
                "silence": silent,
            },
        )


def drive(r, display, x, who, initial):
    """Absolute deadlines. A late render cannot shift the rest of the schedule."""
    state = None
    decoder = av.CodecContext.create("h264", "r")
    decoder.thread_count = 1
    start = time.perf_counter()
    for i in range(program.BLOCKS):
        views = {name: [] for name in program.ARMS}
        costs = []
        for part in (0, 16):
            t = i * 32 + part
            due = start + t / 25
            time.sleep(max(0.0, due - time.perf_counter()))
            late = 1000 * (time.perf_counter() - due)
            rgb, ms = packet(r, x, t, "cue")
            costs.append(ms)
            encoded = time.perf_counter()
            data, state = cadence.packet(rgb, t, state, span=program.SPAN)
            sent = time.perf_counter()
            observe(decoder, data)
            ready = time.perf_counter()
            if r.cursor.position != (f.START + t + 16) * f.FS:
                raise ValueError("Audio or video skipped")
            prior = display.collect()
            views["balance"].append(prior)
            views["joint"].append(rgb)
            f.append(
                "clock.jsonl",
                {
                    "tick": t,
                    "ms": ms,
                    "start": late,
                    "send": 1000 * (sent - due),
                    "ready": 1000 * (ready - due),
                    "encode": 1000 * (sent - encoded),
                    "decode": 1000 * (ready - sent),
                    "bytes": len(data),
                    "profile": r.active_profile,
                    "visible": int(program.keep(t).sum()),
                    "changed": int(np.any(rgb != prior, axis=(1, 2, 3)).sum()),
                    "allocated": torch.cuda.memory_allocated(),
                    "free_group": state is None,
                },
            )
        if not f.exact(initial[4], r.b.sink):
            raise ValueError("Sink changed")
        silent = not x[i * 32 * f.FS : ((i + 1) * 32 + 7) * f.FS].any()
        record(who, i, views, costs, r.b, silent)
        if i % 32 == 0:
            print(who, i, f.check_temp(), flush=True)
    if decoder.decode(None):
        raise ValueError("Decoder accumulated unplayed frames")
    return time.perf_counter() - start


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    p.add_argument("--portrait", choices=["call02", "call07"], required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    if (f.WIDTH, f.HEIGHT, f.START, f.FS) != (
        512,
        384,
        89,
        program.FS,
    ) or not a.cue_cache:
        p.error("Use the 512 research stream with dynamic cues")
    who = a.portrait
    x, plan = audio()
    f.write(
        "protocol.json",
        dict(
            vars(a),
            portraits=[who],
            arms=program.ARMS,
            blocks=program.BLOCKS,
            pcm=program.signature(x),
            plan=plan,
            excerpts=program.CLIPS,
            pauses=program.PAUSES,
            av=av.__version__,
        ),
    )
    x.tofile(f.ROOT / "recorded.pcm")
    b = f.start()
    graphs = streaming(a)
    with f.sampler(b, 2):
        calibration = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(
            calibration.observe
        ):
            h, initial = open_portrait(b, who, a.seed)
        np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
        view = Both(calibrate_exposure(who, initial, b.device, joint=True))
        _, prime_ms = f.timed(graphs.prime, b)

        def build(engine, exposure):
            f.put(b, h)
            return Renderer(
                b,
                engine=engine,
                gain=1.0,
                appearance=calibration.anchor.hook("balance"),
                exposure=exposure,
            )

        reference = prepare(build(None, None), x, None)
        actual = prepare(build(graphs, view), x, view)
        if reference != actual:
            raise ValueError("Startup control changed in optimized graph")
        f.append(
            "guards.jsonl",
            {"portrait": who, "initial": f.hasharr(initial), "proof": reference},
        )
        renderer = build(graphs, view)
        time.sleep(2)
        before = thermal.sample()
        torch.cuda.reset_peak_memory_stats()
        elapsed = drive(renderer, view, x, who, h)
        change = thermal.verify(before, thermal.sample())
    f.write(
        "complete.json",
        {
            "n": program.BLOCKS * len(program.ARMS),
            "prime_ms": prime_ms,
            "elapsed": elapsed,
            "thermal_us": change,
            "peak": torch.cuda.max_memory_allocated(),
            "release": False,
            **graphs.stats(),
        },
    )


if __name__ == "__main__":
    main()
