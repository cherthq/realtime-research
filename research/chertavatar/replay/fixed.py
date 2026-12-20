"""Fixed research workload. Use the public renderer with a per-session seed."""

import contextlib
import copy
import hashlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from adapters import STUDENT_SIGMAS, TEACHER_SIGMAS, SamplerAdapter
from inputs import ASSETS, ROOT
from inputs import digest as sha
from ltx_core.model.transformer import model as upstream
from realtime.contracts import FRAME_SAMPLES, HEIGHT, WIDTH, AudioChunk
from realtime.gpu.avatarforever import AvatarForeverBackend
from realtime.streaming import LOOKAHEAD_SAMPLES, chunk_frames

REPO = Path(__file__).resolve().parents[3]
AP = ASSETS / "sampler.pt"
WEIGHTS = ASSETS / "checkpoints/AvatarForever/avatarforever-ltx-2.3-22b.safetensors"
FS = FRAME_SAMPLES
START = 89


class SeededRenderer(AvatarForeverBackend):
    seed = 0

    def reset(self):
        super().reset()
        self.generator.manual_seed(self.seed)

    def info(self):
        return {**super().info(), "seed": self.seed}


RELEASE = "08dea67ed3d35a75da49b056ce2ca59a0e9ce538b429143fb9022c9bd5c3b145"
ADAPTER = "0cf4a8b1b142350b18d0fe8b604fbca06982614ce7fc6ba9edd2a51d4000110f"

CANCEL = threading.Event()
assert FS == 1920 and LOOKAHEAD_SAMPLES == 13440


def hasharr(t):
    if torch.is_tensor(t):
        t = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(t.tobytes()).hexdigest()


def write(f, d):
    p = ROOT / f
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(d, indent=1, allow_nan=False))
    tmp.replace(p)


def append(f, d):
    with (ROOT / f).open("a") as h:
        print(json.dumps(d, allow_nan=False), file=h, flush=True)


def portrait(name):
    assert name in {"call02", "call07"}
    return REPO / "realtime/demo-avatars" / (name + ".png")


def start(name="call07", *, teacher_only=False):
    """The public four-step study can run without the private two-step adapter."""
    t = time.perf_counter()
    worker = Path(inspect.getfile(AvatarForeverBackend))
    check_adapter = not teacher_only and os.environ["CHERT_JOB"] not in (
        "four",
        "pilot",
        "parts",
    )
    if check_adapter:
        assert sha(AP) == ADAPTER

    assert sha(WEIGHTS) == RELEASE
    assert (
        sha(inspect.getfile(upstream))
        == "d2becb1289925703a9f0bcab7c6291097e21ac83adf1e1da070a77525d49f26f"
    )
    print("hashed", time.perf_counter() - t, flush=True)
    t2 = time.perf_counter()
    b = SeededRenderer(
        ASSETS / "checkpoints",
        portrait(name),
        compile_blocks=False,
        cache_prompt=False,
        listening_profile="onset_boost",
    )
    b.four_step_only = teacher_only
    write(
        "conditions.json",
        {
            "base_sha": RELEASE,
            "adapter_sha": ADAPTER if check_adapter else None,
            "worker_sha": sha(worker),
            "info": b.info(),
            "upstream_module_sha": sha(inspect.getfile(upstream)),
            "run": os.environ["CHERT_JOB"],
            "portrait_sha": {key: sha(portrait(key)) for key in ("call02", "call07")},
            "hardware_load_seconds": time.perf_counter() - t2,
            "run_source": {f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
            "python": sys.version,
            "offline": True,
            "release": False,
        },
    )
    print(
        "ready",
        b.info()["gpu"],
        time.perf_counter() - t2,
        len(b.modules.transformer.velocity_model.transformer_blocks),
        flush=True,
    )
    return b


@contextlib.contextmanager
def sampler(b, steps):
    if steps == 2 and getattr(b, "four_step_only", False):
        raise ValueError("This study only permits the original four-step sampler")
    assert steps in (2, 4)
    b.sigmas = torch.tensor(
        STUDENT_SIGMAS if steps == 2 else TEACHER_SIGMAS,
        device=b.device,
        dtype=torch.float32,
    )
    bank = None
    if steps == 2:
        m = b.modules.transformer.velocity_model
        bank = SamplerAdapter.restore(AP, m, RELEASE)
        bank.eval()
        bank.attach(m)
    try:
        b._warm_history_shapes()
        b.reset()
        yield
    finally:
        if bank:
            bank.detach()
        b.sigmas = torch.tensor(TEACHER_SIGMAS, device=b.device, dtype=torch.float32)
        b.reset()


def session(b, name, seed):
    b.seed = seed

    b.open_session(portrait(name))
    return {"portrait": name, "portrait_sha256": sha(portrait(name)), "seed": seed}


def clonepair(x):
    return tuple(v.clone() for v in x) if x else None


def take(b):
    # Only these fields survive a generate() call. All caches are constructed per block.
    return (
        b.position,
        b.chunk_index,
        b.generator.get_state().clone(),
        b.audio_left.copy(),
        clonepair(b.sink),
        clonepair(b.previous),
        copy.deepcopy(b.listening.current),
    )


def put(b, h):
    b.position, b.chunk_index = h[:2]
    b.generator.set_state(h[2])
    b.audio_left = h[3].copy()
    b.sink, b.previous = clonepair(h[4]), clonepair(h[5])
    b.listening.current = copy.deepcopy(h[6])


def audio(b, pcm, epoch=1):
    s = b.position
    n = FRAME_SAMPLES * chunk_frames(s)
    assert len(pcm) >= s + n + LOOKAHEAD_SAMPLES
    return AudioChunk(
        "offline", epoch, s, pcm[s : s + n], n, pcm[s + n : s + n + LOOKAHEAD_SAMPLES]
    )


def gen(b, a):
    out = b.generate(a, CANCEL)
    assert out.frames.dtype == np.uint8 and out.frames.shape == (
        a.valid_samples // FRAME_SAMPLES,
        HEIGHT,
        WIDTH,
        3,
    )
    assert torch.isfinite(b.previous[0]).all() and torch.isfinite(b.previous[1]).all()
    return out


def exact(x, y):
    return all(torch.equal(a, b) for a, b in zip(x, y))


def fresh(b, name, seed):
    session(b, name, seed)
    zero = np.zeros((START + 7) * FS, "<i2")
    for _ in range(3):
        gen(b, audio(b, zero))
    assert b.position == FS * START and not np.any(b.audio_left)
    return take(b)


def feed(observed, at, stride):
    total = np.zeros(39 * FS, dtype=np.int16)
    assert len(observed) <= len(total) and len(observed) >= (stride + 7) * FS
    total[: len(observed)] = observed
    return AudioChunk(
        "causal", 2, (START + at) * FS, total[: 32 * FS], stride * FS, total[32 * FS :]
    )


def save(img):
    d = hasharr(img)
    f = ROOT / (d + ".npy")
    if not f.exists():
        np.save(f, img, allow_pickle=False)
    return d


def timed(fn, *args):
    torch.cuda.synchronize()
    st = time.perf_counter()
    x = fn(*args)
    torch.cuda.synchronize()
    return x, round(1000 * (time.perf_counter() - st), 3)


def check_temp():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=temperature.gpu,clocks_event_reasons.sw_thermal_slowdown,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=12,
    ).strip()
    assert int(out.split(",")[0]) < 86 and ", active," not in out.lower(), out
    return out
