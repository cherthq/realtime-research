"""Compare joint, split and weakly reference-anchored generation."""

import json
import os
import time
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import fixed as f
import history
import numpy as np
import realtime.gpu.avatarforever as worker
import torch
import torch.nn.functional as F
from fixed import FS
from inputs import ASSETS


@contextmanager
def history_pull():
    # At restart only: pull the low spatial frequencies of recent conditioning
    # 6% toward the first chunk. No changes to the decoder input/output or saved sink.
    old = worker.apply_video_channel_condition_to_state
    count = []

    def anchored(*args, **kw):
        state = kw["video_state"]
        z = state.latent
        assert z.shape[1] == 2304

        def mean(a):
            return (
                a.float().reshape(1, 4, 12, 16, -1)[:, 1:].mean(1).permute(0, 3, 1, 2)
            )

        diff = mean(z[:, :768]) - mean(z[:, 768:1536])
        delta = 0.06 * F.avg_pool2d(
            diff, 3, stride=1, padding=1, count_include_pad=False
        )
        delta = delta.permute(0, 2, 3, 1).reshape(1, 192, -1).repeat(1, 4, 1)
        for a in (
            [state.latent]
            if state.latent.data_ptr() == state.clean_latent.data_ptr()
            else [state.latent, state.clean_latent]
        ):
            a[:, 768:1536].copy_((a[:, 768:1536].float() + delta).to(a.dtype))
        count.append(1)
        return old(*args, **kw)

    with patch.object(worker, "apply_video_channel_condition_to_state", anchored):
        yield
    assert len(count) == 2


@torch.inference_mode()
def main():
    n = int(os.environ["CHERT_BLOCKS"])
    arm = os.environ["CHERT_JOB"]
    steps = 4 if arm == "four" else 2
    raw = np.fromfile(ASSETS / "drift.pcm", dtype="<i2", count=160 * FS)
    assert len(raw) == 160 * FS
    x = np.pad(np.tile(raw, 96), (0, 7 * FS))
    x[200 * 32 * FS : 250 * 32 * FS] = 0
    if arm == "anchor":
        prior = f.ROOT.parent / "mixed"
        assert (
            f.hasharr(x) == json.loads((prior / "protocol.json").read_text())["audio"]
        )
        profiles = list(
            map(json.loads, (prior / "chunks.jsonl").read_text().splitlines())
        )
        rng = list(
            map(
                json.loads,
                (f.ROOT.parent / "two/chunks.jsonl").read_text().splitlines(),
            )
        )
        assert len(profiles) == len(rng) == n
    f.write(
        "protocol.json",
        {
            "n": n,
            "seed": 170910,
            "who": "call07",
            "audio": f.hasharr(x),
            "silence": [256, 320],
            "arm": arm,
            "steps": steps,
        },
    )
    b = f.start()
    with f.sampler(b, steps):
        f.fresh(b, "call07", 170910)
        sink = f.clonepair(b.sink)
        for i in range(n):
            if i % 20 == 0:
                print(i, f.check_temp())
            t = i * 32
            full = f.feed(x[t * FS : (t + 39) * FS], t, 32)
            state = f.hasharr(b.generator.get_state())
            torch.cuda.synchronize()
            start = time.monotonic()
            if arm in ("mixed", "anchor") and i % 5 == 3 and not 200 <= i < 250:
                profile = b.listening.preview(
                    f.feed(x[t * FS : (t + 23) * FS], t, 16)
                ).profile
                with history_pull() if arm == "anchor" else nullcontext():
                    y = history.render(b, f.take(b), x, t, profile)
            else:
                profile = b.listening.preview(full).profile
                y = f.gen(b, full).frames
            torch.cuda.synchronize()
            ms = round((time.monotonic() - start) * 1000, 2)
            assert b.position == (89 + t + 32) * FS and all(
                torch.isfinite(v).all() for v in b.previous
            )
            assert f.exact(sink, b.sink)
            samples = y[::4].copy()
            if arm == "anchor":
                assert state == rng[i]["rng"] and profile == profiles[i]["profile"]
                if i < 3:
                    assert np.array_equal(samples, np.load(prior / f"b{i}.npy"))
            np.save(f.ROOT / f"b{i}", samples)
            f.append(
                "chunks.jsonl",
                {"i": i, "t": t, "ms": ms, "profile": profile, "rng": state},
            )
    f.write("complete.json", {"chunks": n, "seconds": n * 32 / 25, "release": False})


if __name__ == "__main__":
    main()
