"""One-off calibration on four quiet, generated histories and four held-out checks.

This tests the decoder as an instrument for identifying a color subspace.
It does not show that the denoiser will respect that subspace.
"""

import time

import fixed as f
import history
import numpy as np
import torch
from torch.nn import functional as F

from . import color_axis as axis
from . import thermal
from .rollout import open_portrait


def maps(decode, z):
    # Retain only a single 3-vector for each perturbation.
    tilt = []
    basis = torch.eye(axis.CHANNELS, device=z.device, dtype=z.dtype)
    for c in range(axis.CHANNELS):
        step = basis[c].reshape(1, -1, 1, 1, 1) * axis.EPS
        times = []
        for change in (step, -step):
            image = decode(z + change)
            times.append(image.float().mean((0, 1, 2)))
        tilt.append((times[0] - times[1]) / (2 * axis.EPS))
        if c % 8 == 7:
            torch.cuda.synchronize()
            time.sleep(0.28)
    return torch.stack(tilt).cpu().numpy()


def measure(base, test, target):
    residual = (test.float() - base.float()).permute(0, 3, 1, 2)
    actual = F.avg_pool2d(residual, 32).mean(0, keepdim=True)
    strength = target.square().mean().sqrt()
    scale = (target * actual).sum() / target.square().sum()
    spill = (actual - target).abs()
    change = residual.diff(dim=0).abs().mean()
    grain = (residual[..., 1:] - residual[..., :-1]).abs().mean()
    luma = actual.new_tensor(axis.LUMA).view(1, 3, 1, 1)
    return {
        "gain": float(scale),
        "target_rms": float(strength),
        "error": float(spill.square().mean().sqrt() / strength),
        "miss95": float(torch.quantile(spill.flatten(), 0.95)),
        "exposure": float(((actual - target) * luma).sum(1).abs().mean()),
        "motion": float(change),
        "detail": float(grain),
    }


@torch.inference_mode()
def main():
    b = f.start()
    model = b.modules.video_decoder
    if model.causal or model.timestep_conditioning:
        raise ValueError("Calibrate only the pinned decoder")
    rng = torch.Generator(device=b.device).manual_seed(axis.SEED)

    def decode(z):
        axis.ensure(z)
        rng.manual_seed(axis.SEED)
        with torch.autocast("cuda", dtype=b.dtype):
            (x,) = history.worker.decode_video(z, model, generator=rng)
        if x.shape != (25, 384, 512, 3) or x.dtype != torch.uint8:
            raise ValueError("Different decoder scale")
        return x

    f.write(
        "protocol.json",
        {
            "source": axis.SOURCE,
            "hold": axis.HOLD,
            "seed": axis.SEED,
            "step": axis.EPS,
            "ridge": axis.RIDGE,
            "weights": f.RELEASE,
            "sampler": f.ADAPTER,
        },
    )
    measurements = []
    before = thermal.sample()
    with f.sampler(b, 2):
        for i, person in enumerate(axis.SOURCE):
            h, _ = open_portrait(b, person, axis.SEED + i)
            z = h[5][0]
            response, ms = f.timed(maps, decode, z)
            measurements.append(response)
            f.append(
                "sources.jsonl",
                {
                    "key": person,
                    "ms": ms,
                    "norm": float(np.linalg.norm(response)),
                    "sha": f.hasharr(response),
                },
            )
            print(person, ms, f.check_temp(), flush=True)
            thermal.verify(before, thermal.sample())
            time.sleep(1.2)
        w, sv = axis.inverse(measurements)
        np.save(f.ROOT / "basis.npy", w, allow_pickle=False)
        out = torch.as_tensor(w, device=b.device)
        n = 0
        for i, person in enumerate(axis.HOLD):
            h, _ = open_portrait(b, person, axis.SEED + i + len(axis.SOURCE))
            z = h[5][0]
            original = f.hasharr(z)
            start = decode(z)
            again = decode(axis.mix(z, axis.target("blue", b.device) * 0, out))
            if not torch.equal(start, again):
                raise ValueError("No-op injection changed playback")
            for name in ("luma", "green", "blue", "side", "split"):
                for sign in (1, -1):
                    target = axis.target(name, b.device) * sign
                    changed = axis.mix(z, target, out)
                    result = decode(changed)
                    metrics = measure(start, result, target)
                    f.append(
                        "probes.jsonl",
                        {
                            "key": person,
                            "method": name,
                            "polarity": sign,
                            "amplitude": float(
                                (changed.float() - z.float()).square().mean().sqrt()
                            ),
                            **metrics,
                        },
                    )
                    n += 1
            if original != f.hasharr(z):
                raise ValueError("Reference was modified")
            print(person, n, f.check_temp(), flush=True)
            time.sleep(0.6)
    f.write(
        "complete.json",
        {
            "sources": len(measurements),
            "rows": n,
            "signature": f.hasharr(w),
            "dimensions": list(w.shape),
            "spectrum": sv.tolist(),
            "release": False,
            "thermal_us": thermal.verify(before, thermal.sample()),
        },
    )


if __name__ == "__main__":
    main()
