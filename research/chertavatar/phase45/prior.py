"""Test an ephemeral prior for 16 undisclosed acoustic codes. No PCM changes."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np

from .sequence import FS
from .revision import pair as replay

ARMS = {"plain": 0.0, "near": 0.5, "fullmean": 1.0, "earlier": 0.5, "away": -0.5}


def voiced(prefix):
    if prefix.dtype != np.int16 or prefix.shape != (23 * FS,):
        raise ValueError("Expected 16 + 7 real ticks only")
    return bool(
        np.mean(prefix[-2 * FS :].astype(np.float64) ** 2) >= (32768 / 100) ** 2
    )


def forecast(x, arm):
    import torch

    if arm not in ARMS or x.ndim != 3 or x.shape[:2] != (1, 32):
        raise ValueError("Unexpected provisional window")
    if arm == "plain":
        return x
    weight = torch.exp2(-torch.arange(16, device=x.device, dtype=torch.float32) / 8)
    summary = x[:, :8] if arm == "earlier" else x[:, 8:16]
    current = x[:, 16:].float()
    target = summary.float().mean(dim=1, keepdim=True)
    out = x.clone()
    out[:, 16:] = torch.lerp(current, target, (ARMS[arm] * weight)[None, :, None])
    return out


class Pending:
    """Keep the speculative tensor local to the solver. Never edit the caller's input."""

    def __init__(self, prefix, arm):
        self.live = voiced(prefix)
        self.arm = arm
        self.events = []

    def wrap(self, create):
        def factory(*args, **kwargs):
            solve = create(*args, **kwargs)

            def run(video, sound, sigmas, step, **extra):
                side, predicted_step = divmod(len(self.events), 4)
                if side > 1 or predicted_step != step:
                    raise ValueError("Unexpected acoustic forward order")
                self.events.append((side, step))
                if not side:
                    loc = extra["audio_current_slice"]
                    if not step:
                        self.raw = sound.latent[:, loc].clone()
                        self.target = forecast(
                            self.raw, self.arm if self.live else "plain"
                        )
                    if self.live and self.arm != "plain":
                        z = sound.latent.clone()
                        z[:, loc] = self.target
                        sound = replace(sound, latent=z, clean_latent=z)
                return solve(video, sound, sigmas, step, **extra)

            return run

        return factory


def pair(r, start, x, i, arm):
    import fixed as f
    import torch
    from realtime.gpu import avatarforever as worker

    if arm not in ARMS:
        raise ValueError("Unknown prior")
    first = 32 * i * FS
    trial = Pending(x[first : first + 23 * FS], arm)
    with patch.object(
        worker, "simple_denoising_func", trial.wrap(worker.simple_denoising_func)
    ):
        rgb, front, back, log = replay(r, start, x, i, "plain")
    if len(trial.events) != 8:
        raise ValueError("Missed solver hook")
    actual = r.b.pipeline.pipeline_components.audio_patchifier.patchify(
        r.cursor.state[5][1]
    )
    if actual.shape != trial.raw.shape or not torch.equal(
        actual[:, :16], trial.raw[:, :16]
    ):
        raise ValueError("Changed the committed audio prefix")

    def error(z):
        return (z[:, 16:].float() - actual[:, 16:].float()).square().mean().item()

    log[0].update(active=trial.live)
    log[1].update(
        original=error(trial.raw), proposed=error(trial.target), audio=f.hasharr(actual)
    )
    return rgb, front, back, log
