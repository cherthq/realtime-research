"""Retry at most the low-variance directions of a few unreleased spatial codes.

Only a decoded RGB excursion can request a retry. No detector trained on
latent codes or future frames. The shared preview path retains RNG ownership.
"""

import numpy as np

LOCAL = {"local60": 0.6, "local100": 1.0, "offset100": 1.0}


def bounds(frames):
    if frames.shape != (8, 384, 512, 3) or frames.dtype != np.uint8:
        raise ValueError("Need the opening images")
    y = frames[:, 2::4, 2::4].reshape(-1, 3).astype(np.int16)
    d = np.roll(y, 1, 1) - y
    return np.quantile(np.concatenate([d, -d], axis=1), 0.9995, axis=0)


def outside(frames, limits):
    import torch

    if frames.shape != (16, 384, 512, 3) or frames.dtype != torch.uint8:
        raise ValueError("Only inspect the next 16 frames")
    y = frames[:, 2::4, 2::4].float()
    d = y.roll(1, 3) - y
    abnormal = (torch.cat((d, -d), dim=-1) > limits + 64).any(-1)
    many = abnormal.view(2, 8, 12, 8, 16, 8).sum((3, 5)).amax(1)
    return abnormal, many > 6


class Local:
    def __init__(self, source, frames, name):
        import torch

        x = source.float().reshape(-1, 128)
        if x.shape != (768, 128):
            raise ValueError("Invalid reference")
        self.average = x.mean(0)
        center = x - self.average
        cov = (center.T @ center) / len(x)
        ridge = 0.1 * cov.diagonal().mean()
        if ridge <= 0:
            raise ValueError("Constant reference")
        diag = ridge * torch.eye(128, device=x.device)
        self.suppress = torch.linalg.solve(cov + diag, diag)
        self.gain = LOCAL[name]
        self.displaced = name == "offset100"
        self.bound = torch.as_tensor(
            bounds(frames), device=x.device, dtype=torch.float32
        )

    def detect(self, frames):
        flags, grid = outside(frames, self.bound)
        if not grid.any():
            return None
        return (flags, grid.roll(8, 2) if self.displaced else grid)

    def change(self, source, mask):
        import torch

        if source.shape != (1, 128, 2, 12, 16):
            raise ValueError("Need two editable codes")
        _, grid = mask
        x = source[0].float().permute(1, 2, 3, 0)
        y = x - self.gain * ((x - self.average) @ self.suppress)
        new = torch.where(grid[..., None], y, x).to(source.dtype)
        return new.permute(3, 0, 1, 2).unsqueeze(0)

    def accept(self, first, second, mask, old, new, row):
        import torch
        import torch.nn.functional as F

        flag, grid = mask
        last, _ = outside(second, self.bound)
        counts = flag.sum((1, 2))
        alt = last.sum((1, 2))
        around = F.max_pool2d(grid.float()[None], 3, stride=1, padding=1)[0]
        # Mean absolute change outside a one-cell neighborhood, full RGB.
        d = (first.float() - second.float()).abs().view(2, 8, 12, 32, 16, 32, 3)
        cell = d.mean((1, 3, 5, 6))
        other = cell[around == 0]
        remote = float(other.mean()) if other.numel() else 256.0
        row.update(
            hot=int(counts.sum()),
            remaining=int(alt.sum()),
            outside_mae=remote,
            local=int(grid.sum()),
        )
        return bool(
            row["hot"] > 0
            and row["remaining"] <= 0.8 * row["hot"]
            and remote < 1
            and new[1] <= old[1]
            and new[2] <= old[2]
            and alt.max() <= counts.max()
            and torch.isfinite(cell).all()
        )
