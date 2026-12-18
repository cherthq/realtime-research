"""Low-frequency spatial intervention gated by the original exposure score."""

import numpy as np

from .exposure import Guard, compute, scale


def basis():
    def axis(n):
        # Rank three orthonormal DCT-II matrix with spatial samples along rows.
        x = np.arange(n, dtype=float)[:, None] + 0.5
        col = np.cos(x * (np.pi / n) * np.arange(3, dtype=float))
        return col / np.linalg.norm(col, axis=0)

    grid = np.kron(axis(12), axis(16))[:, 1:]
    if grid.shape != (192, 8) or not np.allclose(
        grid.T @ grid, np.eye(8), atol=1.0e-10
    ):
        raise ValueError("Unexpected cosine grid")
    return grid


def spatial_term(x, target, matrix, radius, weights, moved):
    import torch

    if x.ndim != 3 or x.shape[1:] != (192, 128) or target.shape != (1, 192, 128):
        raise ValueError("Unexpected video layout")
    z = target - x.float()
    # Elementwise operations fix the reduction precision independently of TF32.
    coefficients = (z.unsqueeze(-1) * matrix[None, :, None, :]).sum(1)
    smooth = (coefficients.unsqueeze(1) * matrix[None, :, None, :]).sum(3)
    gain = (0.06 * radius / scale(smooth)).clamp_max(0.30)
    limited = smooth * gain * weights.reshape(-1, 1, 1)
    if moved:
        limited = torch.roll(
            limited.reshape(-1, 12, 16, 128), shifts=(6, 8), dims=(1, 2)
        ).reshape_as(x)
    return limited


class Layout(Guard):
    def __init__(self, anchor, mode):
        import torch

        if mode not in ("layout", "offset"):
            raise ValueError("Invalid treatment")
        super().__init__(anchor, "weak")
        self.moved = mode == "offset"
        self.target = anchor.float().mean(0, keepdim=True)
        self.matrix = torch.as_tensor(
            basis(), dtype=torch.float32, device=anchor.device
        )

    def __call__(self, step, part, x):
        if step < self.policy.step:
            return None
        weak, distance, weight = compute(x, self.previous, self.source, self.policy)
        self.values.append((distance, weight))
        term = spatial_term(
            x, self.target, self.matrix, self.source[1], weight, self.moved
        )
        return (weak.float() + term).to(weak.dtype)
