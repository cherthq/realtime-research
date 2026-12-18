"""Clamp a committed prefix between Euler updates in a single block."""

from contextlib import contextmanager
from unittest.mock import patch

POLICIES = ("trace", "terminal", "straight")
ARMS = ("plain", "renew", *POLICIES)
WIDTH = 384


def active(name):
    if name not in POLICIES:
        raise ValueError("Unknown trajectory constraint")
    return (2,) if name == "terminal" else (0, 1, 2)


def blend(noisy, visible, sigma):
    return (sigma.float() * noisy.float() + (1 - sigma.float()) * visible.float()).to(
        noisy.dtype
    )


def prefix(tokens):
    if (
        tokens.ndim != 3
        or tokens.shape[0] != 1
        or tokens.shape[1] < 2 * WIDTH
        or tokens.shape[1] % 192
        or tokens.shape[2] < 128
    ):
        raise ValueError("Unsupported video window")
    return tokens[:, -2 * WIDTH : -WIDTH, :128]


class Path:
    """Ephemeral storage never crosses a completed block or a new call."""

    def __init__(self, name):
        self.name = name
        self.steps = active(name)
        self.start = None
        self.delta = {}
        self.sent = {}
        self.seen = {}

    def use(self, side, step, latent, after, sigmas, visible):
        if step not in range(4) or side not in (0, 1):
            raise ValueError("Unexpected solver step")
        if not side:
            if step == 0:
                self.start = prefix(latent).clone()
            if step in self.steps:
                self.delta[step] = prefix(after).clone()
            return after
        if step == 0 or step - 1 in self.steps:
            self.seen[step] = prefix(latent).clone()
        if step not in self.steps:
            return after
        if self.name == "straight":
            target = blend(self.start, visible, sigmas[step + 1])
        else:
            target = self.delta[step]
        if target.shape != prefix(after).shape:
            raise ValueError("Cannot broadcast prefix")
        revised = after.clone()
        prefix(revised).copy_(target)
        self.sent[step + 1] = target
        return revised

    @contextmanager
    def sampling(self, side, checkpoint):
        from realtime.gpu import avatarforever as worker

        visible = None
        if side:
            if checkpoint.latents[0].shape != (1, 128, 2, 12, 16):
                raise ValueError("Unexpected visible prefix")
            visible = (
                checkpoint.latents[0].permute(0, 2, 3, 4, 1).reshape(1, WIDTH, 128)
            )
        original = worker.EulerDiffusionStep.step
        index = 0

        def advance(stepper, latent, prediction, sigmas, step):
            nonlocal index
            if step != index or sigmas.numel() != 5:
                raise ValueError("Need the original four evaluations")
            index += 1
            after = original(stepper, latent, prediction, sigmas, step)
            return self.use(side, step, latent, after, sigmas, visible)

        with patch.object(worker.EulerDiffusionStep, "step", advance):
            yield
        if index != 4:
            raise ValueError("Incomplete episode")

    def proof(self):
        import torch

        expected = {0: self.start, **self.sent}
        if (
            set(self.delta) != set(self.steps)
            or set(self.sent) != {i + 1 for i in self.steps}
            or set(self.seen) != set(expected)
            or not all(torch.equal(v, self.seen[k]) for k, v in expected.items())
        ):
            raise ValueError("A committed code missed its next solver input")
        return sorted(self.sent)
