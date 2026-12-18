"""A matched rank-one perturbation at sampling time, with no extra RNG draw."""

from contextlib import contextmanager
from unittest.mock import patch

INTERVENTIONS = {
    "center50": (False, 0.5),
    "center100": (False, 1.0),
    "stripe50": (True, 0.5),
    "stripe100": (True, 1.0),
}


def remove(active, name):
    """Batched per code. No averaging across time, history or channels."""
    import torch

    if active.shape != (4, 192, 128) or not active.is_floating_point():
        raise ValueError("Requires four new 512 by 384 video codes")
    high, fraction = INTERVENTIONS[name]
    source = active.float()
    if high:
        pattern = (1 - 2 * (torch.arange(192, device=active.device) % 2)).view(1, -1, 1)
        part = (source * pattern).mean(1, keepdim=True) * pattern
    else:
        part = source.mean(1, keepdim=True)
    score = part.square().mean((1, 2)).sqrt()
    return (source - fraction * part).to(active.dtype), score


class Start:
    """One incoming block. A split execution replays the same random draw."""

    def __init__(self, name):
        self.name = name
        self.reset(None)

    def reset(self, _):
        self.scores = []
        self.saved = None

    @contextmanager
    def during(self, split):
        import history

        original = history.worker.noise_video_state

        def sample(*args, **kwargs):
            state, helpers = original(*args, **kwargs)
            z = state.latent
            if (
                tuple(z.shape) != (1, 2304, 128)
                or kwargs["conditionings"]
                or kwargs.get("initial_latent") is not None
                or kwargs.get("noise_scale", 1.0) != 1.0
            ):
                raise ValueError("Unexpected noise layout")
            active = z[:, -768:].reshape(4, 192, 128)
            if (
                active.data_ptr() != z[:, -768:].data_ptr()
                or not active.is_contiguous()
            ):
                raise ValueError("Missing writable spatial view")
            if self.saved is None:
                self.saved = active.clone()
            elif not self.saved.equal(active):
                raise AssertionError("The two halves used different random inputs")
            out, score = remove(active, self.name)
            active.copy_(out)
            self.scores.append(score)
            return state, helpers

        with patch.object(history.worker, "noise_video_state", sample):
            yield
        if len(self.scores) != (2 if split else 1):
            raise RuntimeError("Unexpected number of fresh video draws")

    def info(self):
        if not self.scores:
            raise RuntimeError("No noise observed")
        return {
            "actions": 4,
            "strength": 4.0 * INTERVENTIONS[self.name][1],
            "score": float(self.scores[0].max()),
        }
