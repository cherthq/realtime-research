"""Mix the generated opening into recent exterior tokens on fresh projections."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import torch


def condition(video, exterior):
    """Operate on a temporary transformer input. Never write to a checkpoint."""
    latent = video.latent
    n = exterior.numel()
    if exterior.ndim != 1 or exterior.dtype != torch.bool or not n:
        raise ValueError("Expected a flat boolean exterior mask")
    if latent.ndim != 3 or latent.shape[0] != 1 or not latent.is_floating_point():
        raise ValueError("Expected a single packed video")
    span = 4 * n
    rows = latent.shape[1]
    if rows not in (span, 2 * span, 3 * span) or video.ar_current_slice != slice(
        rows - span, rows
    ):
        raise ValueError("Expected four temporal planes per block and current last")
    # The first two blocks do not yet have two distinct histories. Both the
    # next solver step and the second half of a checkpoint reuse cached K/V.
    if rows < 3 * span or video.ar_feature_cache.populated:
        return video

    opening, recent, current = latent.chunk(3, dim=1)
    # Plane zero is a single reference frame. Average only the three generated
    # eight-frame intervals, separately for each tile and feature channel.
    target = opening.reshape(4, n, -1)[1:].float().mean(dim=0)
    history = recent.reshape(4, n, -1).float()
    mixed = torch.lerp(history, target, 0.5 * exterior[:, None].float())
    return replace(
        video,
        latent=torch.cat(
            (opening, mixed.to(latent.dtype).reshape_as(recent), current), dim=1
        ),
    )


@contextmanager
def opening_mix(backend, protected):
    """Scope the intervention to one offline session on a dedicated renderer."""
    keep = torch.as_tensor(protected)
    if (
        keep.dtype != torch.bool
        or keep.ndim != 2
        or keep.shape != backend.reference.shape[-2:]
        or not keep.any()
        or keep.all()
    ):
        raise ValueError(
            "Need a portrait mask matching the latent grid with subject and background"
        )
    exterior = (~keep).flatten().to(backend.device)
    transformer = backend.modules.transformer
    original = transformer.forward

    def forward(video, audio, perturbations=None):
        return original(condition(video, exterior), audio, perturbations)

    with patch.object(transformer, "forward", forward):
        yield
