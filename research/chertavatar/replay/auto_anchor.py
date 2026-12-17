"""Closed-loop history centering against a silent warm-up, never against future frames."""

import torch.nn.functional as F

SCALES = {
    "global": (12, 16),
    "tile": (4, 4),
    "token": (1, 1),
    "outer": (1, 1),
    "soft": (1, 1),
    "still": (1, 1),
}


def center(current, reference, mask, scale, gain=0.125):
    # A constant in time preserves inter-cell differences before the BF16 cast.
    assert current.shape == reference.shape == (1, 128, 4, 12, 16)
    assert mask.shape == (1, 1, 1, 12, 16)
    h, w = SCALES[scale]
    move = F.avg_pool3d(reference.float() - current.float(), (4, h, w))
    if scale == "tile":
        move = F.interpolate(
            move.squeeze(2), size=(12, 16), mode="bilinear", align_corners=False
        ).unsqueeze(2)
    if scale in ("outer", "soft", "still"):
        # Dilate the protected region around the static reference lips. More
        # protection above than below them to cover eyes and forehead.
        pad = F.pad(mask.squeeze(2), (3, 3, 2, 5))
        mask = F.max_pool2d(pad, (8, 7), stride=1).unsqueeze(2)
        if scale == "soft":
            gain *= 0.5
        if scale == "still":
            # Reduce correction in areas with appreciable within-block motion.
            v = current.float()
            energy = (v[:, :, 1:] - v[:, :, :-1]).square().mean((1, 2), keepdim=True)
            gain = gain / (1 + energy / 0.04)
    # Never substitute static reference texture into the decoder.
    correction = (1 - mask) * move.clamp(-0.25, 0.25) * gain
    return (current.float() + correction).to(current.dtype)
