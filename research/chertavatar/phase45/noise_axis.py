"""Disjoint perturbations of a 4×192×128 native noise window."""

import numpy as np

from .photometry import directions

CELLS = ("dc", "dc3", "dcprev", "ac3", "lum3", "lumRest", "rgb3", "rgbRest", "turn3")


def basis(means):
    return {
        key: directions(means, single, rotate)
        for key, single, rotate in [
            ("lum", True, False),
            ("rgb", False, False),
            ("turn", True, True),
        ]
    }


def transfer(src, alt, cell, axes):
    if cell not in CELLS or src.shape != alt.shape or tuple(src.shape) != (4, 192, 128):
        raise ValueError("Wrong intervention")
    out = src.float().clone()
    change = alt.float() - out
    mean = change.mean(1, keepdim=True)
    if cell == "dc":
        out += mean
    elif cell == "dcprev":
        out[:3] += mean[:3]
    else:
        value = mean[3]
        if cell == "ac3":
            value = change[3] - value
        elif cell != "dc3":
            D, P = axes[cell.removesuffix("Rest").removesuffix("3")]
            reduced = (value @ P) @ D
            value = value - reduced if cell.endswith("Rest") else reduced
        out[3] += value
    return out.to(src.dtype)


def scan(root, records, axes, dtype, device, *, states=None):
    """Diagnostic only. Do not use observed density or darkness as a signal."""
    import torch
    from .boundary import load

    if len(records) != 1407 or dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Need the complete study")
    if states is not None and (
        states.dtype != torch.uint8
        or states.device.type != "cpu"
        or states.ndim != 2
        or len(states) != len(records)
    ):
        raise ValueError("Malformed pre-block RNG")
    g = torch.Generator(device=device)
    outputs = []
    first = np.median([v["light"] for v in records[:25]])
    for i, info in enumerate(records):
        rng = load(root, i, info)["rng"] if states is None else states[i]
        g.set_state(rng)
        q = torch.randn(1, 2304, 128, generator=g, device=device, dtype=dtype)
        x = q[0, -768:].float().reshape(4, 192, 128).mean(1) * np.sqrt(192)
        fields = [x.norm(dim=-1)]
        for name in ("lum", "turn"):
            u = axes[name][0][0]
            fields.append(x @ (u / u.norm()))
        D, P = axes["rgb"]
        fields.append(((x @ P) @ D).norm(dim=-1))
        measures = torch.stack(fields, 1).cpu().numpy()
        light = np.asarray(info["light"]).reshape(4, 8)
        for j, (total, level, shift, rgb) in enumerate(measures):
            ticks = light[j]
            outputs.append(
                dict(
                    block=i,
                    code=j,
                    total=float(total),
                    level=float(level),
                    rotated=float(shift),
                    tint=float(rgb),
                    ratio=float(ticks.mean() / first),
                    dark=int((ticks < 0.5 * first).sum()),
                )
            )
    return outputs
