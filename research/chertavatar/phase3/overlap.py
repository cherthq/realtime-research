"""Re-decode the last few ticks from history as the next block arrives.

Display-only estimates, never part of the diffusion state. The scheduler may
accept these only for contiguous, same-epoch ticks that have not gone out.
The original tail remains available when no successor arrives in time.
"""

# Width, apply raised cosine at the last hidden VAE layer. Feed the same
# trained symmetric output convolution. Never blend generated RGB frames.
OPTIONS = {
    **{f"take{width}": (width, False) for width in (1, 2, 4, 8)},
    **{f"feather{width}": (width, True) for width in (1, 2, 4, 8)},
}
ARMS = ("window", "match", *OPTIONS)
CONDITIONAL = ("window", "match", "late", "ready", "odd", "even")


def combine(prior, now, width):
    """One extra time position provides the left halo of the final filter."""
    import torch

    if (
        width not in (1, 2, 4, 8)
        or now.ndim != 5
        or now.size(2) < width + 17
        or prior.shape != now[:, :, : width + 1].shape
        or prior.dtype != now.dtype
        or not now.is_floating_point()
    ):
        raise ValueError("Incompatible terminal features")
    w = torch.arange(width + 1, dtype=torch.float, device=now.device)
    alpha = (
        (0.5 - 0.5 * torch.cos(torch.pi * w / (width + 1)))
        .to(now.dtype)
        .view(1, 1, -1, 1, 1)
    )
    return torch.lerp(prior, now[:, :, : width + 1], alpha)


def conditional(windows, decoder, generator, dtype, label):
    """Replay both choices. Alternating masks expose interactions between joins."""
    import history
    import torch

    from .boundary import curve, shift
    from .decoder import decode_slice
    from .overlap_gpu import WIDTH, dual

    if label not in CONDITIONAL[2:]:
        raise ValueError("Unknown offer schedule")
    weights = torch.as_tensor(curve(5), dtype=dtype, device=windows[0][0].device).view(
        1, 1, -1, 1, 1
    )
    previous = None
    output = []

    def standard(module, args):
        nonlocal previous
        (x,) = args
        if previous is not None:
            shift(previous[:, :, -1:], x, weights)
        previous = (x[:, :, -WIDTH - 1 :] if start else x[:, :, 16:17]).clone()

    decode = history.worker.decode_video
    with torch.autocast("cuda", dtype=dtype):
        for i, (z, start, end) in enumerate(windows):
            if i and (start, end) == (0, 16):
                block, proposal, previous = dual(
                    decode, z, decoder, generator, previous, weights
                )
                if label == "ready" or label == ("odd" if (i // 2) % 2 else "even"):
                    output[-1][-WIDTH:].copy_(proposal[:WIDTH])
                    block[:6].copy_(proposal[WIDTH:])
            else:
                with decoder.conv_norm_out.register_forward_pre_hook(standard):
                    block = decode_slice(
                        decode, z, decoder, 25 + start, 25 + end, generator=generator
                    )
            output.append(block[:16])
    return torch.cat(output)


def replay(windows, decoder, generator, dtype, label):
    """Oracle ablation. It assumes every *interior* tail can be withheld."""
    import history
    import torch

    from .decoder import decode_slice

    width, blend = OPTIONS[label]
    previous = None
    answer = []

    def join(module, inputs):
        nonlocal previous
        (x,) = inputs
        if start == 16:
            if x.size(2) != 17 or previous is not None:
                raise ValueError("Not the end of an ordinary checkpoint cycle")
            if blend:
                previous = x[:, :, -(width + 1) :].clone()
        elif previous is not None:
            x[:, :, : width + 1].copy_(combine(previous, x, width))
            previous = None

    with (
        torch.autocast("cuda", dtype=dtype),
        decoder.conv_norm_out.register_forward_pre_hook(join),
    ):
        for i, (z, start, end) in enumerate(windows):
            if (i % 2) * 16 != start or end not in (start + 16, 32) or z.size(2) != 8:
                raise ValueError("Expected the recorded two-window schedule")
            left = width if start == 0 and i else 0
            # Keep a complete back half for a same-timeline fallback.
            # Emit its last width ticks from the following render only if
            # that packet has not yet gone out.
            block = decode_slice(
                history.worker.decode_video,
                z,
                decoder,
                25 + start - left,
                25 + end,
                generator=generator,
            )
            if left:
                answer[-1] = answer[-1][:-left]
            answer.append(block[: 16 + left])
    return torch.cat(answer)
