"""Issue only the spatiotemporal support of frames that can be published."""

from contextlib import ExitStack

from .support import support


def operations(decoder):
    """Fail closed on temporal normalization, random noise or a different VAE."""

    def conv(m):
        if (m.time_kernel_size, m.conv.stride[0], m.conv.dilation[0]) != (3, 1, 1):
            raise ValueError("Unexpected temporal kernel")

    def pixel(norm):
        if type(norm).__name__ != "PixelNorm":
            raise ValueError("Normalization couples discarded frames")

    if decoder.causal or decoder.timestep_conditioning:
        raise ValueError("Need the pinned symmetric, deterministic LTX decoder")
    pixel(decoder.conv_norm_out)
    conv(decoder.conv_in)
    yield decoder.conv_in, (1, 1)
    for stage in decoder.up_blocks:
        if type(stage).__name__ == "DepthToSpaceUpsample":
            conv(stage.conv)
            yield stage, (1, stage.stride[0])
        elif type(stage).__name__ == "UNetMidBlock3D":
            for block in stage.res_blocks:
                pixel(block.norm1)
                pixel(block.norm2)
                if block.inject_noise or block.timestep_conditioning or block.dropout.p:
                    raise ValueError("Unsliceable residual block")
                conv(block.conv1)
                conv(block.conv2)
                yield block, (2, 1)
        else:
            raise ValueError("Unknown temporal upsampling stage")
    conv(decoder.conv_out)
    yield decoder.conv_out, (1, 1)


def cut(crop):
    def trim(module, args, out):
        if out.shape[2] != crop.after:
            raise ValueError("Unexpected temporal support")
        return out[:, :, crop.keep]

    return trim


def decode_slice(decode, latent, decoder, lo, hi, *, generator, narrow=False):
    """Retain full early context and trim only after its last consumer."""
    modules, layout = zip(*operations(decoder), strict=True)
    used, crops = support(latent.shape[2], layout, lo, hi)
    with ExitStack() as cleanup:
        for module, crop in zip(modules, crops, strict=True):
            if crop.keep != slice(0, crop.after):
                if narrow:
                    from . import halo

                    if halo.narrow(cleanup, module, crop):
                        continue
                cleanup.callback(module.register_forward_hook(cut(crop)).remove)
        [frames] = list(decode(latent[:, :, used], decoder, generator=generator))
    if len(frames) != hi - lo:
        raise ValueError("Decoder crop missed a requested tick")
    return frames


def decode_window(decode, z, start, end, decoder, *, generator, narrow=False):
    if z.shape[2] != 8 or not (
        (start, end) in {(0, 16), (16, 32), (0, 32)}
        or start in (0, 8, 16, 24)
        and end == start + 8
    ):
        raise ValueError("Unexpected steady-state window")
    frames = decode_slice(
        decode, z, decoder, 25 + start, 25 + end, generator=generator, narrow=narrow
    )
    # The stock backend expects a native 32-slot output. The cursor returns
    # only [start:end]. Unused slots are never published or used as history.
    if len(frames) == 32:
        yield frames
    else:
        slots = frames.new_zeros((32, *frames.shape[1:]))
        slots[start:end].copy_(frames)
        yield slots
