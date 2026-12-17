"""Avoid evaluating boundary outputs that the next layer will never read.

A symmetric length-three temporal kernel normally receives a replica at
both ends. Leaving one replica out removes just that end's output. A pair
of these kernels in a residual block can skip up to two outputs per end.
"""

from unittest.mock import patch


def divide(discard):
    """The first convolution must keep one neighbor for the second."""
    if discard not in (0, 1, 2):
        raise ValueError("One residual block has radius two")
    return max(0, discard - 1), min(1, discard)


def inner(module, left, right):
    """Run the original convolution, omitting unnecessary edge replicas."""
    import torch

    kernel = module.conv
    if (
        left not in (0, 1)
        or right not in (0, 1)
        or kernel.padding[0]
        or kernel.kernel_size[0] != 3
        or kernel.stride[0] != 1
        or kernel.dilation[0] != 1
    ):
        raise ValueError("Expected a symmetric radius-one kernel")

    def apply(x, causal=True):
        if causal or x.size(2) <= left + right:
            raise ValueError("Incompatible decoder slice")
        if not (left and right):
            sides = [x] if left else [x[:, :, :1], x]
            if not right:
                sides.append(x[:, :, -1:])
            x = torch.cat(sides, dim=2)
        return kernel(x)

    return patch.object(module, "forward", apply)


def narrow(stack, stage, crop):
    """Leave unverified layers on the ordinary post-operation slice."""
    from torch.nn import Identity

    left = crop.keep.start
    right = crop.after - crop.keep.stop
    if type(stage).__name__ != "ResnetBlock3D":
        return False
    if not isinstance(stage.norm3, Identity) or not isinstance(
        stage.conv_shortcut, Identity
    ):
        raise TypeError("Cannot crop a time-dependent residual shortcut")
    for module, lo, hi in zip(
        (stage.conv1, stage.conv2), divide(left), divide(right), strict=True
    ):
        if lo or hi:
            stack.enter_context(inner(module, lo, hi))

    def select_shortcut(module, args, out):
        if out.size(2) != crop.before:
            raise ValueError("Unexpected residual time geometry")
        return out[:, :, crop.keep]

    stack.callback(stage.conv_shortcut.register_forward_hook(select_shortcut).remove)
    return True
