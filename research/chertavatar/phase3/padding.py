"""Change the right temporal boundary of a symmetric streaming VAE.

Use only samples inside the current decode. No future waveform, retained
input latents from a discarded block or second call to the generator.
"""

from contextlib import ExitStack, contextmanager

import numpy as np

# Prefix and full-window values are never extrapolated. Only the back
# half ends at the true right boundary of the eight input latents.
RULES = {
    "root": ("early", "average", 0.5),
    "slow": ("early", "average", 0.25),
    "stage": ("late", "periodic", 0.5),
    "velocity": ("late", "linear", 0.25),
    "reflect": ("late", "linear", -0.5),
    "multi": ("all", "average", 0.25),
    "coarse": ("early", "linear", 0.25),
}
ARMS = ("window", "match", "decay", "soft", *RULES)


def decay(penalty, width=5):
    """Hold the overlap fixed and trade pixel bias against temporal error.

    Minimize sum(w[t]^2 + penalty * (w[t]-w[t-1])^2), with w[-1]=1
    and w[width]=0. The first coefficient is for the shared tick itself.
    No parameters are estimated on the diagnostic movies.
    """
    if not 1 <= width <= 12 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid edge constraint")
    delta = np.diff(np.eye(width + 2), axis=0)
    lhs = delta[:, 1:-1]
    weights = np.linalg.solve(
        np.eye(width) + penalty * (lhs.T @ lhs), -penalty * lhs.T @ delta[:, 0]
    )
    return np.r_[1.0, weights]


def predict(x, period, kind, amount):
    """Extrapolate into a single normally replicated row of a padded input."""
    if x.ndim != 5 or x.shape[2] < 4 or period not in (1, 2, 4, 8):
        raise ValueError("Unknown temporal extent")
    # x contains both replicated margins. Read only unpadded rows.
    last = x[:, :, -2]
    if kind == "linear":
        return last + amount * (last - x[:, :, -3])
    if kind == "periodic":
        # The next phase of the temporal shuffle occurred one cycle ago.
        if period == 1 or x.shape[2] < period + 2:
            raise ValueError("Not enough history for a complete cycle")
        estimate = x[:, :, -1 - period]
    elif kind == "average":
        estimate = x[:, :, -5:-2].mean(dim=2)
    else:
        raise ValueError("Unknown extension")
    return last + amount * (estimate - last)


def _hook(period, kind, strength):
    def fill(module, args):
        (x,) = args
        # The pinned CausalConv3d makes a fresh torch.cat buffer. Only
        # this temporary replica is overwritten, never the skip branch.
        x[:, :, -1].copy_(predict(x, period, kind, strength))

    return fill


@contextmanager
def extend(decoder, rule):
    """Attach a correction only when the decoder reaches its real right end."""
    from .decoder import operations

    scope, kind, amount = RULES[rule]
    period = 1
    count = 0
    with ExitStack() as stack:
        for stage, (radius, stride) in operations(decoder):
            active = "late" if period > 1 else "early"
            if scope in ("all", active):
                if radius == 2:
                    modules = [stage.conv1, stage.conv2]
                elif type(stage).__name__ == "DepthToSpaceUpsample":
                    modules = [stage.conv]
                else:
                    modules = [stage]
                for module in modules:
                    if (
                        type(module).__name__ != "CausalConv3d"
                        or module.conv.padding[0] != 0
                    ):
                        raise ValueError("Unknown temporal padding layer")
                    hook = _hook(period, kind, amount)
                    stack.callback(module.conv.register_forward_pre_hook(hook).remove)
                    count += 1
            period *= stride
        if period != 8 or not count:
            raise ValueError("Unexpected frame expansion")
        yield
