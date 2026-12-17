"""Change only coarse spatial phases of the constant-in-time noise component.

The existing image encoder supplies a single reference frame. No later video,
current speech, previous generated frame or additional random draw is read.
"""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
from weakref import ref

RADIANS = 0.30
RADIUS = 3
SHAPE = (12, 16)
CHANNELS = 128
TOKENS = SHAPE[0] * SHAPE[1]
METHODS = ("joint", "coarse", "displaced", "away")
EXCLUDE = ("joint", "coarse", "avoidLip", "avoidTop")
FACTOR = ("joint", "coarse", "avoidLip", "cueLip", "guided", "bothLip")
CASES = [f"case-{i}-{j}" for i in range(1, 5) for j in ("call02", "call07")]
RESTART = (4, 13, 20, 29)


def directions(reference):
    import torch

    if reference.shape != (1, TOKENS, CHANNELS):
        raise ValueError("Expected the frozen 512 portrait embedding")
    x = reference.float().transpose(1, 2).reshape(1, CHANNELS, *SHAPE)
    grid = [
        torch.fft.fftfreq(d, d=1 / d, device=x.device).round().square() for d in SHAPE
    ]
    radius2 = grid[0][:, None] + grid[1][None, :]
    band = (radius2 > 0) & (radius2 <= RADIUS**2)
    spectrum = torch.fft.fft2(x)
    # A half-period shift in both axes reverses odd spatial harmonics.
    # The displaced control has exactly the same angular energy per coefficient.
    axis = spectrum / spectrum.abs().clamp_min(1e-8) * band
    return {
        "coarse": axis,
        "displaced": axis * (1 - 2 * radius2.remainder(2)),
        "away": -axis,
    }


def avoid(region):
    """Orthogonal restriction of the smooth drift to zero on nine cells.

    C selects the nine cells. P is a real circulant projector onto the
    spatial Fourier band. For d already in the band, the least-change
    feasible update is (I - PC' (CPC')^-1 C) d. Construct once on CPU.
    A hard spatial mask alone would introduce higher frequencies.
    """
    import numpy as np

    if region.shape != SHAPE or not np.isin(region, (0, 1)).all() or region.sum() != 9:
        raise ValueError("Expected a binary nine-cell region")
    indices = np.flatnonzero(region)
    lattice = np.fft.fft2(np.eye(TOKENS).reshape(TOKENS, *SHAPE))
    freqs = [np.rint(np.fft.fftfreq(n) * n) ** 2 for n in SHAPE]
    r2 = freqs[0][:, None] + freqs[1]
    support = (r2 > 0) & (r2 <= RADIUS**2)
    p = np.fft.ifft2(lattice * support).real.reshape(TOKENS, TOKENS)
    a = p[indices][:, indices]
    if np.linalg.cond(a) > 1e6:
        raise ValueError("Unstable phase constraints")
    project = p - np.linalg.solve(a, p[indices]).T @ p[indices]
    if (
        np.linalg.norm(project @ project - project) > 1e-7
        or np.max(np.abs(project[indices])) > 1e-7
    ):
        raise ValueError("Invalid constrained subspace")
    project[indices, :] = 0
    project[:, indices] = 0
    return project.astype(np.float32)


def constrain(drift, project):
    """Use equal total perturbation, independent of the actual test outputs."""
    z = drift.reshape(CHANNELS, TOKENS)
    shortened = z @ project
    # A degenerate zero perturbation stays zero even with a flat portrait.
    gain = (z.square().sum() / shortened.square().sum().clamp_min(1e-12)).sqrt()
    return (shortened * gain).reshape_as(drift)


def steer(current, direction):
    import torch

    direction, project = (
        direction if isinstance(direction, tuple) else (direction, None)
    )
    if current.shape != (1, 4 * TOKENS, CHANNELS) or direction.shape != (
        1,
        CHANNELS,
        *SHAPE,
    ):
        raise ValueError("Only a fresh four-code noise block can be steered")
    x = current.float().reshape(1, 4, *SHAPE, CHANNELS)
    mean = x.mean(1).permute(0, 3, 1, 2).contiguous()
    z = torch.fft.fft2(mean)
    angle = RADIANS * (direction * z.conj()).imag / z.abs().clamp_min(1e-8)
    # Form only the difference. Never replace the magnitude or the DC.
    drift = torch.fft.ifft2(z * (torch.polar(torch.ones_like(angle), angle) - 1)).real
    if project is not None:
        drift = constrain(drift, project)
    y = x + drift.permute(0, 2, 3, 1).unsqueeze(1)
    return y.reshape_as(current).to(current.dtype)


@contextmanager
def install(direction, record):
    import history

    draw = history.worker.noise_video_state
    used = 0

    def process(*args, **kwargs):
        nonlocal used
        state, tools = draw(*args, **kwargs)
        used += 1
        if (
            used != 1
            or kwargs["conditionings"]
            or kwargs.get("initial_latent") is not None
            or kwargs.get("noise_scale", 1.0) != 1
            or state.latent.shape != (1, 12 * TOKENS, CHANNELS)
        ):
            raise ValueError("Expected a warmed unconditioned noise draw")
        if direction is not None:
            current = state.latent[:, -4 * TOKENS :]
            current.copy_(steer(current, direction))
        return state, tools

    with patch.object(history.worker, "noise_video_state", process):
        yield
    if used != 1:
        raise ValueError("Expected one draw per half")
    record()


class Spatial:
    methods = METHODS

    def __init__(self):
        self.calls = dict.fromkeys(self.methods, 0)

    def observe(self, b):
        return directions(
            b.pipeline.pipeline_components.video_patchifier.patchify(b.reference)
        )

    def load(self, data, who):
        self.axes = data
        return {"radians": RADIANS, "radius": RADIUS, "directions": len(data)}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        self.attach(runner, arm, arm)

    def attach(self, runner, arm, noise, stage=None):
        method = runner.render.__func__
        direction = None if noise == "joint" else self.axes[noise]

        def record():
            self.calls[arm] += 1

        def run(p, *args, **kwargs):
            if stage is not None:
                stage(args[0])
            with install(direction, record):
                return method(p(), *args, **kwargs)

        runner.render = partial(run, ref(runner))

    def verify(self):
        return self.calls


class ProtectedPhase(Spatial):
    methods = EXCLUDE

    def __init__(self):
        super().__init__()
        self.maps = {}

    def load(self, data, who):
        import torch

        from phase3.lip_attention import location
        from phase3.regions import maps

        key = who.rsplit("-", 1)[1]
        axis = data["coarse"]
        if key not in self.maps:
            masks = maps(location(key))
            self.maps[key] = tuple(
                torch.tensor(avoid(masks[label]), device=axis.device)
                for label in ("mouthCue", "aboveCue")
            )
        mouth, top = self.maps[key]
        self.axes = {"coarse": axis, "avoidLip": (axis, mouth), "avoidTop": (axis, top)}
        return {
            "radians": RADIANS,
            "radius": RADIUS,
            "directions": len(self.axes),
            "rank": 19,
            "excluded": 9,
        }
