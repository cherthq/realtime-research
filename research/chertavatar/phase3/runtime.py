"""Opt-in factories for a single serialized research renderer.

The caller owns model initialization, graph priming and rollback. No live
device, transport, model file, prompt or registered server default is changed.
"""

from dataclasses import dataclass
from functools import partial

from research.chertavatar.phase2.resident import SessionBank

from .appearance import Calibrate
from .engine import Renderer


@dataclass(frozen=True)
class Recipe:
    policy: str = "stream7"
    gain: float = 1.0
    appearance: str | None = None
    span: int = 0
    picture: str | None = None
    overlap: bool = False
    decoder: str = "trimmed"


MODES = {
    # The original and exact modes use the same prompts and encoder as
    # joint7. Only the renderer changes. Neither applies light correction.
    "source7": Recipe("cue7", gain=0, span=4, decoder="original"),
    "exact7": Recipe("cue7", gain=0, span=4, decoder="full"),
    "fast7": Recipe(gain=0.0),
    "smooth7": Recipe(),
    "smoothpair7": Recipe("paired7"),
    "natural7": Recipe("cue7"),
    "balance7": Recipe("cue7", appearance="balance"),
    "stitch7": Recipe("cue7", appearance="balance", span=4, overlap=True),
    "carry7": Recipe("cue7", appearance="balance", span=4),
    "joint7": Recipe("cue7", appearance="balance", span=4, picture="joint"),
    "tracked7": Recipe("cue7", appearance="balance", span=4, picture="tracked"),
    "recent7": Recipe("cue7", appearance="balance", span=4),
}


class CalibratedBank(SessionBank):
    """Collect one immutable statistic during the original startup render."""

    def __init__(self, *args, calibrator=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.calibrator = calibrator

    def render(self, audio, request):
        if self.renderer is not None:
            return super().render(audio, request)
        if not request.listening_cues:
            raise ValueError("The calibrated variant requires the normal cue policy")
        calibration = Calibrate()
        layer = self.b.modules.video_decoder.conv_norm_out
        with layer.register_forward_hook(calibration.observe):
            values = super().render(audio, request)
        if calibration.anchor is None:
            raise RuntimeError("The startup decode did not expose reference features")
        self.renderer.appearance = calibration.anchor.hook("balance")
        if self.calibrator:
            (warm,) = values
            self.renderer.exposure = self.calibrator(warm.frames)
        return values


def factory(backend, engine, recipe, *, portrait=None):
    """Return a per-call bank constructor, bound to an already primed engine."""
    if (
        backend.modules.transformer.velocity_model is not engine.model
        or not engine.branches
    ):
        raise ValueError("Prime a graph on this backend first")
    if recipe.appearance not in (None, "balance"):
        raise ValueError("Unqualified appearance policy")
    if recipe.appearance and (not recipe.gain or recipe.policy != "cue7"):
        raise ValueError("Expected the calibrated overlap and listening cue policy")

    if recipe.decoder not in ("original", "full", "trimmed"):
        raise ValueError("Unknown decoder")
    if recipe.decoder != "trimmed":
        if recipe.gain or recipe.appearance or recipe.picture or recipe.overlap:
            raise ValueError("The original decoder cannot apply join corrections")
        if recipe.decoder == "original":
            return SessionBank

    bank = CalibratedBank if recipe.appearance else SessionBank
    method = Renderer
    if recipe.overlap:
        if recipe.picture or recipe.span != 4 or not recipe.appearance:
            raise ValueError(
                "Require the global correction and independent encoder lane"
            )
        from .overlap_gpu import Bank, Extended

        bank, method = Bank, Extended

    def build(model, step, look):
        if model is not backend or (step, look) != (16, 7):
            raise ValueError("Unexpected checkpoint owner or geometry")
        return method(
            model,
            engine=engine,
            trim=recipe.decoder == "trimmed",
            gain=recipe.gain,
            fade=5,
        )

    if recipe.picture is not None:
        if (
            recipe.picture not in {"tracked", "joint"}
            or not recipe.appearance
            or portrait is None
        ):
            raise ValueError("The picture correction must be calibrated for this input")
        from .rollout import calibrate_exposure

        calibrator = partial(
            calibrate_exposure,
            portrait,
            device=backend.device,
            tracked=recipe.picture == "tracked",
            joint=recipe.picture == "joint",
        )
        return partial(CalibratedBank, factory=build, calibrator=calibrator)
    return partial(bank, factory=build)
