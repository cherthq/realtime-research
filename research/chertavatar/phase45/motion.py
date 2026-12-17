"""A pose readout on the video VAE path, after committing the transformer state.

Contrast on two available codes cannot use unobserved audio or codes past
that pair. The one-sided alternative uses the preceding decoded code, even
at a midpoint. Always derive from the original codes. Never recursively
amplify a modified pose. The native prefix and overlap support stay in use.
"""

RULES = {
    "plain": ("pair", 0.0, False),
    "pair15": ("pair", 0.15, False),
    "pair30": ("pair", 0.30, False),
    "pairneg": ("pair", -0.30, False),
    "pairaway": ("pair", 0.30, True),
    "past15": ("past", 0.15, False),
    "past30": ("past", 0.30, False),
    "pastneg": ("past", -0.15, False),
    "pastaway": ("past", 0.15, True),
    "trend": ("trend", 0.15, False),
    "trend24": ("trend", 0.24, False),
    "trend30": ("trend", 0.30, False),
    "trendneg": ("trend", -0.24, False),
    "trendaway": ("trend", 0.24, True),
    "joint": ("joint", 0.30, False),
    "jointlow": ("joint", 0.20, False),
    "jointneg": ("joint", -0.30, False),
    "jointaway": ("joint", 0.30, True),
    "blend": ("blend", 0.15, False),
    "blendaway": ("blend", 0.15, True),
    "blendneg": ("blend", -0.15, False),
    "away15": ("pair", 0.15, True),
    "neg15": ("pair", -0.15, False),
    "driftaway": ("trend", 0.15, True),
    "driftneg": ("trend", -0.15, False),
    "anchor20": ("anchor", 0.20, False),
    "anchor40": ("anchor", 0.40, False),
    "anchorneg": ("anchor", -0.30, False),
    "anchoraway": ("anchor", 0.30, True),
    "swing20": ("swing", 0.20, False),
    "swing40": ("swing", 0.40, False),
    "swingneg": ("swing", -0.30, False),
    "swingaway": ("swing", 0.30, True),
}


def residual(x, kind):
    """Time-major. Works with numpy or torch. Never modify x in place."""
    if len(x) not in (6, 8):
        raise ValueError("Need four history codes and one or two known pairs")
    if kind == "blend":
        return residual(x, "pair") + residual(x, "trend")
    if kind == "joint":
        return residual(x, "pair") + 0.5 * residual(x, "trend")
    if kind == "pair":
        pairs = x.reshape(len(x) // 2, 2, *x.shape[1:])
        return (pairs - pairs.mean(1)[:, None]).reshape(x.shape)
    out = x * 0
    if kind not in ("past", "trend"):
        raise ValueError("Unknown motion filter")
    out[1:] = x[1:] - x[:-1]
    if kind == "trend":
        out[2:] = (x[2:] - x[:-2]) * 0.5
    return out


def opening(z):
    """Freeze the four committed codes before the first replaceable packet."""
    if tuple(z.shape) != (1, 128, 8, 12, 16):
        raise ValueError("Unexpected opening")
    return z[0, :, :4].float().mean(1).clone()


def posture(frame, initial, weight, kind):
    """Remove the weighted per-channel spatial mean of the pose residual.

    A 'swing' is only the pair's displacement away from the starting pose.
    Within-pair differences pass through unchanged, before BF16 rounding.
    """
    if kind not in ("anchor", "swing") or initial is None:
        raise ValueError("Missing posture or invalid mode")
    if len(frame) not in (6, 8) or frame.shape[1:] != initial.shape:
        raise ValueError("Unexpected pose geometry")
    value = frame - initial
    if kind == "swing":
        value = value - residual(value, "pair")
    offset = (value * weight).sum((-2, -1))[..., None, None]
    return value - offset / weight.sum()


def vary(z, start, weight, arm, initial=None):
    if (
        tuple(z.shape) != (1, 128, 8, 12, 16)
        or tuple(weight.shape) != (12, 16)
        or start not in (0, 16)
    ):
        raise ValueError("Unknown decoder geometry")
    if arm == "plain":
        return z
    kind, gain, offtarget = RULES[arm]
    if offtarget:
        weight = weight.flip(0)
    n = 6 if start == 0 else 8
    out = z.clone()
    frame = z[0, :, :n].transpose(0, 1).float()
    if kind in ("anchor", "swing"):
        extra = posture(frame, initial, weight, kind)
    else:
        extra = residual(frame, kind)
    out[0, :, :n].copy_((frame + (weight * gain) * extra).transpose(0, 1))
    return out
