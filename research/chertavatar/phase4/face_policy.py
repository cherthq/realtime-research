"""Pre-specified face residual arms. No torch import in the evidence reader."""

LAYER_MODES = ("stationary", "track", "threshold", "above")

# Bound in RGB levels, soft threshold in levels, radius multiplier.
GRID = {
    "track": (8, 0, 1.0),
    "strong": (24, 0, 1.0),
    "wide": (8, 0, 1.25),
    "broad": (24, 0, 1.25),
    "soft": (8, 1.5, 1.0),
    "firm": (24, 1.5, 1.0),
    "softWide": (8, 1.5, 1.25),
    "firmWide": (24, 1.5, 1.25),
}
SETTINGS = {
    **GRID,
    "stationary": GRID["track"],
    "above": GRID["track"],
    "threshold": (8, 3, 1.0),
}

# (kernel width, use scale and roll, restrict large luminance differences)
ABLATIONS = {
    "softWide": (5, False, True),
    "local3": (3, False, True),
    "uniform3": (3, False, False),
    "turn5": (5, True, True),
    "turn3": (3, True, True),
    "equal3": (3, True, False),
}
SETTINGS.update({k: GRID["softWide"] for k in ABLATIONS})

REPEAT = {"stable16": "sustain", "stable1": "spatial"}
PROTECTED = ("upper3", *REPEAT.values())
SETTINGS.update(dict.fromkeys(PROTECTED, SETTINGS["equal3"]))

# The two extra portraits were held out of the color screen.
TRIALS = {
    "fresh": (tuple(f"call{i:02d}" for i in range(1, 11)), 24, 921401),
    "upper": (tuple(f"call{i:02d}" for i in range(1, 11)), 24, 921401),
    "newtint": (tuple(f"call{i:02d}" for i in range(1, 11)), 24, 3716598),
    "tinttest": (("call02", "call07"), 240, 921501),
    "tintmore": (("call08", "call10"), 240, 921601),
}
TRIALS.update(dict.fromkeys(REPEAT, TRIALS["fresh"]))
DISPLAY = ("fixed", "equal3")


def arms(study):
    if study in REPEAT:
        return ("fixed", REPEAT[study])
    return ("fixed", "upper3") if study in ("upper", "newtint") else DISPLAY
