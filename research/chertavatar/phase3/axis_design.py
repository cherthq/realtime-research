"""Fixed cohorts for the history correction and the held-back rerun."""

GAINS = {"balance": 0.0, "mild": 0.085, "local": 0.21, "uniform": 0.21}
PAIRED = {arm: GAINS[arm] for arm in ("balance", "local")}

# The first run replays both original trajectories under the new output
# treatment. Keep that verification separate from the four new seeds.
CONFIRM = {
    "tied": ("call02", 170911),
    "tied2": ("call02", 870053),
    "tied3": ("call07", 870061),
    "tied4": ("call08", 870073),
    "tied5": ("call10", 870083),
}
BLOCKS = 240
TRAILING = 10


def visible_tail():
    return sum(
        (89 + tick) % 25 != 24 for tick in range((BLOCKS - TRAILING) * 32, BLOCKS * 32)
    )
