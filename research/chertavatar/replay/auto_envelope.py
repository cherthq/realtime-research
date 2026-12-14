"""Turn a local PCM power envelope into four cue strengths without event labels."""

import numpy as np

RULES = ("release", "hold", "ramp", "overlap")


def envelope(samples, past, fs, arm, base):
    assert samples.shape == (39 * fs,) and past.size >= 7 * fs and len(base) == 4
    assert arm in RULES
    obs = np.concatenate((past[-7 * fs :], samples)).reshape(46, fs)
    active = np.mean((obs / 32768.0) ** 2, axis=1) > 10**-4.6
    strengths = []
    for k in range(4):
        start = 7 + k * 8
        stop = start + 8
        nxt = np.flatnonzero(active[stop : stop + 7])
        # Quiet ticks after the cell. Seven means right-censored.
        lead = int(nxt[0]) if nxt.size else 7
        weight = base[k]
        if not active[start:stop].any():
            if arm == "release":
                if lead < 7:
                    weight = 0.25 + 0.75 * lead / 7
            elif arm == "hold":
                if lead == 7:
                    weight = 1.0
            else:
                weight = 0.25 + 0.75 * lead / 7
        elif arm == "overlap":
            # Partial exposure only if a majority of the cell belongs to
            # an uninterrupted eight-tick pause, with the last 3 ticks
            # before speech reserved for anticipatory motion.
            quiet = ~active[start - 7 : stop + 7]
            runs = (
                np.convolve(quiet.astype(int), np.ones(8, dtype=int), mode="valid") == 8
            )
            eligible = (
                np.convolve(runs.astype(int), np.ones(8, dtype=int), mode="full")[7:15]
                > 0
            )
            safe = ~np.lib.stride_tricks.sliding_window_view(
                active[start : stop + 3], 4
            ).any(-1)
            mass = int((eligible & safe).sum())
            if mass >= 5:
                weight = 0.5 * mass / 8
        strengths.append(float(weight))
    return tuple(strengths)
