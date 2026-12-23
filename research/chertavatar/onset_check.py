"""Necessary conditions for repairing an early lip event before speech begins."""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


@dataclass(frozen=True)
class Result:
    early: bool
    no_window: bool
    step_conflict: bool

    @property
    def blocked(self) -> bool:
        """False means undecided. Other constraints could still prevent a repair."""
        return self.no_window or self.step_conflict


def check(
    speech: Sequence[float],
    quiet: Sequence[float],
    onset: int,
    display: Sequence[int],
    *,
    scan_from: int = 0,
    threshold: float = 0.02,
) -> Result:
    """Test an immutable speech suffix against its paired silent continuation.

    Inputs are per-source lip gaps in mouth widths. display maps each clock
    position to a source index. At entry we need two consecutive source
    pictures. A four-position run must begin no later than onset + 2.
    """
    if not (0 <= scan_from < onset and onset + 6 <= len(display)):
        raise ValueError("need a pre-speech interval and six positions from onset")
    if len(speech) != len(quiet) or not isfinite(threshold) or threshold <= 0:
        raise ValueError("expected paired tracks and a positive threshold")
    if any(not isfinite(v) or v < 0 for track in (speech, quiet) for v in track):
        raise ValueError("missing or invalid aperture")
    if any(j < 0 or j >= len(speech) for j in display) or any(
        a > b for a, b in zip(display, display[1:])
    ):
        raise ValueError("invalid source timeline")
    t = display[onset]
    if display[onset - 1] != t - 1:
        raise ValueError("the entry step must join adjacent source pictures")

    flags = [abs(speech[j] - quiet[j]) > threshold for j in display]
    early = any(all(flags[j : j + 4]) for j in range(scan_from, onset))
    if not early:
        return Result(False, False, False)

    # The suffix is fixed. Missing every acceptable window cannot be repaired.
    no_window = not any(all(flags[j : j + 4]) for j in range(onset, onset + 3))
    # If the first three positions differ, the last silent position must
    # remain within threshold of quiet. Can it reach the first spoken gap?
    cap = max(abs(speech[j] - speech[j - 1]) for j in range(1, t + 1))
    required = abs(speech[t] - quiet[t - 1]) - threshold
    conflict = all(flags[onset : onset + 3]) and required > cap + 2e-10
    return Result(True, no_window, conflict)
