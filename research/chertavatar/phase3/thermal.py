"""Check driver counters, including brief slowdowns between live polls."""

import re
import subprocess


def counters(dump):
    result = {}
    for key in ("SW Thermal Slowdown", "HW Thermal Slowdown"):
        values = re.findall(rf"^\s*{key}\s*:\s*(\d+) us\s*$", dump, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f"Expected one GPU with a cumulative {key} counter")
        result[key[:2]] = int(values[0])
    return result


def sample():
    return counters(
        subprocess.check_output(
            ["nvidia-smi", "-i", "0", "-q", "-d", "PERFORMANCE"], text=True, timeout=10
        )
    )


def verify(before, after):
    changes = {k: after[k] - before[k] for k in ("SW", "HW")}
    if any(changes.values()):
        raise RuntimeError(
            f"Thermal counters changed during measurement (us) {changes}"
        )
    return changes
