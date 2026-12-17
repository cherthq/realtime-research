"""One-time immutable media. Renderer state materializes only on divergence."""

import copy
from dataclasses import replace
from types import MappingProxyType

import numpy as np


def immutable(x):
    # setflags(write=False) alone is reversible on an owning array.
    if (x.dtype, x.ndim) not in ((np.uint8, 4), (np.int16, 3)):
        raise ValueError("Expected RGB frames or motion grid")
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def freeze_json(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze_json(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(v) for v in value)
    if isinstance(value, (float, int, str)) or value is None:
        return value
    raise TypeError("Non JSON value in static header")


def seal(table):
    copy_table = copy.copy(table)
    data = {}
    for k, bundle in table.data.items():
        if any(p is None or p.session is not None for p in bundle.poses):
            raise ValueError("Use a full, synthetic checkpoint bank")
        codes = tuple(
            replace(c, last=immutable(c.last), metrics=freeze_json(c.metrics))
            for c in bundle.codes
        )
        data[k] = replace(
            bundle, pixels=tuple(immutable(f) for f in bundle.pixels), codes=codes
        )
    copy_table.data = MappingProxyType(data)
    copy_table.sealed = True
    return copy_table
