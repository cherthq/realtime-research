"""Delay a midpoint copy until a second writer or an external reader needs it.

Single worker and CUDA stream, two 16-tick halves, immutable saved tensors.
No owner ever sees mutable graph buffers. On overwrite the only live lease
is first converted into a regular stand-alone snapshot. A released prefix
requires no GPU copies.
"""

import weakref
from collections.abc import Mapping

from phase3.workspace import Workspace


class Storage:
    def __init__(self, cache, kv, workspace):
        self.target = cache
        self.data = kv
        self.workspace = workspace
        self.slot = None
        self.sealed = False

    def materialize(self, reason):
        if self.slot is not None:
            self.target, self.data = self.workspace.copy(self.slot)
            self.slot = None
            self.workspace.counts[reason] += 1
            self.workspace.pending = None


class Cache:
    def __init__(self, storage):
        object.__setattr__(self, "_owner", storage)

    def __getattr__(self, key):
        owner = self._owner
        if key != "populated":
            owner.materialize("read")
        return getattr(owner.target, key)

    def __setattr__(self, key, value):
        owner = self._owner
        owner.materialize("read")
        setattr(owner.target, key, value)


class Prefix(Mapping):
    def __init__(self, storage):
        self._owner = storage

    @property
    def held_tokens(self):
        owner = self._owner
        source = owner.slot.out if owner.slot is not None else owner.data
        return source[0, 0][0].shape[1]

    def __len__(self):
        owner = self._owner
        return len(owner.slot.out if owner.slot is not None else owner.data)

    def __iter__(self):
        self._owner.materialize("read")
        return iter(self._owner.data)

    def __getitem__(self, key):
        self._owner.materialize("read")
        return self._owner.data[key]

    def __setitem__(self, key, value):
        # A cold or non-captured call writes the normal eager prefix.
        if self._owner.sealed:
            raise ValueError("Saved prefix is read only")
        self._owner.data[key] = value


class Deferred(Workspace):
    """Copy on overwrite or inspection. The default reference path stays eager."""

    def __init__(self, copy):
        self.pending = None
        self.copy = copy
        self.enabled = True
        self.counts = {"issued": 0, "consumed": 0, "expired": 0, "write": 0, "read": 0}
        super().__init__()

    def new_buffers(self, cache, kv):
        if not self.enabled:
            return cache, kv
        owner = Storage(cache, kv, self)
        return Cache(owner), Prefix(owner)

    @staticmethod
    def pair(cache, prefix):
        if not isinstance(prefix, Prefix):
            return None
        if not isinstance(cache, Cache) or cache._owner is not prefix._owner:
            raise ValueError("Mismatched cache and projected prefix")
        return prefix._owner

    def clear(self):
        if self.pending is not None:
            old = self.pending()
            if old is None:
                self.counts["expired"] += 1
            else:
                old.materialize("write")
            self.pending = None
        super().clear()

    def defer(self, cache, result, slot):
        owner = self.pair(cache, result)
        if owner is None:
            return False
        if (
            self.pending is not None
            or owner.workspace is not self
            or owner.sealed
            or owner.data
            or not slot.out
        ):
            raise ValueError("Incompatible checkpoint writer")
        owner.slot = slot
        owner.sealed = True
        self.pending = weakref.ref(owner)
        self.counts["issued"] += 1
        return True

    def acquire(self, cache, prefix):
        owner = self.pair(cache, prefix)
        if owner is not None and owner.slot is not None:
            if self.pending is None or self.pending() is not owner:
                raise ValueError("Prefix belongs to another workspace")
            self.hits += 1
            self.counts["consumed"] += 1
            return True
        # Ordinary restore. Base acquire calls clear *before* any overwrite.
        return super().acquire(cache, prefix)


def install(engine):
    if (
        type(engine.workspace) is not Workspace
        or not engine.shared
        or engine.window != 16
        or engine.priming
        or getattr(engine, "save_eight", False)
        or set(engine.branches) != {0, 1}
        or engine.branches[0].cache is not engine.branches[1].cache
        or engine.branches[0].out is not engine.branches[1].kv
    ):
        raise ValueError("Requires a single, primed pair of shared graphs")

    from phase3.graphs import bank, snapshot

    def copy(slot):
        cache = type(slot.cache)()
        snapshot(cache, slot.cache, shared=True)
        return cache, bank(None, slot.out)

    engine.workspace.clear()
    engine.workspace = Deferred(copy)
    return engine.workspace
