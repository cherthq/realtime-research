"""Remember which independent, read-only snapshot is in graph scratch."""

import weakref


class Workspace:
    """One serialized worker. Invalidate *before* any front replay or restore.

    Cache and prefix are owned together by a checkpoint and never modified
    in place. A caller can keep arbitrary old branches alive. Weak references
    neither pin their storage nor match a recycled object address.
    """

    def __init__(self):
        self.hits = 0
        self.restores = 0
        self.clear()

    def clear(self):
        self.owner = None
        self.entries = {}

    def record(self, cache, prefix):
        if not prefix:
            raise ValueError("An empty prefix cannot name a workspace")
        self.entries = {
            k: (weakref.ref(x), weakref.ref(y)) for k, (x, y) in prefix.items()
        }
        self.owner = weakref.ref(cache)

    def acquire(self, cache, prefix):
        if (
            self.owner is not None
            and self.owner() is cache
            and prefix.keys() == self.entries.keys()
            and all(
                x() is prefix[k][0] and y() is prefix[k][1]
                for k, (x, y) in self.entries.items()
            )
        ):
            self.hits += 1
            return True
        self.clear()
        self.restores += 1
        return False
