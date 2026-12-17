"""Shorten visual context only. Never edit or delay the emitted waveform."""

from contextlib import contextmanager

# Additional right context, VAE row shift and AV rotary time shift in 40 ms units.
ARMS = {
    "joint": (7, 0, 0),
    "omit3": (3, 0, 0),
    "delay3": (3, 4, 0),
    "retime3": (3, 4, -4),
}


CLOCK_GRID = {
    "joint": (7, 0, 0),
    "retime5": (5, 2, -2),
    "retime4": (4, 3, -3),
    "retime2": (2, 5, -5),
    "retime0": (0, 7, -7),
}
# Name, unmodified sites, additional time read outside those sites.
READ = {
    "lagBody": ("mouthCue", -2),
    "lagOther": ("aboveCue", -2),
    "leadBody": ("mouthCue", 2),
    "lagAll": (None, -2),
}
REGIONAL = {
    "joint": ARMS["joint"],
    "retime3": ARMS["retime3"],
    **dict.fromkeys(READ, ARMS["retime3"]),
}
GRIDS = {"short": ARMS, "offsets": CLOCK_GRID, "regional": REGIONAL}


def align(encoded, shift=4):
    """Reindex existing rows of the rolling 71-tick waveform.

    The unchanged worker selects rows 39:71. Provide rows 35:67 instead.
    The leading padding is never read. Do not modify graph-owned encoder outputs.
    """
    import torch

    if tuple(encoded.shape) != (1, 8, 72, 16):
        raise ValueError("Only for the 32 + 32 + 7 steady-state input")
    if type(shift) is not int or not 1 <= shift <= 7:
        raise ValueError("Unsupported row shift")
    return torch.cat((encoded[:, :, :shift], encoded[:, :, :-shift]), dim=2)


class EarlierRows:
    def __init__(self, producer, shift=4):
        self.shift = shift
        self.producer = producer
        self.count = 0

    def __call__(self, audio, encoder):
        self.count += 1
        return align(self.producer(audio, encoder), self.shift)

    def counters(self):
        return {**self.producer.counters(), "row_shifts": self.count}


class CrossSchedule:
    """Isolate shifted cross-embeddings from the original memoized values."""

    def __init__(self, model, offset=-4):
        from phase3.schedule_cache import Schedule

        self.offset = offset
        self.shifted = Schedule(model)
        self.count = 0

    @contextmanager
    def install(self, model):
        from phase3.phaseclock import clock

        self.count += 1
        # Remap on the outside so even a cache hit runs the guarded wrapper.
        with clock(model, self.offset), self.shifted.install(model):
            yield

    def stats(self):
        return self.shifted.stats()


class ShortContext:
    grid = ARMS
    methods = tuple(grid)

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"coordinates": self.grid}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)
        self.normal = self.engine.embedding_cache
        self.source = self.engine.audio_path
        if self.normal is None or self.source is None:
            raise ValueError("Requires prepared audio and separate AV schedules")
        self.earlier = {
            d: EarlierRows(self.source, d)
            for d in sorted({v[1] for v in self.grid.values()} - {0})
        }
        self.moved = {
            d: CrossSchedule(self.engine.model, d)
            for d in sorted({v[2] for v in self.grid.values()} - {0})
        }

    def stage(self, arm):
        _, earlier, shift = self.grid[arm]
        self.engine.audio_path = self.earlier.get(earlier, self.source)
        self.engine.embedding_cache = self.moved.get(shift, self.normal)
        return self.engine

    def configure(self, runner, arm):
        if runner.step != 16 or runner.b.position <= 0:
            raise ValueError("Expected a warmed half-window")
        runner.look = self.grid[arm][0]

    def verify(self):
        # Count actual interventions, including one 32-tick warm-up per arm.
        return {
            "schedule": self.moved[-4].stats(),
            "shifted": self.earlier[4].count,
            "retimed": self.moved[-4].count,
            "ordinary": self.normal.stats(),
        }


class OffsetGrid(ShortContext):
    grid = CLOCK_GRID
    methods = tuple(grid)

    def verify(self):
        result = {"joint": self.normal.stats()}
        for k, (_, rows, offset) in self.grid.items():
            if not offset:
                continue
            result[k] = {
                **self.moved[offset].stats(),
                "shifted": self.earlier[rows].count,
                "retimed": self.moved[offset].count,
            }
        return result
