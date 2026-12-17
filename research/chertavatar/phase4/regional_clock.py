"""Can head motion use an earlier acoustic clock than lip articulation?

Change audiovisual RoPE only. Preserve the waveform, all self-attention
coordinates, the two-step denoiser and the timing of published frames.
The joint model shares these coordinates between queries and keys. This
is a local change of correspondence in both directions, not a lip mask.
"""

from contextlib import contextmanager

from .context_map import (
    READ,
    CrossSchedule,
    EarlierRows,
    ShortContext,
)
from .context_map import (
    REGIONAL as GRID,
)


def modification(regions, key, device):
    import torch

    region, step = READ[key]
    if region is None:
        cells = torch.ones(192, device=device)
    else:
        cells = 1 - torch.as_tensor(regions[region], device=device).flatten()
        if (
            cells.numel() != 192
            or cells.sum().item() != 183
            or not torch.all((cells == 0) | (cells == 1))
        ):
            raise ValueError("Need nine reserved video sites")
    # All four current groups receive the same map. The independent timing
    # of the two reference/history blocks stays unchanged.
    return cells.repeat(4).view(1, 1, 768, 1) * (step / 25)


def move_video(positions, change):
    if positions.shape != (1, 1, 2304, 2) or change.shape != (1, 1, 768, 1):
        raise ValueError("Expected 12 temporal groups of 12 by 16 positions")
    x = positions.clone()
    x[:, :, 1536:] += change.to(x)
    return x


class LocalSchedule(CrossSchedule):
    def __init__(self, model, change):
        super().__init__(model, -4)
        self.change = change

    @contextmanager
    def install(self, model):
        from phase3.phaseclock import remap

        with (
            remap(model.video_args_preprocessor, lambda x: move_video(x, self.change)),
            super().install(model),
        ):
            yield


class RegionalClock(ShortContext):
    methods = tuple(GRID)
    grid = GRID

    def __init__(self):
        self.maps = {}
        self.clocks = {}

    def load(self, data, who):
        from phase3.lip_attention import location
        from phase3.regions import maps

        key = who.rsplit("-", 1)[1]
        if key not in self.maps:
            regions = maps(location(key))
            self.maps[key] = {k: modification(regions, k, self.b.device) for k in READ}
        self.current = key
        return {"coordinates": self.grid, "regional": READ}

    def prime(self, b, args):
        super().prime(b, args)
        self.sources = {k: EarlierRows(self.source, 4) for k in READ}

    def stage(self, arm):
        if arm not in READ:
            return super().stage(arm)
        key = (self.current, arm)
        if key not in self.clocks:
            self.clocks[key] = LocalSchedule(
                self.engine.model, self.maps[self.current][arm]
            )
        self.engine.audio_path = self.sources[arm]
        self.engine.embedding_cache = self.clocks[key]
        return self.engine

    def verify(self):
        return {
            **super().verify(),
            "counts": {k: v.count for k, v in self.sources.items()},
            "local": [
                {"portrait": p, "method": k, "count": v.count, **v.stats()}
                for (p, k), v in self.clocks.items()
            ],
        }
