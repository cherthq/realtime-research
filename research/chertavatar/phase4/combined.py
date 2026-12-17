"""Time exact layout, checkpoint and transfer changes before altering SDPA.

Start fresh for each resolution. The wider model fits one graph set, so
compare the backend in a separate process and retain a within-run control
for the changes that preserve the original numerical path.
"""

import argparse
import sys
from collections import Counter


class Dense:
    """Replace only unmasked video self-attention. Retain the other three routes."""

    def __init__(self):
        self.sites = Counter()

    def __call__(self, original, q, k, v, heads, mask):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if mask is not None:
            self.sites["masked"] += 1
            return original(q, k, v, heads, mask)
        if not (
            heads == 32
            and q.ndim == k.ndim == 3
            and k.shape == v.shape
            and q.shape[0] == k.shape[0] == 1
            and q.shape[-1] == k.shape[-1] == heads * 128
            and all(x.dtype == torch.bfloat16 and x.stride(-1) == 1 for x in (q, k, v))
        ):
            raise ValueError("Unqualified attention dimensions")
        self.sites["dense"] += 1
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            args = (t.view(1, -1, heads, 128).transpose(1, 2) for t in (q, k, v))
            y = torch.nn.functional.scaled_dot_product_attention(*args)
        return y.transpose(1, 2).reshape_as(q)


def prepare(b, args, *, dense=False, owner=None, enhance=None):
    from phase3.graphs import streaming

    bank = streaming(args)
    if enhance is not None:
        bank.enhance = enhance
    if dense:
        bank.dense_video = Dense()
    bank.prime(b, reclaim=True, text_owner=owner)
    if dense and (
        not bank.dense_video.sites["dense"] or bank.dense_video.sites["masked"]
    ):
        raise ValueError("Unsupported attention path")
    return bank


class Wide:
    renderer = "balance"
    paper_grid = False

    def __init__(self, dense, width=768):
        self.dense = dense
        self.width = width
        self.methods = (
            ("tile", "tileLast") if dense else ("locked", "layout", "released")
        )
        if width != 768:
            self.methods = ("layout",)

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"dense": self.dense}

    def prime(self, b, args):
        from . import border, deferred, download

        self.engine = prepare(
            b, args, dense=self.dense, enhance=getattr(self, "change", None)
        )
        self.reader = download.Readback(
            self.width, locked=True, partial=False, paper_grid=self.paper_grid
        )
        self.plain = self.engine.pixels
        self.fast = border.Borders(
            b.modules.video_decoder, border.launch(), channel=True
        )
        self.workspace = deferred.install(self.engine)

    def stage(self, arm):
        self.workspace.clear()
        self.workspace.enabled = arm == "released"
        self.engine.pixels = self.plain if arm in {"locked", "tile"} else self.fast
        return self.engine

    def configure(self, runner, arm):
        runner.readback = self.reader

    def verify(self):
        self.workspace.clear()
        if not self.reader.free:
            raise RuntimeError("Outstanding readback")
        return {
            "snapshots": self.workspace.counts,
            "dense": dict(self.engine.dense_video.sites) if self.dense else {},
            "layout": self.fast.summary(),
            "bytes": self.reader.transferred,
        }


class Standard:
    methods = ("joint", "tile")

    def observe(self, b):
        return None

    def load(self, data, who):
        return {}

    def prime(self, b, args):
        self.engine = prepare(b, args)
        self.graphs = {"tile": prepare(b, args, dense=True, owner=self.engine)}

    def stage(self, arm):
        return self.graphs.get(arm, self.engine)

    def verify(self):
        return dict(self.graphs["tile"].dense_video.sites)


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Set resolution before importing worker")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--width", type=int, choices=(512, 640, 768), required=True)
    first, _ = pre.parse_known_args()
    geometry.WIDTH, geometry.HEIGHT = first.width, 3 * first.width // 4
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    p.add_argument("--capture-decoder", action="store_true")
    p.add_argument("--service", action="store_true")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--couple", action="store_true")
    p.add_argument("--spatial", action="store_true")
    p.add_argument("--body", action="store_true")
    p.add_argument("--band", action="store_true")
    streaming_options(p)
    args = p.parse_args()
    if (
        (f.WIDTH, f.HEIGHT) != (first.width, 3 * first.width // 4)
        or not args.freeze_text
        or args.cue_cache
    ):
        p.error("Use matching geometry and frozen speaking cues")
    if first.width == 640 and not args.confirm:
        p.error("640 is reserved for the independent size comparison")
    wide = first.width == 768 or args.confirm
    if not wide and args.dense:
        p.error("Default 512 study already compares both SDPA paths")
    args.family = "wide" if wide else "tile512"
    args.seed = 911 if wide else 20191
    args.seed_offset = 0 if wide else 30001
    args.rest_ms = 4500 if wide else 500
    args.period_ms = 1280
    args.cases = [0, 1] if wide else list(range(8))
    args.shifts = [0, 8, 16, 24]
    if args.confirm:
        if args.dense:
            p.error("Use the existing self-attention in the matched size control")
        args.seed = 41917
        args.seed_offset = 51889
        args.cases = list(range(8))
        args.shifts = [3, 11, 19, 27]
        args.rest_ms = {512: 500, 640: 1900, 768: 5400}[first.width]
    experiment = Wide(args.dense, first.width) if wide else Standard()
    if args.couple:
        if not args.confirm:
            p.error("Cross-grid pairing needs the confirmation seeds")
        from .cosine import SHIFTS
        from .couple import Paired

        args.shifts = [SHIFTS[0]] if first.width == 512 else list(SHIFTS)
        experiment = Paired(first.width)
    if args.body:
        if args.spatial or first.width != 640 or not args.couple:
            p.error("Need unscaled 640 noise-matched comparison")
        from .body import MotionGrid

        experiment = MotionGrid()
        args.seed = 143201
    if args.band and not args.spatial:
        p.error("--band needs the spatial control")
    if args.spatial:
        if not args.couple or first.width != 640 or not args.cache_schedule:
            p.error("Use the 640 matched sampler and position cache")
        from .space import Spatial

        args.seed = 49871
        experiment = Spatial(band=args.band)
    if args.service:
        if not args.confirm or args.couple or first.width != 768:
            p.error("Process pause study requires the 768 confirmation run")
        from .service import Service

        experiment = Service()
    if args.capture_decoder:
        if not args.confirm or args.couple or first.width != 768 or args.service:
            p.error("Decoder replay requires the 768 confirmation run")
        from .decode_graph import DecoderStudy

        experiment = DecoderStudy()
    with torch.inference_mode():
        execute(args, experiment)


if __name__ == "__main__":
    main()
