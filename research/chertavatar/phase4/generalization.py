"""Transfer a fixed speech release gate across reference portraits."""

from .closing import TailTrial

SEED = {"portraitgate": (6, 2412309), "portraitshift": (22, 2416031)}
ARMS = ("joint", "tailRamp", "aboveRamp", "upperRamp")
PORTRAITS = tuple(f"call{i:02}" for i in range(1, 11))
DEVELOPMENT = ("call02", "call07")


def roster(cases):
    base = cases[::2]
    if len(cases) != 8 or [a["key"] for a in base] != [
        f"case-{n}-call07" for n in range(1, 5)
    ]:
        raise ValueError("Unexpected source list")
    return [
        dict(row, key=f"case-{n}-{p}", who=p, seed=n * 100 + i)
        for n, row in enumerate(base, 1)
        for i, p in enumerate(PORTRAITS, 1)
    ]


class Transfer(TailTrial):
    methods = ARMS
    design = staticmethod(roster)

    def calibrate(self, b, d, ref):
        import json

        import fixed as f
        import torch

        from .face_color import FaceColor

        # The panel validates the origin hash for this same region while
        # constructing the ordinary Joint head, before calling this hook.
        regions = json.loads((f.ROOT.parent / "regions" / "regions.json").read_text())
        self.sample = {
            "image": regions[d["who"]]["sha"],
            "pcm": d["pcm_sha"],
            "reference": d["video_sha"],
        }
        self.upper = FaceColor(
            torch.as_tensor(ref[-1:], device=b.device),
            regions[d["who"]]["region"],
            mode="upper3",
        )

    def load(self, data, who):
        return {**super().load(data, who), **self.sample}

    def configure(self, runner, arm):
        if arm not in ARMS:
            raise ValueError("Unregistered transfer arm")
        super().configure(runner, "joint" if arm == "joint" else "tailRamp")
        if arm == "aboveRamp":
            cues = self.engine.interval_cue
            cues.regions = dict(cues.regions, mouthCue=cues.regions["aboveCue"])
        if arm == "upperRamp":
            runner.exposure = self.upper


def main():
    import argparse

    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    p.add_argument("family", choices=list(SEED))
    args = p.parse_args()
    if (
        args.freeze_text
        or not args.cue_cache
        or args.swap_cues
        or (f.WIDTH, f.HEIGHT) != (512, 384)
    ):
        p.error("Use the dynamic 512 text bank")
    offset, args.seed_offset = SEED[args.family]
    args.seed = 3813 + offset
    args.shifts = [offset]
    args.cases = list(range(len(PORTRAITS) * 4))
    args.period_ms = 1280
    args.rest_ms = 500
    with torch.inference_mode():
        execute(args, Transfer())


if __name__ == "__main__":
    main()
