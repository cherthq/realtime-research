"""Output labels shared by the optional offline scoring jobs."""

from . import body, cosine, display_code, generalization, phaseangle
from .body_text import METHODS as TEXT
from .closing import GUARDS, SETTING, TAIL
from .context_map import GRIDS
from .continuation import BODY, LOOK
from .crossed import DESIGNS as CROSSED
from .depth import CHECKS, PANELS
from .feature_band import METHODS as BAND
from .harmonic import SCHEDULE as HARMONIC
from .isolate import METHODS as ISOLATE
from .isolate import RealTail
from .observed import METHODS as READS
from .prompt_length import TRIALS as DURATION
from .provisional import TRIALS as QUARTER
from .published_grid import JOBS as RASTER
from .quarter_input import REPEAT
from .quarter_input import TRIALS as BUDGET
from .solver_cue import ALLOCATION
from .space import SCALES

FOCUS_LAYERS = tuple(i for i in range(4, 44) if i != 24)

ARMS = {
    **{job: (arm,) for job, (_, arm) in RASTER.items()},
    **CHECKS,
    **QUARTER,
    **DURATION,
    **BUDGET,
    **REPEAT,
    **{k: v[2] for k, v in CROSSED.items()},
    "bodyfill": BODY,
    "bodydose": RealTail.methods,
    "bodykeys": READS,
    "bodytext": TEXT,
    "bodyband": BAND,
    "striplight": ISOLATE,
    "harmonic": tuple(HARMONIC),
    **dict.fromkeys(("origin2", "origin4"), ("native", "adaptive")),
    **{k: tuple(grid) for k, grid in GRIDS.items()},
    "completepcm": tuple(LOOK),
    "phaseangle": phaseangle.METHODS,
    "exclude": phaseangle.EXCLUDE,
    "factor": phaseangle.FACTOR,
    "closing": tuple(SETTING),
    "holdword": tuple(GUARDS),
    **dict.fromkeys(generalization.SEED, generalization.ARMS),
    **{k: tuple(group) for k, group in PANELS.items()},
    "tailgain": tuple(TAIL),
    "solvergates": tuple(ALLOCATION),
    "gapcode": display_code.METHODS,
    "spatial640": tuple(SCALES),
    "body640": tuple(body.ARMS),
    "band640": tuple(SCALES),
    "lift640": cosine.PAIR,
    "lift768": cosine.PAIR,
    "confirm512": ("layout",),
    "confirm640": ("layout",),
    "confirm768": ("locked", "layout", "released"),
    "tile768": ("tile", "tileLast"),
    "tile512": ("joint", "tile"),
    "precision": ("joint", "fused", "fast"),
    "mixed": ("joint", "protected", "reverse"),
    "energy": ("joint", "energy", "flat", "reverse"),
    "ref0": ("joint", "fixed"),
    "ref1": ("joint", "one"),
    "ref2": ("joint", "two"),
}


def main():
    import argparse
    import json

    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("image", "timing"))
    p.add_argument("job", choices=list(ARMS))
    args = p.parse_args()
    trial = ROOT.parent / args.job
    spec = json.loads((trial / "protocol.json").read_text())
    if (
        tuple(spec["methods"]) != ARMS[args.job]
        or not (trial / "complete.json").is_file()
    ):
        p.error("Missing condition or trial")
    if args.kind == "image" and args.job in RASTER:
        from .published_grid import image

        image(args.job)
    elif args.kind == "image":
        from phase3 import score_iqa

        score_iqa.GROUPS[args.job] = (args.job,)
        score_iqa.CROPS.add(args.job)
        score_iqa.main(args.job)
    else:
        from phase3 import score_phonetic

        score_phonetic.CHECKS[args.job] = ARMS[args.job]
        score_phonetic.run(args.job)


if __name__ == "__main__":
    main()
