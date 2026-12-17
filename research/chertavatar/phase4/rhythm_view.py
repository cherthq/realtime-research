"""Re-measure before the 24 fps publication cap on reflected, decoded H.264."""

import argparse
import json

from .color_watch import read
from .face_policy import TRIALS
from .face_score import load_pair
from .pulse_view import changed, observed
from .trajectory import STUDIES


def measure(src, modes, mesh):
    from phase3.score_rollout import ROOT

    people, n, _ = TRIALS["fresh"]
    idx = read(src / "blocks.jsonl", ("portrait", "method", "i"))
    done = json.loads((src / "complete.json").read_text())
    if not len(idx) == done["n"] == len(people) * n * len(modes):
        raise ValueError("Trajectory changed")
    count = 0
    with (ROOT / "mirror.jsonl").open("x") as out:
        for who in people:
            last = {}
            for i in range(0, n, 2):
                coded, sizes = load_pair(src, who, idx, i, modes)
                for m in modes:
                    trace = []
                    straight = []
                    for rgb in coded["coded", m]:
                        if src.name in (
                            "rollgate",
                            "guardseed",
                            "lineage2",
                            "lineage4",
                        ):
                            # observed() reflects its input. Double reflection
                            # is the native reading, from the same decode.
                            for im, values in ((rgb, trace), (rgb[:, ::-1], straight)):
                                try:
                                    _, gap = observed(mesh, im)
                                except ValueError as err:
                                    if str(err) != "Need a complete paired track":
                                        raise
                                    gap = None
                                values.append(gap)
                        else:
                            face, gap = observed(mesh, rgb)
                            trace.append([gap, *changed(last.get(m, face), face)])
                            last[m] = face
                    out.write(
                        json.dumps(
                            {
                                "key": who,
                                "method": m,
                                "i": i,
                                "trace": trace,
                                **({"straight": straight} if straight else {}),
                                "bytes": sizes[m],
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    count += 1
            print(who, count, flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=STUDIES)
    args = parser.parse_args()
    from phase3.score_rollout import ROOT, mp

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        count = measure(ROOT.parent / args.job, STUDIES[args.job], mesh)
    (ROOT / "complete.json").write_text(json.dumps({"job": args.job, "rows": count}))


if __name__ == "__main__":
    main()
