"""Private media only. Put three replays on the same audio and display timeline."""

import argparse
import json

SOURCES = (("lineage4", "adaptive"), ("lineage2", "adaptive"), ("rollgate", "fixed"))


def make(root):
    import tempfile
    from pathlib import Path

    import numpy as np
    import score

    from phase3.score_review import write
    from phase3.waveform import FS, waveform

    from .color_watch import read
    from .face_score import load_pair
    from .trajectory import roster

    data = []
    people, n, seed = roster("rollgate")
    x = waveform(n)
    for j, m in SOURCES:
        folder = root.parent / j
        meta = json.loads((folder / "protocol.json").read_text())
        if not (
            meta["pcm"] == score.sha(x)
            and meta["blocks"] == n
            and meta["seed"] == seed
            and m in meta["arms"]
        ):
            raise ValueError("Different input")
        data.append(
            (folder, m, read(folder / "blocks.jsonl", ("portrait", "method", "i")))
        )
    frames = np.empty((n * 32, 384, 512 * len(data), 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        sound = Path(tmp) / "movie.pcm"
        x[: n * 32 * FS].tofile(sound)
        for who in people:
            for i in range(0, n, 2):
                for start in [i, i + 1]:
                    if len({idx[who, m, start]["noise"] for _, m, idx in data}) != 1:
                        raise ValueError("RNG mismatch")
                for col, (src, m, idx) in enumerate(data):
                    y, _ = load_pair(src, who, idx, i, (m,))
                    frames[i * 32 : (i + 2) * 32, :, col * 512 : (col + 1) * 512] = y[
                        "coded", m
                    ]
            shown = write(
                root / (who + "-coded.mp4"), frames, {"offset": 0}, sound, cover=False
            )
            score.append("movies.jsonl", {"key": who, "start": 0, "shown": shown})
            print(who, shown, flush=True)
    (root / "complete.json").write_text(json.dumps({"clips": len(people)}))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    from inputs import ROOT

    make(ROOT)
