"""ABBA comparison of fixed text K/V. Fail if caching alters even one pixel."""

from contextlib import nullcontext
from pathlib import Path

import fixed as f
import torch
from inputs import cases, digest
from phase1_sweep import shifted

from .bench import run
from .cache import fixed_text


@torch.inference_mode()
def main():
    data = cases()
    f.write(
        "protocol.json",
        {"sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}},
    )
    b = f.start()
    with f.sampler(b, 2):
        initial = [(f.fresh(b, d["who"], d["seed"]), b.reference) for d in data[:2]]
        for seq, enabled in enumerate((False, True, True, False)):
            with fixed_text(b) if enabled else nullcontext() as cache:
                for i in range(2):
                    h, b.reference = initial[i]
                    b.seed = data[i]["seed"]
                    d = shifted(data[i], 0 if seq < 2 else 16)
                    for method in (
                        ("two", "16+7") if (seq + i) % 2 == 0 else ("16+7", "two")
                    ):
                        f.put(b, h)
                        run(b, h, d, method, seq < 2)
                        f.append(
                            "arms.jsonl",
                            {
                                "arm": seq,
                                "key": d["key"],
                                "shift": d["shift"],
                                "method": method,
                                "cached": enabled,
                                "bytes": cache.bytes if enabled else 0,
                            },
                        )
                        print(
                            seq, d["key"], method, enabled, f.check_temp() if i else ""
                        )
        import json

        rows = [
            json.loads(line)
            for line in (f.ROOT / "clips.jsonl").read_text().splitlines()
        ]
        duplicates = {}
        for r in rows:
            duplicates.setdefault((r["key"], r["shift"], r["method"]), []).append(
                (r["full_sha"], r["noise_sha"])
            )
        assert len(duplicates) == 8
        assert all(len(v) == 2 and v[0] == v[1] for v in duplicates.values())
        f.write(
            "complete.json",
            {"runs": len(rows), "identical": len(duplicates), "release": False},
        )


if __name__ == "__main__":
    main()
