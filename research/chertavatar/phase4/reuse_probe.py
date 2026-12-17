"""Map cross-window error on a silent, per-portrait reference without training."""

import argparse
import time
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import pcm, shifted

from phase3 import thermal
from phase3.bench import render
from phase3.engine import VIDEO_TOKENS, Renderer
from phase3.graphs import streaming, streaming_options

from .reuse import Recorder, errors


def entries(snapshot, tap, key, block, condition):
    values = []
    ids = []
    for k, current in tap.read().items():
        result = errors(snapshot[k], current)
        values.append(torch.stack(list(result.values())))
        ids.append(k)
    stats = torch.stack(values).cpu().numpy()
    if not np.isfinite(stats).all():
        raise ValueError("Non-finite anchor")
    for (layer, module), metrics in zip(ids, stats, strict=True):
        yield dict(
            key=key,
            method=module,
            layer=layer,
            block=block,
            mode=condition,
            **dict(zip(result, map(float, metrics), strict=True)),
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    args = p.parse_args()
    data = cases()
    if args.cue_cache or not args.freeze_text:
        raise ValueError("Use only the immutable speaking cue")
    f.write(
        "protocol.json",
        dict(
            blocks=6,
            shift=0,
            **vars(args),
            sources={
                p.name: digest(p) for p in Path(__file__).parent.glob("reuse*.py")
            },
        ),
    )
    b = f.start()
    tap = Recorder(VIDEO_TOKENS)
    with f.sampler(b, 2):
        f.fresh(b, data[0]["who"], data[0]["seed"])
        engine = streaming(args)
        with tap.collect(b.modules.transformer.velocity_model):
            engine.prime(b)
        before = thermal.sample()
        n = 0
        for source in data:
            row = shifted(source, 0)
            h = f.fresh(b, row["who"], row["seed"])
            quiet = np.zeros(23 * f.FS, np.int16)
            r = Renderer(b, engine=engine)
            r.render(quiet, 2, "speaking")
            snapshot = {k: t.clone() for k, t in tap.read().items()}
            f.put(b, h)
            r = Renderer(b, engine=engine)
            r.render(quiet, 2, "speaking")
            for key, current in tap.read().items():
                if not torch.equal(snapshot[key], current):
                    raise ValueError(
                        "The control changed on a repeated identical input"
                    )
            f.put(b, h)
            r = Renderer(b, engine=engine)
            x = pcm(row)
            for tick in range(0, 192, 32):
                start = time.monotonic()
                render(b, r, x, tick, "speaking")
                loud = np.any(x[tick * f.FS : (tick + 23) * f.FS])
                mode = "sound" if loud else "silent"
                records = list(entries(snapshot, tap, row["key"], tick // 32, mode))
                render(b, r, x, tick + 16, "speaking")
                for item in records:
                    f.append("distances.jsonl", item)
                n += len(records)
                time.sleep(max(0, 1.28 - time.monotonic() + start))
            del snapshot
            print(row["key"], n, f.check_temp(), flush=True)
        f.write(
            "complete.json",
            dict(
                rows=n,
                thermal_us=thermal.verify(before, thermal.sample()),
                **engine.stats(),
            ),
        )


if __name__ == "__main__":
    main()
