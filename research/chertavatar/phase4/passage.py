"""Cross the motion and decoding paths at a genuine speech restart.

Both histories must already exist. Nothing here can replace an on-line
checkpoint. Keep the two extra images out of the continuation.
"""

import json
import time
from dataclasses import replace
from unittest.mock import patch

import numpy as np

BLOCKS = (3, 13, 18, 23)
SOURCE = {"flowmain": "quiet10", "flowagain": "restseed"}
KEYS = ("noise", "latent", "sound", "sha")


def validate(a, b):
    import fixed as f
    import torch

    x, y = a.state, b.state
    if not (
        a.session is b.session
        and all(
            not len(p.pcm)
            and p.cache is None
            and not p.kv
            and p.latents is None
            and p.decoder_context is not None
            for p in (a, b)
        )
        and x[:2] == y[:2]
        and torch.equal(x[2], y[2])
        and np.array_equal(x[3], y[3])
        and f.exact(x[4], y[4])
        and torch.equal(x[5][1], y[5][1])
        and x[6] == y[6]
    ):
        raise ValueError("Not a matched history")
    return not torch.equal(x[5][0], y[5][0])


def exchange(z, current, alternate):
    import torch

    if (
        z.shape[2] != 8
        or alternate.shape != current.shape
        or not torch.equal(z[:, :, :4], current)
    ):
        raise ValueError("Expected a four-code video prefix")
    return torch.cat((alternate, z[:, :, 4:]), dim=2)


def crossed(renderer, parents, name, pcm, block):
    """Use one history to generate the two new codes, the other to decode."""
    import fixed as f

    from phase3.rollout import packet

    other = "level" if name == "fixed" else "fixed"
    a, b = parents[name], parents[other]
    renderer.restore(replace(a, decoder_context=b.decoder_context))
    original = renderer.decode_window
    seen = []

    def switch(decoder, z, first, stop, *args, **kwargs):
        if (first, stop) != (0, 16):
            raise ValueError("Expected a fresh spoken half")
        seen.append(True)
        hybrid = exchange(z, a.state[5][0], b.state[5][0])
        return original(decoder, hybrid, first, stop, *args, **kwargs)

    renderer.engine.interval_cue.arm(None, None)
    with patch.object(renderer, "decode_window", switch):
        rgb, _ = packet(renderer, pcm, 32 * block, "cue")
    if seen != [True] or rgb.shape != (16, 384, 512, 3):
        raise ValueError("Expected exactly one decoder read")
    mark = tuple(f.hasharr(t) for t in renderer.cursor.latents)
    return rgb, mark


def aperture(locate, frames):
    found = [locate(row) for row in frames[2:16]]
    return [None if v is None else v[-1] for v in found]


class Probe:
    def __init__(self, job, locate, x):
        import fixed as f

        root = f.ROOT.parent / job
        self.pcm, self.locate = x, locate
        with (root / "blocks.jsonl").open() as stream:
            self.records = {
                (r["portrait"], r["i"], r["method"]): r
                for r in map(json.loads, stream)
                if r["method"] in ("fixed", "level")
            }
        if (
            len(self.records) != 480
            or f.hasharr(x) != json.loads((root / "protocol.json").read_text())["pcm"]
        ):
            raise ValueError("Missing controls")

    def observe(self, who, block, reader, parents, execute):
        import fixed as f

        # Render the two materialized histories on their usual paths first.
        # Neither parent pointer can be moved until both swaps are finished.
        arrived, trace, hashes = {}, {}, {}
        key = block in BLOCKS
        for mode in ("fixed", "level"):
            started = time.monotonic()
            rgb, row = execute(block, mode)
            target = self.records[who, block, mode]
            if any(row[k] != target[k] for k in KEYS):
                raise ValueError(f"Trajectory did not repeat at {who}/{block}/{mode}")
            arrived[mode] = reader.cursor
            if key:
                trace[mode] = aperture(self.locate, rgb)
                v, a = reader.cursor.state[5]
                hashes[mode] = (f.hasharr(v[:, :, :2]), f.hasharr(a[:, :, :16]))
            time.sleep(max(0, 1.10 - (time.monotonic() - started)))
        if key:
            changed = validate(parents["fixed"], parents["level"])
            for mode, label in (("fixed", "decode"), ("level", "generate")):
                started = time.monotonic()
                rgb, marks = crossed(reader, parents, mode, self.pcm, block)
                if marks != hashes[mode]:
                    raise ValueError("The decoder altered a denoiser output")
                trace[label] = aperture(self.locate, rgb)
                time.sleep(max(0, 0.63 - (time.monotonic() - started)))
            f.append(
                "origins.jsonl",
                {"key": who, "tick": block * 32 + 2, "changed": changed, **trace},
            )
        parents.update(arrived)
