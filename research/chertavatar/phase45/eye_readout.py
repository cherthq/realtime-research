"""Recover the last frame-rate decoder features from the exact 16-tick renderer."""

import argparse
import json
import time

import numpy as np

from .sequence import signal


def bounds(box, h, w):
    x, y, span = box
    if w * 3 != h * 4 or not 10 < span < 280:
        raise ValueError("Unexpected eye coordinate system")

    def crop(mid, margin, scale):
        low = int(np.floor((mid - margin) * scale / 512))
        high = int(np.ceil((mid + margin) * scale / 512))
        return slice(max(0, low), high)

    return crop(y, 0.32 * span, w), crop(x, 0.83 * span, w)


def checked_box(eyes, lips):
    x, y, span = eyes
    mx, my, _ = lips
    if not (
        0 < y < my < 384
        and 0 < x < 512
        and 10 < span < 280
        and abs(mx - x) < span
        and my - y > 0.32 * span
    ):
        raise ValueError("Eye band must be above and separate from mouth center")
    return tuple(eyes)


class Observer:
    def __init__(self, box):
        self.box = box
        self.packet = []

    def capture(self, module, args, out):
        if out.ndim != 5 or out.shape[0] != 1 or out.shape[2] != 57:
            raise ValueError(("Unexpected feature layout", tuple(out.shape)))
        h, w = out.shape[-2:]
        y, x = bounds(self.box, h, w)
        start = 25 + 16 * (len(self.packet) % 2)
        self.packet.append(
            out[0, :, start : start + 16, y, x].transpose(0, 1).float().cpu().numpy()
        )


def main():
    import fixed as f
    import torch
    from phase3 import thermal
    from phase3.lip_attention import location as lip_region
    from .profiles import eye_region
    from phase4.deferred import install
    from .baseline import pose, engine, solver, digest, measure

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--method", default="fast")
    p.add_argument("--portraits", default="call02,call07")
    p.add_argument("--cool", type=float, default=0.25)
    p.add_argument(
        "--mouth",
        action="store_true",
        help="Recover the exact archived lip-band diagnostic",
    )
    a = p.parse_args()
    src = f.ROOT.parent / a.source
    cfg = json.loads((src / "protocol.json").read_text())
    x = signal(cfg["blocks"], cfg.get("mixed", False))
    ref = {
        (r["portrait"], r["i"]): r
        for r in map(json.loads, (src / "blocks.jsonl").read_text().splitlines())
        if r["method"] == a.method
    }
    if (
        not (src / "complete.json").is_file()
        or cfg["steps"] != 4
        or cfg["pcm"] != f.hasharr(x)
    ):
        raise ValueError("Missing control")
    b = f.start()
    total = 0
    boxes = {}
    with torch.inference_mode(), solver(b, 4):
        pose(b, "call02", cfg["seed"])
        g = engine(b, serial=True)
        install(g)
        thermal0 = thermal.sample()
        for who in a.portraits.split(","):
            seed = cfg["seed"] + int(who[-2:]) - 1
            state, _, _ = pose(b, who, seed)
            spots = lip_region(who)
            boxes[who] = spots if a.mouth else checked_box(eye_region(who), spots)
            observer = Observer(boxes[who])
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                observer.capture
            ):
                for i in range(cfg["blocks"]):
                    state, y, _ = measure(b, state, x, i * 32, "fast", g)
                    if len(observer.packet) != 2:
                        raise ValueError(
                            ("Missing feature packet", len(observer.packet))
                        )
                    if (
                        digest(state) != ref[who, i]["state"]
                        or f.hasharr(y) != ref[who, i]["sha"]
                    ):
                        raise ValueError(("Non-identical observer", who, i))
                    features = np.concatenate(observer.packet).astype(np.float16)
                    observer.packet.clear()
                    np.save(f.ROOT / f"{who}-{i}.npy", features, allow_pickle=False)
                    f.append(
                        "packets.jsonl",
                        dict(
                            key=who,
                            block=i,
                            shape=features.shape,
                            sha=f.hasharr(features),
                        ),
                    )
                    total += 1
                    if i % 8 == 0:
                        print(who, i, features.shape)
                        thermal.verify(thermal0, thermal.sample())
                    time.sleep(a.cool)
        thermal.verify(thermal0, thermal.sample())
    f.write(
        "complete.json",
        dict(
            **vars(a),
            matched=total,
            blocks=cfg["blocks"],
            **{"lip_boxes" if a.mouth else "eye_boxes": boxes},
        ),
    )


if __name__ == "__main__":
    main()
