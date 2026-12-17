"""Compare H.264 packet starts at identical positions in the same stored RGB."""

import hashlib
import json

import av
import numpy as np
from PIL import Image
from video_codec import encode, encode_pair


def changes(images):
    prev = None
    values = []
    for rgb in images:
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.int16)
        values.append(float(np.abs(gray - prev).mean()) if prev is not None else 0.0)
        prev = gray
    return np.asarray(values)


def decoded(part):
    """Use a fresh decoder to enforce independent playback of every packet."""
    codec = av.CodecContext.create("h264", "r")
    codec.thread_count = 1
    cursor = 0
    while cursor < len(part):
        size = int.from_bytes(part[cursor : cursor + 4], "big")
        cursor += 4
        if not 0 < size <= len(part) - cursor:
            raise ValueError("Invalid encoded frame")
        packet = av.Packet(part[cursor : cursor + size])
        for result in codec.decode(packet):
            yield result.to_ndarray(format="rgb24")
        cursor += size
    for result in codec.decode(None):
        yield result.to_ndarray(format="rgb24")


def study(frames, offset):
    """The original clip is a crop. Align every codec reset to model time."""
    motion = {"raw": changes(frames)}
    bits = {}
    checked = 0
    for name, size in (("short", 16), ("native", 32), ("single", None)):
        starts = [0]
        if size:
            starts.extend(i for i in range(1, len(frames)) if (i + offset) % size == 0)
        encoded = [
            encode(frames[i:j], True)
            for i, j in zip(starts, starts[1:] + [len(frames)], strict=True)
        ]
        bits[name + "_bytes"] = sum(map(len, encoded))
        if size == 32:
            for i, group in zip(starts, encoded, strict=True):
                tick = offset + i
                if tick % 32 or i + 32 > len(frames):
                    continue
                head, tail = frames[i : i + 16], frames[i + 16 : i + 32]
                front, state = encode_pair(head, tick, None)
                # Simulate a suffix that was encoded but lost a race with
                # replacement. Both viable alternatives must still decode
                # exactly like one continuous encode of their own pixels.
                abandoned, _ = encode_pair(head, tick + 16, state)
                replacement, _ = encode_pair(tail, tick + 16, state)
                if front + abandoned != encode(np.vstack([head, head]), True):
                    raise ValueError("First pair did not preserve encoder state")
                if front + replacement != group:
                    raise ValueError("Encoded suffix depends on a discarded branch")
                checked += 1
        motion[name] = changes(f for group in encoded for f in decoded(group))
        if len(motion[name]) != len(frames):
            raise ValueError("Codec changed the frame count")
    for i in range(7, len(frames) - 6):
        if (offset + i) % 16:
            continue
        metrics = {}
        for codec, delta in motion.items():
            neighbors = np.concatenate([delta[i - 6 : i], delta[i + 1 : i + 7]])
            metrics[codec] = delta[i]
            metrics[codec + "_ratio"] = delta[i] / max(
                0.01, float(np.median(neighbors))
            )
        yield {"tick": i + offset, "pair_checks": checked, **bits, **metrics}


def main():
    from inputs import ROOT

    folder = ROOT.parent / "matched"
    clips = [
        json.loads(line) for line in (folder / "clips.jsonl").read_text().splitlines()
    ]
    if len(clips) != json.loads((folder / "complete.json").read_text())["clips"]:
        raise ValueError("Incomplete matched job")
    count = 0
    with (ROOT / "codec.jsonl").open("x") as dst:
        for r in clips:
            if r["method"] not in {"two", "16+7"}:
                continue
            frames = np.load(
                folder / (r["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            if hashlib.sha256(frames).hexdigest() != r["digest"]:
                raise ValueError("Input changed after generation")
            labels = {k: r[k] for k in ("key", "shift", "method", "stress")}
            for measurements in study(frames, r["offset"]):
                print(json.dumps({**labels, **measurements}, allow_nan=False), file=dst)
                count += 1
            print(count, labels, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"boundaries": count, "av": av.__version__})
    )


if __name__ == "__main__":
    main()
