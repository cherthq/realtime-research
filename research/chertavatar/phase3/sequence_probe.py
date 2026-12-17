"""Does encoding an unchanged image over time differ from copying its code?

The targets here are stationary. Good still reconstruction provides no
evidence by itself about motion transfer or generated portrait fidelity.
"""

import time

import torch
from inputs import digest
from ltx_pipelines.utils.media_io import load_image_conditioning
from ltx_pipelines.utils.model_ledger import ModelLedger

from .surface_probe import evaluate

PORTRAITS = ("call02", "call07", "call03", "call04")


def metric(x, base):
    a, b = x.float().flatten(3), base.float().flatten(3)
    distance = torch.linalg.vector_norm(a - b, dim=(1, 3))
    norm = torch.linalg.vector_norm(b, dim=(1, 3))
    return (distance / norm).flatten().tolist()


@torch.inference_mode()
def main():
    if torch.cuda.is_available():
        raise ValueError("Use the CPU probe")
    from fixed import RELEASE, REPO, WEIGHTS, append, write

    if digest(WEIGHTS) != RELEASE:
        raise ValueError("Wrong VAE")
    dev = torch.device("cpu")
    factory = ModelLedger(
        dtype=torch.bfloat16, device=dev, checkpoint_path=str(WEIGHTS)
    )
    encoder, decoder = factory.video_encoder(), factory.video_decoder()
    n = 0
    for who in PORTRAITS:
        t = time.monotonic()
        path = REPO / "realtime/demo-avatars" / (who + ".png")
        x = load_image_conditioning(str(path), 384, 512, torch.bfloat16, dev, crf=0)
        y = x.repeat(1, 1, 25, 1, 1)
        base = encoder(x).repeat(1, 1, 4, 1, 1)
        sequence = encoder(y)
        if sequence.shape != base.shape or sequence.shape[2] != 4:
            raise ValueError("Unexpected temporal encoder")
        average = (
            sequence.float()
            .mean(2, keepdim=True)
            .to(base.dtype)
            .expand_as(base)
            .contiguous()
        )
        replay = decoder(base)
        for label, z in [("repeat", base), ("sequence", sequence), ("mean", average)]:
            frame = replay if label == "repeat" else decoder(z)
            if frame.shape != y.shape:
                raise ValueError("Temporal readout differs from target")
            stats = evaluate(frame, y, replay)
            distance = metric(z, base)
            append(
                "scores.jsonl",
                dict(
                    key=who,
                    method=label,
                    **stats,
                    **{f"d{i}": d for i, d in enumerate(distance)},
                ),
            )
            n += 1
            print(who, label, n, round(time.monotonic() - t, 1), flush=True)
    write("complete.json", {"n": n, "release": False, "weights": RELEASE, "frames": 25})


if __name__ == "__main__":
    main()
