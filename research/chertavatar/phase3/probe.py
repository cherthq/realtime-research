"""Measure which history projections actually agree before reusing any.

Use fresh sessions and an identical noise draw. Measure the effect on the
visible prefix of withholding provisional latents from the video decoder.
"""

from contextlib import contextmanager
from unittest.mock import patch

import fixed as f
import history
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm, shifted
from research.chertavatar.phase2.windows import WindowRenderer


@contextmanager
def measure(b, record):
    model = b.modules.transformer.velocity_model
    decode = history.worker.decode_video
    seen = {}
    comparisons = []

    def inspect(fn, n, i):
        def attention(q, k, v, heads, mask=None):
            # Installed outside window_attention, so this sees the actual K/V
            # after its insertion of the committed prefix.
            h = 2 * n
            path = tuple(history.MAP)[i % len(history.MAP)]
            step = seen.get(i, [0])[0]
            cur = (k[:, :h], v[:, :h])
            if not step:
                seen[i] = [1, tuple(x.clone() for x in cur)]
            else:
                ref = seen[i][1]
                comparisons.append(
                    (
                        i // 4,
                        path,
                        step,
                        torch.stack([(a - b).abs().amax() for a, b in zip(ref, cur)]),
                    )
                )
                seen[i][0] += 1
            return fn(q, k, v, heads, mask)

        return attention

    def frames(z, decoder, **kwargs):
        got = torch.cat(list(decode(z, decoder, **kwargs)))
        if "decoder" not in record:
            assert (
                z.size(2) == 8 and len(got) == 57 and not decoder.timestep_conditioning
            )
            small = torch.cat(list(decode(z[:, :, :6].contiguous(), decoder, **kwargs)))
            mirror = z.clone()
            mirror[:, :, 6:] = z[:, :, 5:6]
            changed = torch.cat(list(decode(mirror, decoder, **kwargs)))
            record["decoder"] = {
                "causal": decoder.causal,
                "upsample": [
                    list(block.stride)
                    if hasattr(block, "stride")
                    else len(block.res_blocks)
                    for block in decoder.up_blocks
                ],
                "norm": type(decoder.conv_norm_out).__name__,
                "short_mae_by_frame": (small[25:41].float() - got[25:41])
                .abs()
                .mean((1, 2, 3))
                .tolist(),
                "repeat_mae_by_frame": (changed[25:41].float() - got[25:41])
                .abs()
                .mean((1, 2, 3))
                .tolist(),
            }
        yield got

    with (
        history.install(model, inspect),
        patch.object(history.worker, "decode_video", frames),
    ):
        yield
    m = torch.stack([d for _, _, _, d in comparisons]).float().cpu().numpy()
    assert len(comparisons) == 48 * 4 * 3
    record["history"] = {}
    for p in history.MAP:
        by_pass = {}
        for step in (1, 2, 3):
            err = m[[path == p and j == step for _, path, j, _ in comparisons]]
            by_pass[str(step)] = {
                "layers_equal": int(np.all(err == 0, axis=1).sum()),
                "max_error": err.max(axis=0).tolist(),
            }
        record["history"][p] = by_pass


@torch.inference_mode()
def main():
    b = f.start()
    rows = cases()
    with f.sampler(b, 2):
        for idx in [0, 1]:
            d = shifted(rows[idx], 0)
            f.fresh(b, d["who"], d["seed"])
            win = WindowRenderer(b)
            x = pcm(d)
            for i in range(3):
                record = {"case": d["key"], "tick": i * 32}
                with measure(b, record):
                    for t in (32 * i, 32 * i + 16):
                        win.render(x[t * f.FS : (t + 23) * f.FS].copy(), 1, "speaking")
                f.append("probe.jsonl", record)
                print(d["key"], i, record["history"] if i == 0 else "", f.check_temp())
    f.write("complete.json", {"pairs": 6})


if __name__ == "__main__":
    main()
