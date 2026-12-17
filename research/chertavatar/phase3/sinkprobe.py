"""Small no-op calibration on real attention queries. No speed claims."""

import fixed as f
import history
import torch
from inputs import cases
from phase1_sweep import pcm, shifted
from research.chertavatar.phase2.windows import WindowRenderer

from .rephase import BLOCK, FRAME, OFFSET, Bands, change, choose


def watcher(passes, bands, sample):
    def watch(fn, n, index):
        if index % 4:
            return fn

        def observe(q, k, v, heads, mask=None):
            result = fn(q, k, v, heads, mask)
            # Prefix fill has queries for all three blocks.
            # Only probe the subsequent reads from the cache.
            if q.size(1) == 3 * BLOCK:
                return result
            layer = index // 4
            call = next(s for s in passes if len(s) == layer)
            if (
                mask is not None
                or heads != bands.heads
                or q.size(1) not in (BLOCK, BLOCK // 2)
            ):
                raise ValueError("Unknown attention mask, head or timing")
            with torch.autocast(device_type="cuda", enabled=False):
                call.append(change(q.index_select(1, sample), k, bands))
            return result

        return observe

    return watch


@torch.inference_mode()
def main():
    b = f.start()
    model = b.modules.transformer.velocity_model
    bands = Bands.layout(model, b.device)
    if next(iter(history.MAP)) != "vv":
        raise ValueError("Unexpected video path")
    # A regular 4 x 4 spatial sample per committed latent. Two latents
    # per 16-tick half, never score the padded last two in the front.
    sample = torch.tensor(
        [
            i * FRAME + y * 16 + x
            for i in (0, 1)
            for y in (1, 4, 7, 10)
            for x in (1, 5, 9, 13)
        ],
        device=b.device,
    )
    records = []
    responses = []
    with f.sampler(b, 2):
        for d in cases()[:2]:
            d = shifted(d, 0)
            f.fresh(b, d["who"], d["seed"])
            renderer = WindowRenderer(b)
            x = pcm(d)
            subject = []
            for block in range(3):
                passes = [[] for _ in range(3)]

                with history.install(model, watcher(passes, bands, sample)):
                    for t in (block * 32, block * 32 + 16):
                        renderer.render(
                            x[t * f.FS : (t + 23) * f.FS].copy(), 1, "speaking"
                        )
                if [len(k) for k in passes] != [48, 48, 48]:
                    raise ValueError("Not all reads were measured")
                for i, points in enumerate(passes):
                    values = torch.stack([a for a, _ in points]).mean(0).cpu()
                    response = torch.stack([r for _, r in points]).mean(0).cpu()
                    subject.append(response)
                    records.append(
                        {
                            "key": d["key"],
                            "tick": 32 * block,
                            "pass_id": i,
                            "base": values.tolist(),
                            "shift": response.tolist(),
                        }
                    )
                print(d["key"], block, f.check_temp(), flush=True)
            responses.append(torch.stack(subject).mean(0))
    response = torch.stack(responses)
    keep = choose(response[:, 0])
    f.write(
        "bands.json",
        {
            "index": bands.index.tolist(),
            "rate": bands.frequencies.tolist(),
            "selected": bands.index.cpu()[keep].tolist(),
            "delta": OFFSET,
            "heads": bands.heads,
            "width": bands.width,
        },
    )
    for r in records:
        f.append("response.jsonl", r)
    f.write("complete.json", {"rows": len(records)})
    print("selected", int(keep.sum()), "of", len(keep))


if __name__ == "__main__":
    main()
