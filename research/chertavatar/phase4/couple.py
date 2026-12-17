"""Private sampler intervention for the independent size comparison.

Record the 512 source after reference conditioning. Each current group
is visited twice after warm-up because the checkpoint rewinds the stream.
The first draw includes one clean portrait code which is never recorded.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import cosine
from .combined import Wide


@contextmanager
def intercept(width, begin, storage, plan):
    import history

    original = history.worker.noise_video_state
    cells = width // 32 * (3 * width // 128)
    observed = []

    def replace(*args, **kw):
        state, tools = original(*args, **kw)
        i = begin + (len(observed) if begin == 0 else len(observed) // 2)
        n = 3 if i == 0 else 4
        shape = (1, min(i + 1, 3) * 4 * cells, cosine.CHANNELS)
        if (
            state.latent.shape != shape
            or bool(kw["conditionings"]) != (i == 0)
            or kw.get("initial_latent") is not None
            or kw.get("noise_scale", 1) != 1
            or i >= 8
        ):
            raise ValueError("Unqualified noise or history size")
        # The remaining prefix will be overwritten by committed history.
        part = state.latent[:, -n * cells :]
        if plan is not None:
            part.copy_(plan[i, -n:].reshape_as(part))
        if plan is not None or width == 512:
            observed.append(
                (i, part.clone(), state.denoise_mask[:, -n * cells :].clone())
            )
        else:
            observed.append((i, None, None))
        return state, tools

    with patch.object(history.worker, "noise_video_state", replace):
        yield
    expected = list(range(3)) if not begin else np.repeat(np.arange(3, 8), 2).tolist()
    if [v[0] for v in observed] != expected:
        raise ValueError("Unexpected number of sampler calls")
    # Verification does not synchronize the hot path.
    if plan is not None or width == 512:
        for i, x, m in observed:
            n = 3 if not i else 4
            if m.shape[1] != n * cells or not m.eq(1).all():
                raise ValueError("A selected noise token was conditioned")
            arr = x.reshape(n, 3 * width // 128, width // 32, cosine.CHANNELS)
            if plan is None:
                if i in storage and not arr.equal(storage[i]):
                    raise ValueError("The checkpoint redraw changed")
                storage[i] = arr
            elif not plan[i, -n:].equal(arr):
                raise ValueError("The imposed draw was not consumed")


class Paired(Wide):
    def __init__(self, width):
        super().__init__(False, width)
        self.methods = ("layout",) if width == 512 else cosine.PAIR
        self.banks = {}
        self.applied = set()

    def preload(self, b, d, arm, h, anchor):
        import fixed as f
        import torch

        from phase3.appearance import Calibrate

        plan = None
        storage = {}
        if arm != "layout":
            path = f.ROOT.parent / "lift512" / (d["key"] + ".npy")
            low = np.load(path, allow_pickle=False)
            rev = arm == "rotated"
            lifted, high = cosine.expand(low, d["seed"], self.width, rotated=rev)
            plan = torch.as_tensor(lifted, dtype=b.dtype, device=b.device).contiguous()
            lo, hi = cosine.error(plan.float().cpu().numpy(), low, high, rotated=rev)
            if max(lo, hi) >= 0.004:
                raise ValueError("Excess coefficient leakage after casting")
            f.append(
                "basis.jsonl",
                {
                    "key": d["key"],
                    "method": arm,
                    "low": lo,
                    "high": hi,
                    "source": f.hasharr(low),
                    "residual": f.hasharr(high),
                    "input_hash": f.hasharr(plan),
                },
            )
        if plan is not None or self.width == 512:
            # Repeat all three silent chunks, before both scored halves. No
            # frame from the target video supplies a future motion condition.
            calib = Calibrate()
            with (
                b.modules.video_decoder.conv_norm_out.register_forward_hook(
                    calib.observe
                ),
                intercept(self.width, 0, storage, plan),
            ):
                h = f.fresh(b, d["who"], d["seed"])
            if calib.anchor is None:
                raise RuntimeError("Missing picture calibration")
            anchor = calib.anchor
        return h, b.reference, anchor, storage, plan

    @contextmanager
    def paired(self, b, d, arm, h, anchor):
        import fixed as f

        key = d["key"], arm
        if key not in self.banks:
            self.banks[key] = self.preload(b, d, arm, h, anchor)
        h, b.reference, anchor, storage, plan = self.banks[key]
        with intercept(self.width, 3, storage, plan):
            yield h, anchor
        if self.width == 512:
            fields = np.zeros((8, 4, *cosine.SMALL, cosine.CHANNELS), np.float32)
            for i in range(8):
                data = storage[i].float().cpu().numpy()
                fields[i, -len(data) :] = data
            if not np.isfinite(fields).all() or abs(fields[1:].std() - 1) > 0.02:
                raise ValueError("Invalid standard noise")
            np.save(f.ROOT / (d["key"] + ".npy"), fields, allow_pickle=False)
            f.append(
                "basis.jsonl",
                {"key": d["key"], "method": arm, "source": f.hasharr(fields)},
            )
        stamp = (*key, d["shift"])
        if stamp in self.applied:
            raise ValueError("Repeated input")
        self.applied.add(stamp)

    def verify(self):
        count = 8 * len(self.methods) * (1 if self.width == 512 else len(cosine.SHIFTS))
        if len(self.applied) != count:
            raise ValueError("Missing noise interventions")
        return {**super().verify(), "checked": count}
