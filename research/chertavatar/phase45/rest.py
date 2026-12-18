"""Step-local signed contrast in the projected text field, once all PCM is quiet."""

import numpy as np

# Signed interpolation *toward* the speech key/value output.
POLICIES = {
    "plain": (0.0, 0.0),
    "rest25": (-0.25, -0.25),
    "rest50": (-0.50, -0.50),
    "rest75": (-0.75, -0.75),
    "restearly": (-0.50, 0.0),
    "restlate": (0.0, -0.50),
    "reverse": (0.50, 0.50),
    "displace": (-0.50, -0.50),
}


def gate(policy, packet, profile):
    if (
        packet.shape != (23, 1920)
        or packet.dtype != np.int16
        or profile not in ("quiet", "onset", "speaking")
    ):
        raise ValueError("Invalid cue request")
    before, after = POLICIES[policy]
    weights = np.zeros((4, 2), dtype=np.float32)
    if profile == "quiet" and not np.any(np.abs(packet.astype(np.int32)) > 2):
        weights[:2] = before
        weights[2:] = after
    return ("aboveCue" if policy == "displace" else "mouthCue"), weights


def blend(a, b, mask):
    import torch

    return torch.where(mask != 0, torch.lerp(a.float(), b.float(), mask).to(a.dtype), a)


def reader(device):
    from phase3.interval_cues import section, SPATIAL
    from .route import LocalRead

    class Rest(LocalRead):
        comparison = "speaking"

        def __init__(self, device):
            super().__init__(device, 4)
            self.changes = []

        def action(self, policy, packet, profile):
            zone, w = gate(policy, packet, profile)
            self.changes.append(
                dict(
                    policy=policy,
                    profile=profile,
                    peak=int(np.abs(packet.astype(np.int32)).max()),
                    signed=float(w.sum()),
                )
            )
            return zone, w

        def wrap(self, original, aux_k, aux_v):
            def read(q, k, v, heads, mask=None):
                if (
                    mask is not None
                    or q.shape[0] != 1
                    or k.shape != aux_k.shape
                    or v.shape != aux_v.shape
                ):
                    raise ValueError("Invalid signed read")
                base = original(q, k, v, heads, mask)
                pick = section(q.size(1))
                speech = original(q[:, pick], aux_k, aux_v, heads, None)
                old = base[:, pick].reshape(1, 2, SPATIAL, -1)
                change = blend(old, speech.reshape_as(old), self.mask)
                base[:, pick].copy_(change.flatten(1, 2))
                return base

            return read

    return Rest(device)
