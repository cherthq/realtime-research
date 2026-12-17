"""Read the same local listening condition across repeated speech and long holds."""

from collections import Counter

MODES = ("fixed", "tailRamp", "hold28", "above28")


def prime(b, engine):
    from phase3.lip_attention import LipAudio

    from .depth import depth_type

    LipAudio(b).check_layout(b)
    cue = depth_type()(b.device)
    cue.applied = Counter()
    cue.trace = Counter()
    engine.interval_cue = cue
    engine.prime(b, reclaim=True)
    if tuple(sorted(cue.encountered)) != tuple(cue.layers):
        raise ValueError("Missing captured layer group")


class Repeat:
    def __init__(self, engine, portrait):
        from phase3.lip_attention import location

        self.cue = engine.interval_cue
        self.region = location(portrait)
        m = self.cue.materialize(self.region)
        self.maps = {
            key: (m if key != "above28" else {**m, "mouthCue": m["aboveCue"]})
            for key in MODES
        }
        self.count = Counter()
        self.apply = Counter()

    def render(self, renderer, method, name, observed, *args, **kwargs):
        c = self.cue
        if (
            c.treatment is not None
            or c.length is not None
            or c.pending_name is not None
        ):
            raise RuntimeError("Unconsumed decision in a long rollout")
        c.regions = self.maps[name]
        before = sum(c.applied.values())
        try:
            c.prepare("joint" if name == "fixed" else name, observed.reshape(23, 1920))
            res = method(observed, *args, **kwargs)
            if c.pending_name is not None or c.length is not None:
                raise ValueError("No prompt was selected")
            self.count[name] += 1
            self.apply[name] += sum(c.applied.values()) - before
            return res
        finally:
            c.active = c.treatment = c.length = c.pending_name = None
            c.pending = (0, 0.0)

    def record(self, person, n):
        import fixed as f

        if self.count != dict.fromkeys(MODES, (n + 1) * 2) or self.apply["fixed"] != 0:
            raise ValueError(
                "Wrong number of cue decisions or unexpected baseline edit"
            )
        f.append(
            "repeated.jsonl",
            {
                "portrait": person,
                "region": list(self.region),
                "counts": dict(self.count),
                "weights": dict(self.apply),
            },
        )
