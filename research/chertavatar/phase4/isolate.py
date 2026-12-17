"""Remove the decoder corrections one at a time. Longer input is an offline control only."""

from collections import Counter
from weakref import ref

METHODS = ("joint", "noExposure", "noAnchor", "overlap", "noOutput", "fullInput")
RAW = ("noOutput", "fullInput")


def configure_output(renderer, method):
    if (
        method not in METHODS
        or renderer.appearance is None
        or renderer.exposure is None
        or renderer.weights is None
    ):
        raise ValueError("Expected joint renderer and known removal")
    if method in ("noExposure", "overlap", *RAW):
        renderer.exposure = None
    if method in ("noAnchor", "overlap", *RAW):
        renderer.appearance = None
    if method in RAW:
        renderer.weights = None


class Isolate:
    methods = METHODS
    natural = True

    def __init__(self):
        self.calls = Counter()

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"oracle": "fullInput"}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        configure_output(runner, arm)
        self.set_lookahead(runner, arm, 23 if arm == "fullInput" else 7)

    def set_lookahead(self, runner, arm, front):
        if not 7 <= front <= 23 or runner.look != 7 or runner.step != 16:
            raise ValueError("Expected 16+7 renderer and actual available speech")
        original = runner.render.__func__
        get_runner = ref(runner)
        runner.look = front

        def call(pcm, *args, **kwargs):
            runner = get_runner()
            left = len(runner.cursor.pcm)
            expected = 7 if left else front
            if (
                left not in (0, 16 * 1920)
                or runner.look != expected
                or pcm.shape != ((16 + expected) * 1920,)
            ):
                raise ValueError("Unexpected context at half boundary")
            self.calls[arm, expected] += 1
            result = original(runner, pcm, *args, **kwargs)
            runner.look = 7 if len(runner.cursor.pcm) else front
            return result

        runner.render = call

    def verify(self):
        return {k: {str(n): self.calls[k, n] for n in (7, 23)} for k in self.methods}


EXTRA = {
    "joint": 0,
    "oneMore": 1,
    "twoMore": 2,
    "fourMore": 4,
    "sixMore": 6,
    "eightMore": 8,
}


class RealTail(Isolate):
    """Only change the front request's last observed real sample."""

    methods = tuple(EXTRA)

    def load(self, data, who):
        return {"extra_ticks": EXTRA}

    def configure(self, runner, arm):
        configure_output(runner, "joint")
        self.set_lookahead(runner, arm, 7 + EXTRA[arm])

    def verify(self):
        return {k: {str(n): self.calls[k, n] for n in {7, 7 + EXTRA[k]}} for k in EXTRA}
