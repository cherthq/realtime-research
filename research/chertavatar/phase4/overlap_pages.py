"""Stage at most one read-only host checkpoint during live audio ingress.

A prediction can only start a copy, never a speech render or a publish.
The first ordinary packet still has to pass the unchanged 16+7 planner.
"""

import time
from typing import ClassVar


def choose(positions, issued, published, have):
    """Predict a reachable *existing* interior while collecting the reply.

    Inputs on the model clock in frames. Do not compete with a complete
    request. Require at least three ticks before the ordinary dispatch and
    allow 400 ms for rendering and sending the continuation.
    """
    if not 0 < have <= 20:
        return
    needed = published + 23 - have + 10
    return next(
        (
            p
            for p in positions
            if 41 <= p < issued and p <= 169 and (p - 41) % 32 == 0 and p >= needed
        ),
        None,
    )


def issue(pager, page):
    """Executed on the renderer thread. Its following render cannot race."""
    import torch

    with torch.inference_mode():
        start = time.monotonic()
        pager.stage(page)
        torch.cuda.current_stream().synchronize()
        return start, time.monotonic()


def tune(table, runner, preload):
    from .prefix import FS

    pager = table.engine.workspace
    pager.clear()
    prior = runner._plan
    observe = runner.service_sample
    issued = 0
    ticket = None
    predicted = -1
    first = True
    requested = 0.0
    ready = None
    copies, hits = pager.loads, pager.prefetched

    def plan():
        nonlocal ticket, predicted, requested, ready
        value = prior()
        if not first:
            return value
        if value and value[1]:
            ready = time.monotonic()
        buffer = runner.worker.buffer
        if (
            not preload
            or value is not None
            or ticket is not None
            or not issued
            or buffer.position
            or not buffer.receiving
        ):
            return value
        tick = choose(
            [e.position // FS for e in runner._edges()],
            issued,
            runner.published / FS,
            len(buffer.samples) / FS,
        )
        if tick is not None:
            page = table.data[(tick - 16) * FS].poses[0].cache
            predicted = tick
            requested = time.monotonic()
            ticket = runner.worker.render.submit(issue, pager, page)
        return value

    def consume(parts, seconds):
        from .encoded import Cached

        nonlocal issued, first
        result = observe(parts, seconds)
        audio = parts[0].audio
        if isinstance(parts[0], Cached):
            issued = audio.sample_start // FS + sum(len(x.frames) for x in parts)
        elif first:
            first = False
            start = finish = requested
            if ticket is not None:
                if not ticket.done():
                    raise RuntimeError("Concurrent owner")
                start, finish = ticket.result()
            ontime = ready if ready is not None else time.monotonic() - seconds
            runner._log(
                "page_request",
                predicted=predicted,
                actual=audio.sample_start // FS,
                speech=ready is not None,
                ms=seconds * 1000,
                transfer=1000 * (finish - start),
                queue_ms=1000 * (start - requested),
                lead=1000 * (ontime - finish) if ticket is not None else 0.0,
                copies=pager.loads - copies,
                hits=pager.prefetched - hits,
            )
        return result

    runner._plan = plan
    runner.service_sample = consume


def main():
    import sys
    from functools import partial

    import fixed as f

    from . import prefix_pace as source
    from .first_call import usage
    from .midpoints import allocate, offload
    from .paging import install

    compare = "--lookup" in sys.argv
    if compare:
        sys.argv.remove("--lookup")

    class Trial(source.Trial):
        policies: ClassVar = (
            {"ahead7": "joint7", "sealed7": "joint7"}
            if compare
            else {"demand7": "joint7", "ahead7": "joint7"}
        )

        def build(self, b):
            configs = super().build(b)
            if compare:
                key = "sealed7"
                configs[key] = (configs[key][0], partial(self.opening.bind, lazy=True))
            return configs

        def prime(self, b, engine):
            hot = super().prime(b, engine)
            self.pager = install(engine)
            bank = offload(hot)
            live = usage(hot)["resident"]
            kept = usage(bank)["resident"]
            before = allocate()
            del hot
            freed = before - allocate()
            if freed < 0.98 * (live - kept):
                raise RuntimeError("Retained the device cache")
            f.write("offload.json", {"resident": live, "kept": kept, "freed": freed})
            if compare:
                from .sealed import seal

                return seal(bank)
            return bank

        def tune(self, label, runner):
            self.pager.clear()
            super().tune(label, runner)
            if label in self.policies:
                tune(self.opening, runner, label in ("ahead7", "sealed7"))

    source.main(Trial)


if __name__ == "__main__":
    main()
