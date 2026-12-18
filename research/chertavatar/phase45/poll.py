"""Observe actual dispatch and local playout. Do not advance the clock."""

import time

import fixed as f
import numpy as np
from research.chertavatar.phase2 import pace

from phase3 import thermal

from .paced import Four
from .sequence import FS


class Monitor(Four):
    def tune(self, name, runner):
        if name != "base7":
            raise ValueError("Use the reference playback policy")
        super().tune(name, runner)
        w = runner.worker
        seen, ready, polls = [], [], []
        request, deliver, progress = runner._request, w.deliver, w.progress

        def sample(parent, audio, speech):
            out = request(parent, audio, speech)
            if speech:
                b = w.buffer
                count = len(b.samples)
                extra = b.samples[23 * FS : 39 * FS]
                if audio.sample_start != parent.position or b.epoch != audio.epoch:
                    raise RuntimeError("Off timeline")
                seen.append(
                    (
                        parent.position,
                        audio.epoch,
                        b.position,
                        speech,
                        int(b.receiving),
                        count,
                        int(np.count_nonzero(extra)),
                        time.monotonic(),
                    )
                )
            return out

        async def stamp(item, packet, requested):
            arrival = time.monotonic()
            encoded = w.encoded_at
            previous = w.end
            await deliver(item, packet, requested)
            ready.append(
                (
                    item.batch.audio.sample_start,
                    previous,
                    encoded,
                    arrival,
                    time.monotonic(),
                )
            )

        def update(*args):
            polls.append(time.thread_time())
            return progress(*args)

        def result(worker):
            times = worker.playout_polls
            if len(times) != len(polls):
                raise ValueError("Unmatched playout measurements")
            laps = []
            for i, (a, b) in enumerate(zip(times, times[1:]), 1):
                if b - a > 0.025:
                    overlap = sum(
                        max(0.0, min(b, y) - max(a, x)) for x, y in worker.collections
                    )
                    laps.append((a, b, polls[i] - polls[i - 1], overlap))
            return dict(
                origin=worker.origin,
                requests=seen,
                sent=ready,
                slow=laps,
                cut=worker.playback_cut,
            )

        runner._request = sample
        w.deliver = stamp
        w.progress = update
        w.score_wire = result


def main():
    t = Monitor()
    pace.main(extra=("base7",), prepare=t.prepare, tune=t.tune, steps=4)
    if t.ready is not None:
        thermal.verify(t.ready, thermal.sample())
    else:
        f.write("complete.json", {"inputs_only": True, "turns": 0})


if __name__ == "__main__":
    main()
