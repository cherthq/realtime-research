# Can worker cleanup explain late packets?

The [first short, interleaved bursts](COEXIST.md#short-burst-follow-up) had 16 missed deadlines. Eight dispatches, in eight different trials, took roughly 110–125 ms longer than typical service for that part. The earlier [receiver study](POLL.md) saw a process pause during Python collection. An overlap in a different process cannot explain these dispatches. Check here on the actual rendering thread before changing the clock.

## Plan fixed after the original bursts

Use the same 16 trials, 384 block pairs, offset assignments and ten-second gaps. Preserve every render and all 1,152 deadlines. Compare both buffered and interruptible streams against their isolated trajectory hashes. The continuous trial failed its thermal check. None of these experiments can validate continuous capacity. Abort on a changed output, thermal warning, unbounded memory or external GPU owner.

1. **Observe.** Register a [collection callback](https://docs.python.org/3.11/library/gc.html#gc.callbacks) after graph warm-up. Collect count and elapsed time by generation per trial. Record start and end on the same clock as GPU submission for all generation 2 sweeps and other pauses over 0.5 ms. Distinguish time spent in a call from waiting for an earlier one. Count unusually long calls using the cutoffs 520, 392 and 530 ms for front, back and whole. These cutoffs separate the groups on the original run. Lock them before instrumentation. Continue only if at least three such calls recur and at least half overlap a generation 2 pause for at least 60 ms.
2. **Early sweep.** Force one ordinary full collection after graph preparation in the private test process, before any measured call. Leave automatic collection enabled throughout. Include the one-time initialization cost separately. Do not change the place where output is verified. If this leaves at least one 60 ms generation 2 overlap and misses a data deadline, allow one more process-level option. In that option only, put the warmed objects into [Python's permanent generation](https://docs.python.org/3.11/library/gc.html#gc.freeze) after the same early sweep. Restore the collector even on failure. This has a risk of retaining old reference cycles. Never change the live demo or use the option outside the isolated study.
3. **Decision.** Require zero deadline misses, identical isolated outputs, and no more than a 256 MiB increase in peak GPU allocation, sampled host resident growth or sampled live GPU growth over the control. Compare first to last within each run for growth. Reproduce any qualifying result in a fresh process in reverse order (change, then observation). Require the baseline event criterion again before crediting that explanation. Report p95, worst, timing of individual slow cases and collection cost. If the observation has no scheduling misses, the study can only establish a service effect. Observational overlap does not imply time saved equals the pause. The GPU can still be working.

## Reproduce

Use the isolated controls from [the mixed-stream test](COEXIST.md). Only launch the later rows after their respective gates. Record names for every attempted arm, including controls with observed deadlines missed.

```bash
CHERT_LIMIT=2250 bash phase45/run.sh gpu heap0 coexist --bursts --heap observe
python -m phase45.heap_report "$CHERT_OUTPUT" "$OUT" heap0
CHERT_LIMIT=2250 bash phase45/run.sh gpu heap1 coexist --bursts --heap sweep
python -m phase45.heap_report "$CHERT_OUTPUT" "$OUT" heap0 heap1
# Observed branch. If the sweep still has overlaps and deadlines missed
CHERT_LIMIT=2250 bash phase45/run.sh gpu heap2 coexist --bursts --heap freeze
python -m phase45.heap_report "$CHERT_OUTPUT" "$OUT" heap0 heap1 heap2
# Only after the change qualifies
CHERT_LIMIT=2250 bash phase45/run.sh gpu heap3 coexist --bursts --heap freeze
CHERT_LIMIT=2250 bash phase45/run.sh gpu heap4 coexist --bursts --heap observe
python -m phase45.heap_report "$CHERT_OUTPUT" "$OUT" heap0 heap1 heap2 heap3 heap4
```
