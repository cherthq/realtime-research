# Can one of two users keep a replaceable packet?

We checked [two intact streams](SHARED.md). A four-step split service of about 740 ms would exceed a 1,280 ms block if repeated twice in series. Test the intermediate case where the second user can already supply a 39-tick window, e.g. a buffered delivery. Do **not** wait to accumulate more speech on the low-latency stream. Keep each user's audio conditioning and all four evaluations. The other user already incurs full-window latency and cannot replace a continuation.

## Mechanism

At a fresh block the split front graph calculates all current positions, then keeps selected keys and values in case it needs a suffix. The whole path can reuse this graph while supplying the ordinary full audio, profile and decoder extent. It does not require a separate whole graph. This is safe only with no pending suffix on that stream. When a second owner uses the graph between halves, make the first owner's key and value bank independent before an overwrite, then restore it from the saved midpoint. Compare **every** result with the separated renderers.

* Use the same 192-block mixed split (`mixsplit`) and 192-block other whole (`singlepath`) controls. Rotate all eight transfer portraits through both jobs before repeating the two offsets. A trial contains 24 uninterrupted blocks of 32 ticks each per person. The mixed stream gets two releases with deadlines 640 ms apart at t and t+640. Release the full block at t or t+640 with a 1,280 ms budget. With simultaneous releases take the shortest deadline first. In the first case this yields front, whole, back. In the second it yields front, back, whole, potentially queuing the next front.
* Keep the real release timeline even if late. Count all switches, restores, GPU computation and readback, including any waiting for a shared GPU. Log validation after timed completion. Delays from that validation can affect the next task. Save the openings outside the test, on a single process with one graph set and separate histories. No body or drift correction. Do not combine this with a shorter sound horizon, a two-step model, or the ordinary two-whole experiment.
* Start with six blocks at both offsets on the first pair. Stop on a changed output, wrong stream, missed deadline, memory failure or thermal event. If the pilot passes, test all 16 fixed combinations. Retain every late completion. A result for one offset cannot qualify the other. Only promote to a longer test if both pass. No call routing or production recommendation. Only the release-to-saved-frame clock is measured.

```bash
CHERT_LIMIT=650 bash phase45/run.sh gpu workpairpilot coexist --pilot
CHERT_LIMIT=1600 bash phase45/run.sh gpu workpair coexist
python -m phase45.coexist_report "$CHERT_OUTPUT" "$OUT" workpairpilot workpair
```

## Short-burst follow-up

The sustained test stopped on the first pair. The hardware thermal counter advanced by 10,001 microseconds. Treat the whole attempt as invalid for timing, including the earlier portion. Keep the short pilot separate. Do not proceed to a five-minute load.

On this host test a different workload, explicitly limited to six-block bursts like the pilot. The same two graph owners remain active, but there is **a 10,000 ms gap in the release schedule after every six blocks** within each trial. Use all 16 pairings, four 7.68-second bursts per pairing, 30 seconds of added pauses per 30.72 seconds of nominal generated content. That is 480 s of deliberate gaps across 491.52 s of nominal concurrent media, excluding setup and any completion tail. There is no reset, no frame substitution and no change to the clock within a burst. Charge queue delay from the scheduled release and keep the original deadlines. Check thermal counters at the end of every burst. Keep every observed miss and stop on a thermal increment. This exercise only checks short bursts, even if it succeeds. It cannot qualify two live calls, a longer test or uninterrupted capacity.

```bash
CHERT_LIMIT=2250 bash phase45/run.sh gpu workburst coexist --bursts
python -m phase45.coexist_report "$CHERT_OUTPUT" "$OUT" workpairpilot workburst
```
