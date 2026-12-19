# Does the whole five-minute clock work?

A median service time can hide bad tails. The [640 ms release test](METRONOME.md) covered each portrait for 30.72 s. The [15-minute renders](MIXED_LONG.md) have a short fixed cooldown between blocks and measure quality. Neither checks the scheduled consumption of the video and sound together across the full five-minute demo limit.

## Fixed protocol

* One warmed H100, one caller at a time. Retain the 512 × 384 four-evaluation split with seven extra source ticks (280 ms), the original output and deferred history. Reuse the eight unchanged mixed controls in ascending portrait order, both the random seed and the repeated four-voice recording. Release 235 complete blocks per portrait, or 300.80 s. Use 470 deadlines per person, one every 640 ms. No cooling pauses or resets inside a trajectory. The first call is a feasibility gate. Stop on a thermal change or a mismatch. Preserve every miss. Proceed to the remaining calls only if the pilot matches and meets all data deadlines.
* Warm-up, startup and the quiet opening lie outside this clock. Each 16-tick dispatch sees only the current 16 plus the following seven ticks. It can use past state. Slice the preloaded audio only on release. A caller can never count on having a future recording in advance. The first release therefore presumes **920 ms** of the soundtrack is available, and the local sink starts another **640 ms** later. Faster GPU work adds headroom on this schedule. It cannot move the start time.
* Send **real** raw RGB and 48 kHz mono PCM via a local socket to a separate process. No network, encode, SDK, display driver or sound device. Receive concurrently in a bounded queue, and count each arrival after the whole packet arrives. At the sink, consume 480 samples every 10 ms and check the corresponding picture every 40 ms. Hold the previous picture on source tick 24 modulo 25 including the 89 ticks of opening context. Hash every original pair of RGB packets against the unpaced run and all consumed PCM and visible pictures against their sender. Keep the actual release, computation, arrival, audio and picture clocks separate.
* Every scheduled packet must finish and arrive before its first intended consumption time. Count all overruns and do not reset the origin. Separately report any sink read at least 10 ms late and any picture check at least 40 ms late. Queue occupancy must stay bounded. Count overdue callbacks even if all source bytes are ready and the next callback catches up. Audit all 3,760 releases before drawing a conclusion for the full panel. A callback overrun is a local scheduling risk. An offline checksum cannot establish what was heard.
* Only if all eight meet every frame and data deadline, repeat over **1,407 blocks** on the earlier half-hour call04 split control with its original loop and seed. This is the case already identified with severe green artifacts. Perfect playback of corrupted pictures is still a visual failure. Compare all original pixel hashes and the full saved random stream on that run. No retry to remove a late callback. A corrected test after an invalid measurement must have its own job ID.

## Reproduce

Run from the same private tree as the existing controls. The local socket test requires Linux. The receiver records timing and aggregate digests only.

```bash
CHERT_LIMIT=620 bash phase45/run.sh gpu sink01 sink --reference mixc01
python -m phase45.pipe_report "$CHERT_OUTPUT" "$OUT" --pilot
# After the pilot qualifies
for id in 03 04 05 06 08 09 10; do
    CHERT_LIMIT=620 bash phase45/run.sh gpu "sink$id" sink --reference "mixc$id"
done
python -m phase45.pipe_report "$CHERT_OUTPUT" "$OUT"
# Only on qualification
CHERT_LIMIT=2260 bash phase45/run.sh gpu sinklong sink --reference longc04
python -m phase45.pipe_report "$CHERT_OUTPUT" "$OUT" --long
```
