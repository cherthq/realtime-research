# Does the long pause affect a single active user?

All eight [previous five-minute checks](SINK.md) had their largest first-packet render on zero-based packet **332**, 212.48 seconds after the scheduled start. In the half-hour run spikes occurred on 332 and then every 336 packets. No source packets were late. Those processes had no collection observer, so the cause in those runs cannot be established retrospectively.

## Conditional confirmation

Only run this test if moving the warmed Python objects into the permanent generation satisfies [the paired burst checks](HEAP.md) twice, and the long service spikes overlap a measured full collection on the two unmodified trials. Use a dedicated, one-owner child process for each trial. **Never** freeze a shared application or a worker with existing user sessions. The treatment calls a full collection and then freezes the currently tracked objects after CUDA graph warm-up and before opening the test portrait. Leave normal collection of new objects enabled and restore the previous setting even on error. Freezing can retain old cycles. Record sampled resident memory, device allocation, collector activity and startup cost. A bounded experiment cannot certify memory safety in a persistent process.

* Alternate baseline first and intervention first on the eight earlier transfer portraits in ascending order. Refuse to change the sound track, seed, raw source or delivery deadlines. Track GC in both processes, and check both against the unpaced pixel digests, the consumed waveform and the 24 FPS presentation rule. Keep all 470 packets per portrait, including every clock outlier. No idle periods inside a recording. Never trade a clipped sample or a changed picture for a better number.
* Compare the **maximum** time to receive a complete packet within each trajectory. Keep the p50, p95, maximum, startup, frame deadline and 10 ms audio callback counts alongside it. Match on portrait for uncertainty. Require the worst receipt to improve in all eight and the median improvement to exceed 60 ms. Require no new late receipts, no late picture checks, no increase in the total number of 10 ms overruns, no rise of over 256 MiB in peak device allocation or within-run host resident growth on any pair and no increase over 4 ms in the median paired p95. Compare time across the complete call rather than only at packet 332. The target is predictable service, not a shorter delay from a question to its answer.
* If all of the above pass, repeat the instrumented comparison on the 30-minute call04 trajectory. Run the intervention first. Require the same direction and thresholds on the single matched pair, and verify the pre-block random stream in both. This is a second diagnostic on an existing input. Keep the short result separate even on failure.

## Commands

```bash
i=0
for j in 01 03 04 05 06 08 09 10; do
    if [ $((i%2)) -eq 0 ]; then order="observe freeze"; else order="freeze observe"; fi
    for mode in $order; do
        CHERT_LIMIT=620 bash phase45/run.sh gpu "tail${mode}${j}" sink \
            --reference "mixc$j" --heap "$mode"
    done
    i=$((i+1))
done
python -m phase45.tail_report "$CHERT_OUTPUT" "$OUT"
# Only after passing the short controls
for mode in freeze observe; do
    CHERT_LIMIT=2260 bash phase45/run.sh gpu "tail${mode}long" sink \
        --reference longc04 --heap "$mode"
done
python -m phase45.tail_report "$CHERT_OUTPUT" "$OUT" --long
```
