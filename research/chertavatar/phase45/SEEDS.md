# Does the movement deficit depend on the seed?

The initial comparison used one seed offset. Fix four more offsets (130363, 493103, 761887 and 870983) on the eight transfer portraits, with the same recording mixture, 24 blocks, 512 × 384 pixels and seven ticks of lookahead as in the first factorial test. Use the same image order, shift each seed by the portrait index minus one and cycle the render order across repeats. Retain all four arms. No tuning on this panel.

* **w** whole four-step reference.
* **s** four-step split with the measured graph. Compare to w for the effect of packetization.
* **u** two-step split without the trained adapter. Compare to s for the schedule.
* **a** two-step split with the existing adapter. Compare to u for the adapter and to w and s for the combined effect. Use ordinary RGB for all arms.

For each repeat check the complete set of matched RNG transitions, media clocks and sound buffers. Use the same [motion and face diagnostics](MOTION.md). The repeated movement comparison uses the ratios of net speed over 8, 32 and 64 displayed intervals. Raw-clock ratios, movement at the boundaries, changes in eyelid, speech and rest diagnostics and sensitivity to horizontal reflection are secondary. Reject tracking coverage below 95% within an instrument, report missing pairs and require all four repeats per portrait for the combined effect. Combine the four signed changes or log ratios per portrait by their median, then take the median across portraits. Resample those portrait medians with the existing 20,000 draws. The number of portraits remains eight. Per-seed medians show initialization sensitivity. Count a motion recovery only if all three central ratios are between 0.95 and 1.15 with all 32 pairings present. This check is descriptive and does not establish preference.

The wrapper below discards each newly rendered RGB tensor after offline scoring, keeps private detector tracks and exports numeric summaries. Recreate each tensor from the registered seed and compare its hash. This is a quality run. Neither cooling nor the offline readers enter claims about serving capacity.

```sh
for i in 1 2 3 4; do
    for arm in $(case "$i" in 1) echo w s u a ;; 2) echo s u a w ;; 3) echo u a w s ;; 4) echo a w s u ;; esac); do
        CHERT_LIMIT=1100 bash phase45/run.sh gpu "rnd$i$arm" replicate "$i" "$arm" || exit 1
    done
done
python -m phase45.seed_report "$CHERT_OUTPUT" "$OUT"
```
