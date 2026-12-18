# Can a different prompt cache replay the interrupted state on time?

In the [second-half test](REPAIR_CHECKS.md) three of 1,152 measured branches on a single resident prompt bank and preflight exceeded 640 ms. The chosen edit missed once when speech followed immediately. The unmodified continuation missed on a different cut. The actual re-encoding time was under 6 ms in both edited misses and the next packet alone exceeded the limit in all three cases.

Keep the entire original experiment. As a separate diagnostic repeat all 1,152 second-half branches using the ordinary three-bank serial engine without preflight. It produces the same intended computation but has a larger memory footprint and a different cancellation policy within an in-flight packet. Both aspects change together. Reproduce the eight portraits, speech, seed, order, 230 ms explicit rest setting, tracking and state checks. Validate all inputs, previously committed frames, continuation hashes, saved state and next images. Report the cost of the edits, packet alone, combined time, peak memory, paired differences by portrait, and every miss. If all match and no new packet exceeds 640 ms, the numerical benefit in the second half carries to this configuration. This cannot rescue the earlier result, distinguish the mechanism from resetting the whole audio representation, or address first-half cuts. Do not re-run the larger-bank first-half test that ran out of memory.

```sh
CHERT_LIMIT=3350 bash phase45/run.sh gpu ccback3 repair_trials back
python -m phase45.cut_clock "$CHERT_OUTPUT" "$OUT" ccbackr ccback3
```
