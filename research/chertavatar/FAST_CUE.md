# Middle-layer listening cue | Follow-up

14 December 2026 · [Original comparison](PHASE1_RESULTS.md)

## Decision

**Keep the cache optimization for research and retain the unchanged demo.** The cue that treats pauses inside a block separately recovered five of the six original articulation failures. Its median opening error remains above 100 ms. There is another first-word loss on a new portrait, and continuous silence remains unresolved. No training or deployment followed.

### Same recording across all 32 shifts and two portraits

| Metric | Original | Strong middle cue | Cached light | Cached internal-pause rule |
| --- | ---: | ---: | ---: | ---: |
| Median signed error | −180 ms | +80 ms | +20 ms | +80 ms |
| Absolute median / p95 | 180 / 320 ms | 120 / 160 ms | 120 / 320 ms | 120 / 240 ms |
| Already open at start of scoring | 23 | 1 | 5 | 2 |
| False openings / 768 closed ticks | 333 | 36 | 138 | 82 |
| First-word losses, native / 24 FPS | baseline | 6 / 6 | 1 / 2 | 1 / 1 |
| Motion jump flags | baseline | 3 | 2 | 1 |
| Synthetic stop to closure | 1,520 ms | 280 ms | 760 ms | 760 ms |

The main benefit is fewer false openings and less suppression of speech. On the 41 pairs with an observable crossing for both the original and the internal-pause variant, both median absolute errors were 120 ms. The new rule gives up some pause control and more than doubles stop-to-closure time relative to the strong cue. There were no missed openings. These are landmark measurements, not judgments of intelligibility or naturalness.

The remaining main-panel loss was 23% on call02 at shift 6. The flag was at shift 8 on the same portrait. Median head, shoulder and background flow changed from 0.427, 0.100 and 0.0076 to 0.414, 0.095 and 0.0077 pixels per tick. Median iris speed changed from 0.0057 to 0.0054 eye widths per tick, with 63 versus 71 eyelid dips. The short restart and continued speech probes preserved the joint peak and open count respectively. All conditions showed a parted mouth on 32 of 64 silent ticks. The new rule closed in 360 ms after the short pulse. Both cached policies passed five full-block future-audio swaps each. Each prefix stayed identical and the subsequent block changed. Split-block use of the new cache has not been qualified.

### Other panels and compute

The internal-pause rule had 80 ms median error and no losses on four additional seed checks. The four extra portrait checks had 160 ms median error, with a new loss on call04 at shift 0. The dark shirt on call03 still lacks reliable shoulder tracks. Across the three flagged recordings with two portraits each, median / p95 was 160 / 280 ms, with no first-word losses and three jump flags. All 64 main-panel comparisons reuse one event. These measurements do not establish generalization.

The light run alternated candidate and control order. Its 314 timed blocks per method include the detector and exclude one-time prompt bank setup, transport and playback. The exploratory run reused those control scores across jobs. All fresh joint clips matched the frozen controls. P95 full-block compute was 558.17 ms for joint, 560.64 ms for light and 558.95 ms for the internal-pause rule. Among the 120 blocks with actual cue updates, p95 was 560.51, 561.41 and 562.27 ms respectively. All were under the 1.28 s compute deadline. The differences between cached policies are too small to rank reliably.

On the same 92 affected blocks timed in the previous study, the old control and strong cue were 546.9 / 592.6 ms p95. The fresh control and internal-pause rule were 561.0 / 561.1 ms. The measured overhead fell below the 5% budget. This is a renderer measurement only. The full step 4 cost, drift and resolution evaluation remains open.

**Next test.** Freeze the policy before evaluation on new consented recordings. Separate genuine stops from pauses before resumed speech. A full listening cue after a confirmed stop may recover closure speed, but repeating this same recording to choose more thresholds risks fitting the fixture.

## Intervention

The [offline renderer](replay/phase1_fast.py) captures the listening prompt’s keys and values for both diffusion steps, 16 layers and two streams. It reuses the original queries, processes the selected quiet spans with that bank, then shares gating and output projection with the ordinary path. It never caches a caller’s conversation. The bank occupies 768 MiB per loaded sampler and fixed prompt in this experiment. Rebuild it if weights, adapter, sampler schedule, prompt or conditioning configuration change.

The original intervention mixed residuals after projection and ran a second full text attention pass. The new implementation blends before the output projection and evaluates fewer queries. At full strength, the ten pilot clips differed from the corresponding old output hashes. Treat this as a new numerical path. In validation all 64 cached pairs matched a fresh projection exactly on another portrait, seed and speech input.

Only eight-tick cells entirely below the −46 dBFS cutoff receive a direct cue. The detector has the current 32 ticks and the renderer’s existing seven future ticks. There are no pause or restart annotations in the decision. Each comparison uses the same BF16 two-step sampler, 512 × 384 frames, 25 Hz clock and 24 FPS presentation selection as the previous study.

## Selecting the strength

The pilot repeats the six former articulation failures and four additional controls, all derived from a single unflagged recording. It reduces the quiet cue when voice is detected within seven ticks of the end of a quiet cell. The last cell always receives the reduced weight because its full next cell is unavailable. A fully quiet renderer profile already has the listening prompt and bypasses the added pass.

| Strength during release | First-word losses at 25 Hz / 24 FPS | False openings / 120 closed ticks | Jump flags | Median absolute error |
| --- | ---: | ---: | ---: | ---: |
| 100% | 4 / 4 | 4 | 2 | 120 ms |
| 75% | 4 / 5 | 6 | 2 | 120 ms |
| 50% | 1 / 2 | 7 | 2 | 80 ms |
| 25% | 1 / 1 | 10 | 1 | 80 ms |

The 25% setting best preserved movement on the displayed frames in this pilot. At shift 6 on call02 all four strengths still failed. An additional exploratory variant keeps full strength for internal quiet cells following active speech, uses 50% for leading quiet cells near speech, and retains 25% for the last quiet cell at the block edge. The new rule was chosen after observing failures on the same recording.

## Reproduce

Complete the [Phase 1 replays](PHASE1_RESULTS.md#reproduce) first. The extra checks use their reference digests and scores. From the same checkout, with the same private output root and environments, run

```bash
set -eu
R=research/chertavatar
for job in speed taper bounded; do
  "$GPU" "$R/run.py" "$job" --assets "$ASSETS" --output "$OUT"
  "$CPU" "$R/run.py" "$job-sc" --assets "$ASSETS" --output "$OUT"
  "$CPU" "$R/fast_report.py" "$OUT" "$job"
done
CHERT_ASSETS="$ASSETS" CHERT_OUTPUT="$OUT" CHERT_JOB=sanity PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" "$GPU" "$R/replay/test_fast.py"
```

The three job folders contain the pilot, paired 25% comparison, and exploratory replay. Read pairs.csv, summary.csv and compute.csv within the corresponding folders. Identical control clips and timing shifts are repeated measurements. Keep raw frames and recordings private.
