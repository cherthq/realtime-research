# Phase 1 · Long replay and resolution

14 December 2026 · [Checklist](PHASE1.md) · [Frozen candidate](FAST_CUE.md)

**Keep 512 × 384 for research and leave the demo unchanged.** The cue was cheap to run and reduced silent openings in this replay. It also produced worse exposure and shirt-color changes. Neither higher resolution met the opening target. These experiments establish offline capacity on one GPU. They do not establish call latency, identity preservation or human preference.

## Long replay at 512 × 384

The original and the frozen [middle-layer cue](FAST_CUE.md) used Brick room, seed 170910, BF16 and the pinned two-step adapter on one H100 80 GB. Each generated 480 full blocks, or 614.4 seconds. One 6.4-second recording repeats 96 times with silence from 256 to 320 seconds. That tests accumulated drift on one trajectory. It cannot establish generalization to different people or calls.

| Measure | Original | With cue |
| --- | ---: | ---: |
| Mouth open in central 51.2 seconds of silence | 10 / 320 | 0 / 320 |
| Mouth open in full silent interval | 11 / 400 | 0 / 400 |
| Largest absolute brightness shift | 12.57 | 20.70 |
| Largest shirt RGB distance | 55.79 | 57.11 |
| Largest shirt chroma distance | 9.29 | 31.46 |
| Head motion outside silent loops, px per 160 ms | 0.751 | 0.662 |
| Torso motion outside silent loops, px per 160 ms | 0.242 | 0.213 |
| Median face crop correlation, early / late | 0.890 / 0.908 | 0.893 / 0.897 |
| Full-block compute, median / p95 in ms | 540.9 / 562.2 | 538.2 / 546.2 |
| Blocks beyond 1,280 ms | 0 / 480 | 0 / 480 |

The long control is archived. Its first 160 sampled frames reproduced exactly on this host. The candidate passed all 480 generator-state checks. The frozen cue acted on 86 blocks, skipping blocks already receiving the quiet prompt. Both tracks had 3,840 valid landmark samples. Open means inner-lip distance divided by mouth width above 0.08. A lower motion magnitude could reflect stiffness. The early and late face correlations compare an aligned grayscale crop to the first generated crop. These scores cannot verify identity.

**Why the result fails the visual check.** In the 6.4-second interval starting at 390.4 seconds, the candidate visibly darkens. A follow-up on fixed patches found the wall and the area by the lamp down 14.5 and 63.0 gray levels respectively. That rules out a moving shirt as the sole explanation for the darker frame. At 550.4 seconds the shirt takes on a tan cast. The post hoc patches are specific to this scene and can move relative to the person. Exposure changes, clothing changes and head pose need separate tests. This single run cannot isolate the cause.

Brightness is mean 8-bit grayscale. The reference for each shift is the median of samples from 6.4 to 64 seconds, compared with successive 6.4-second medians. Shirt distances use a fixed 35 × 37 patch in RGB or the two differences R−G and B−G. The largest sampled brightness shifts worsened even though the p95 absolute change between adjacent 160 ms samples was 1.14 with the cue and 1.26 for the original. The latter does not capture slow exposure drift.

## Matched resolution comparison

Each row uses the same first 20 full blocks, including four cue updates. Both methods had the listening cache resident. The renderer alternated which method ran first. The two higher resolutions ran for 25.6 seconds each, plus short restart probes. Long-term stability at those sizes remains unknown.

| Native size | Original median / p95, ms | Candidate median / p95, ms | First warm pair, ms | Budget left at candidate p95 | Peak allocated in measured blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 384 | 537 / 546 | 537 / 546 | 548 | 734 ms | 41.1 GiB |
| 640 × 480 | 786 / 787 | 787 / 800 | 803 | 480 ms | 43.0 GiB |
| 768 × 576 | 1,098 / 1,101 | 1,098 / 1,104 | 1,098 | 176 ms | 45.4 GiB |

All 120 timed blocks met the 1,280 ms compute deadline. The first warm pair measures the time from having the PCM window in memory to having the corresponding RGB batch with the original audio available. This follows 89 silent warm-up ticks. The PCM window spans 1,560 ms at real-time pacing, including lookahead. Model loading, input arrival, frame selection, encoding, network delay, playback and first meaningful words are outside the timers. There was no phone or live call test.

The fixed 768 MiB prompt cache took 537, 786 and 1,097 ms respectively to prepare. Block peak figures exclude startup. The base loader alone peaked at about 68.5 GiB allocated. At 768 × 576 about 29.9 GiB remained free at the sampled block boundaries. Identical seeds do not match spatial noise or pose across token grids. The crops show differences in gaze, head pose and articulation. Laplacian variance is only an image statistic and cannot establish a preference.

## Speech after a pause

The same screened restart was replayed on two portraits at offsets of 0, 6, 16 and 24 ticks. The eight pairs per size are repeated measures. All opening errors are absolute differences from the recorded mouth on the 25 Hz clock. The medians also held under the 24 FPS cap. With only eight values, p95 is descriptive.

| Size | Original median / p95 | Cue median / p95 | False-open ticks out of 96, original → cue | First-word losses at 24 FPS | Restart compute p95, original → cue |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 384 | 180 / 292 ms | 100 / 160 ms | 36 → 9 | 1 / 8 | 559 → 556 ms |
| 640 × 480 | 120 / 146 ms | 120 / 160 ms | 6 → 0 | 1 / 8 | 801 → 806 ms |
| 768 × 576 | 160 / 292 ms | 140 / 186 ms | 24 → 6 | 0 / 8 | 1,105 → 1,108 ms |

No missed visible openings or motion jump flags in this subset. The original at 512 and 768 had one mouth already open at the start of the scoring window each. Excluding those left 160 ms original median error in both cases. At 512 the cue reduced call02 first-word excursion by 23% at offset 6. At 640 it reduced excursion by 26% at offset 24. At 768 the largest loss was 18%, below the 20% warning threshold. These are lip landmarks, not audio dropouts.

Each arm also met all 38 restart block deadlines per size and the cue stayed within the 5% p95 compute allowance. On the wider [64-pair development sweep](FAST_CUE.md), the candidate still had 120 ms median error at 512. The eight-pair result does not supersede that finding.

## Next test

Freeze the 512 baseline. Replay the same seeds with an identical prefix and enable the cue for just one quiet cell. Compare changes in the mouth, the rest of the face, clothing and wall immediately and after several generated-history updates. Repeat with the original history restored after that block. This separates an immediate spatial effect from a change that persists through generated history. Only then choose between localizing the cue and stabilizing history. Verify on independent speakers before training or release.

## Protocol and reproduction

Use the [baseline environments](README.md#rerun-generation-and-scoring) with Matplotlib installed in the CPU environment and FFmpeg for the optional silent clips. Set `ASSETS`, `OUT`, `GPU` and `CPU` as in that guide. The approved continuous clips, their original recording hashes, `drift.pcm`, the pinned sampler and base weights are required. Outputs include identifiable media. Use a private output directory outside the working tree.

```bash
set -eu
umask 077
R=research/chertavatar
# Skip this line only if OUT already contains the complete 480-block control.
"$GPU" "$R/run.py" two --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/run.py" reftrack --assets "$ASSETS" --output "$OUT"
for w in 512 640 768; do
    "$GPU" "$R/run.py" "scale$w" --assets "$ASSETS" --output "$OUT"
    "$CPU" "$R/run.py" "scale$w-sc" --assets "$ASSETS" --output "$OUT"
done
"$CPU" "$R/scale_report.py" "$OUT"
"$CPU" "$R/scale_review.py" "$OUT"
"$CPU" "$R/scale_review.py" "$OUT" --scale --clips
```

- [GPU replay](replay/phase1_scale.py) checks checkpoint digests, post-warmup state, sample positions, image shape and the fixed reference latent. The first 20 control blocks at 512 must match the archived eight RGB samples per block exactly. The archive contains both 8- and 32-frame arrays. Both are read at the same four-tick spacing. A failed initial array-shape check on the mixed archive was discarded and rerun from the beginning.
- [CPU measurement](replay/phase1_scale_score.py) verifies the sampled output digests and uses 512 × 384 observations at every resolution. The motion measurements use the 24 FPS presentation mask for short restarts. The long run samples once per 160 ms and cannot resolve brief flicker or individual phonemes. The long and short motion magnitudes use different sampling intervals.
- [Report](scale_report.py) writes `stability.csv`, `stability.png`, `resolution.png`, `scale-pairs.csv`, `scale-cost.csv` and `scale-quality.csv`. The [contact sheets](scale_review.py) compare full frames over time and normalized face crops at matched timestamps. The crop applies to review images only.
- The dedicated research process uses 192, 300 or 432 visual tokens per temporal cell and eight audio tokens. The largest grid is isolated from the supported serving resolutions. The cue uses only the current 32 ticks and seven ticks of lookahead. The cache stores the fixed quiet-prompt projections once per process for this two-step schedule. The conditions file records the initial four-step loader before the sampler context installs the two-step adapter. The protocol records the active step count. No weights are trained here.
