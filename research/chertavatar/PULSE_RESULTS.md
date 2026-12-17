# Where a listening cue persists

14 December 2026 · [Phase 1](PHASE1.md) · [Long replay](SCALE_RESULTS.md)

**Keep the current demo. Focus the next test on what the generator carries forward.** One additional listening cue changed subsequent generation even after it was switched off. Masking the lower face reduced the initial spillover but weakened pause control. Neither intervention qualifies for deployment.

## What persisted

On all six trajectories, replacing the cued video history with the control history before generating the next block recovered the original 32 RGB frames byte for byte. The regenerated latent also matched. Everything else in the saved state was already identical. This identifies the previous video latent as a sufficient route for the observed differences in the next block. The control latent requires a second render here, so restoration is a diagnostic.

Returning the original history **only to the decoder** left the generated latent unchanged from the cued branch. Median next-block RGB difference to control was 1.098 both with and without the decoder intervention, rounded to three decimals. Comparing these two outputs directly gave 0.202. The decoder matters at the boundary, but changing it alone left the main effect intact. These differences do not add linearly.

| Intervention | Outside mouth, cued block | Outside mouth, fourth successor | Mouth, cued block | Mouth, fourth successor |
| --- | ---: | ---: | ---: | ---: |
| Both streams | 0.674 | 2.214 | 1.573 | 7.031 |
| Video only | 0.628 | 2.138 | 1.578 | 5.427 |
| Lower face | 0.472 | 1.972 | 0.970 | 4.414 |

The lower-face mask reduced initial change outside the mouth by 30%, but also reduced mouth change by 38%. By the fourth successor it beat the two-stream cue on outside-mouth difference on four of six trajectories. A difference from control can be head movement, including plausible movement. It is not a perceptual error score. In the cued block itself, even the first 24 ticks before the selected cell differed across all six trajectories. Already published blocks were never rewritten.

The full-frame median difference from control rose from 0.686 in the cued block to 2.252 on the fourth successor. All six trajectories ended above their initial value. Median absolute full-frame brightness shift on that last block was only 0.205 levels. We have evidence of propagation, **not proof that the cue caused the earlier ten-minute exposure drop**. The study has no matched random perturbation or long multi-seed comparison.

## What happened when speech restarted

| Text attention receiving the additional cue | Absolute opening error, median / p95 | False openings out of 96 quiet ticks | First-word losses at 24 FPS | Compute p95 per block |
| --- | ---: | ---: | ---: | ---: |
| None | 180 / 292 ms | 36 | 0 | 557 ms |
| Both streams | 100 / 160 ms | 9 | 1 | 558 ms |
| Video only | 120 / 160 ms | 9 | 1 | 575 ms |
| Lower face | 120 / 320 ms | 27 | 0 | 556 ms |

Each method ran 38 blocks across eight restarts of one recording. There were no missed block deadlines, missed openings or motion jump flags. Both broad cues lost over 20% of first-word excursion on call02 at offset 6. The lower-face variant had two mouths already open at the start of the observation window. Its median on the remaining six was 80 ms, so restricting to clean crossings would obscure a failure. No audio was trimmed. The audio path in this experiment is an internal conditioning stream.

## Next experiment

Compare three versions of the previous latent supplied to generation while always giving the decoder the actually displayed history. Test unchanged history, a complete control substitution, and a spatial mixture retaining cued history at the lips with control history elsewhere. Include a perturbation matched in latent magnitude and measure the seam across blocks, facial timing and drift over several seeds. A control substitution is an offline upper bound. Any single-pass alternative needs independent verification of cost and visible continuity.

## How the test works

We ran a frozen BF16 two-step renderer at 512 × 384 with 32 ticks per block, seven lookahead ticks and the 24 FPS presentation mask for the restart tests. The renderer receives the same PCM throughout. No training, new recording, serving change or phone measurement took place.

1. Warm the model for 89 ticks, then fork the same state for the control and three interventions. Use the same 6.4-second passage, portraits call07 and call02, and seeds 170910, 170911 and 170912. The six trajectories reuse one passage.
2. Apply the quarter-strength listening cue to only the final eight-tick cell of the first block. Compare the cached cue on both text-attention paths, the same cue on video queries only, and video queries with a soft lower-face mask centered on the source portrait. The next four blocks receive no extra cue. The mask is fixed, so it cannot track a turning head.
3. Verify the generator state, position, chunk counter, reference, listening state and both audio representations remain equal. Restore only the prior video latent in the second block. Separately pass the original history to the decoder after denoising with the altered history. Verify that this last change leaves the newly generated latent identical to the ordinary cued run.
4. Measure absolute RGB difference from the control, with the mouth ellipse and rest of the face taken from control landmarks. Fixed background and shirt patches are specific to these portraits. Average frames within each block, then take the median over trajectories. Movement, lighting and texture can all change these values. The plot instead shows the median across trajectories for each frame.
5. Separately allow each cue to act normally on the [eight paired restarts](SCALE_RESULTS.md) at shifts 0, 6, 16 and 24. Original and bounded outputs must reproduce all 16 stored clip hashes. Keep these repeated offsets separate from validation on new speakers.

## Reproduce privately

Use the [scale study prerequisites](SCALE_RESULTS.md#protocol-and-reproduction) through `scale512`. Point `REPORT` to a Python environment with NumPy, pandas and Matplotlib. Use the scoring environment for the region measurements and optional video exports.

```bash
set -eu
umask 077
R=research/chertavatar
"$GPU" "$R/run.py" pulse --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/run.py" pulse-sc --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/pulse_regions.py" "$OUT/pulse"
"$REPORT" "$R/pulse_report.py" "$OUT/pulse"
"$CPU" "$R/pulse_review.py" "$OUT/pulse"
```

The final command uses FFmpeg and writes silent 24 FPS review clips. Use a fresh destination to repeat it. Keep generated media and per-recording measurements private.
