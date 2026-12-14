# Selective history for the next avatar block

14 December 2026 · [Phase 1 checklist](PHASE1.md) · [GPU replay](replay/phase1_select.py) · [Analysis](select_report.py)

**Keep this as a research comparison.** The selective history method avoided the previous first-word failure and changed fewer pixels outside the mouth. Timing improved in two of eight comparisons with the current cue, worsened in two and tied in four. A uniform reduction matched much of the effect. The additional render failed the cost criterion, so the live demo remains unchanged.

## Speech restarts

| Method | Absolute opening error, median / p95 | False-open ticks out of 96 | First-word losses at 24 FPS | Mean / p95 compute per block |
| --- | ---: | ---: | ---: | ---: |
| Original | 180 / 292 ms | 36 | 0 | 546 / 553 ms |
| Current cue | 100 / 160 ms | 9 | 1 | 550 / 569 ms |
| Full reset | 100 / 186 ms | 10 | 0 | 779 / 1,103 ms |
| Selective | 80 / 186 ms | 8 | 0 | 779 / 1,110 ms |
| Uniform | 100 / 160 ms | 8 | 0 | 777 / 1,102 ms |

The selective method used 16 extra passes over 38 blocks. Median compute was 562 ms, because most blocks did not require a second pass. Its slowest block took 1,117 ms, below the 1,280 ms deadline. The p95 cost was roughly twice the original, well above the 5% overhead limit. No variant missed a compute deadline. This is a renderer timing test and cannot measure time to hear a reply.

All variants had zero missed visible openings and zero restart motion flags. On call02 at shift 6, the first-word lip excursion fell from 0.273 originally to 0.210 with the current cue. It recovered to 0.251 with selective history. The uniform control reached 0.220, barely above the 80% cutoff. These are lip measurements, not audio quality judgments.

### Absolute opening errors at 24 FPS in milliseconds

| Portrait | Shift in ticks | Original | Current cue | Reset | Selective | Uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| call02 | 0 | 240 | 160 | 200 | 200 | 160 |
| call02 | 6 | 40 | 80 | 40 | 80 | 40 |
| call02 | 16 | 320 | 120 | 120 | 80 | 120 |
| call02 | 24 | 240 | 40 | 80 | 80 | 80 |
| call07 | 0 | 200 | 80 | 40 | 40 | 40 |
| call07 | 6 | 160 | 160 | 160 | 160 | 160 |
| call07 | 16 | 120 | 120 | 120 | 120 | 120 |
| call07 | 24 | 160 | 80 | 80 | 80 | 80 |

The original has one mouth already open at the start of scoring. Its median among the other seven cases is 160 ms. The selective method beats uniform on one case, loses two and ties five. Differences of 40 ms are one native tick. The pooled 20 ms median improvement cannot establish a reliable advantage.

## Single-cue results

| Generator history | Outside mouth, first successor | Mouth, first successor | Outside mouth, fourth successor | Shirt, fourth successor |
| --- | ---: | ---: | ---: | ---: |
| Current cue | 1.085 | 1.999 | 2.214 | 3.097 |
| Full reset | 0.203 | 0.285 | 0.000 | 0.000 |
| Selective | 0.556 | 1.418 | 1.796 | 1.894 |
| Uniform | 0.562 | 0.760 | 1.711 | 2.556 |

Selective history reduced outside-mouth deviation versus the current cue in all six trajectories. The reduction in the median was 48.7% on the first successor and 18.9% on the fourth. Against the same-sized uniform change it won four of six initially and only one of six by the fourth block. The first successor carried 1.87 times as much mouth-region difference as the uniform change. That establishes a spatial effect. It does not establish better lip-sync.

Full reset left a small difference in the next block because the decoder still saw the displayed video. From the second successor onward the frames matched the original byte for byte. A reset can also throw away a useful articulation change. The clip and timing checks below test that tradeoff separately.

The earlier [long-run drift finding](SCALE_RESULTS.md) remains unresolved. None of these short trajectories establish an improvement in clothing, lighting or identity over a ten-minute conversation.


### Motion and seams

We tracked the head and both shoulders relative to the background after dropping one tick per second for display. Over the four successor blocks the median head / shoulder speed in pixels per native tick was 0.273 / 0.056 for original, 0.267 / 0.059 for current cue and 0.267 / 0.054 for selective history. Each had 24 measurable block boundaries. None triggered the motion check. This small sample cannot rule out stiffness or changes in gaze.

Uniform reduction had one head-motion flag at tick 64 for call02 and seed 170910. Its 4.37 px movement exceeded twice the local median and exceeded the original 2.25 px by more than 1 px. The frames show a moving head and eyes, so treat this as a review flag, not proof of a visible cut. No shoulder flags were found. The full-frame boundary change medians were 2.50 for original and 2.51 for selective history.

## Decision and next test

Do not switch the demo or commit to training on this evidence. Test whether a cheap estimate of the change caused by the cue can replace the extra render. Compare against uniform reduction as well as the current cue. Run the wider shift sweep only if the estimate stays within the compute limit without losing first-word movement or worsening p95 timing. Independent recordings and a longer replay are still required.

## What changed

The [previous pulse experiment](PULSE_RESULTS.md) showed that the previous video latent carries the effect of a listening cue into later generation. Here the renderer maintains two histories. The decoder always receives the last displayed latent. The generator can receive a different version for the next block. No already published frame is regenerated or replaced.

For each block that needs the extra cue, render once without the cue and once with it from identical starting state, noise, audio and prompt selection. Call the resulting video latents C and V. Display the cued output. For the next generation, compare these options.

| Method | History for the next generation |
| --- | --- |
| Original | Run without the additional listening cue throughout |
| Current cue | Keep V, as in the previous study |
| Full reset | Substitute C everywhere |
| Selective | Keep V near the mouth and C elsewhere using a soft mask M, giving C + M × (V − C) |
| Uniform | Use C + a × (V − C) with a scalar chosen to match the size of the selective change |

The mask uses the source portrait mouth position on a 16 × 12 latent grid. It stays fixed as the head moves. The uniform control matches the L2 norm of the selective residual relative to the same uncued latent after BF16 rounding. At the first intervention both methods share exactly the same inputs. Later interventions use each method’s own incoming history. Only the initial intervention isolates location with an identical incoming state.

## Checks and limitations

- One H100 80 GB, 512 × 384, BF16, trained two-step sampler, 32 ticks plus seven lookahead ticks at 25 Hz, 24 FPS display mask. Compute timings start with PCM in memory and include both passes when required. These timings exclude connection, model load, camera input, network, encoding and phone playback.
- The single-cue comparison uses two portraits, three seeds and one 6.4-second passage. Apply a quarter-strength listening cue to the last eight ticks in block 0, then render four more blocks without another intervention. Check the exact original and current-cue hashes, stored audio, reference latent, generator state, cue timing and display prefix. The full reset must recover the original generator latent immediately and identical RGB after the decoder overlap.
- Region differences are mean absolute 8-bit RGB differences against the corresponding original frame. Each run is averaged within a block before aggregating by median. The mouth ellipse comes from the original frame. Fixed background and shirt patches are portrait specific. Boundary change measures absolute RGB difference per tick across consecutive presented frames. These are diagnostics. A smaller change can mean less movement, and no metric here establishes naturalness or identity.
- The restart screen reuses one recorded pause with two portraits and four timing shifts. Every method uses 38 measured blocks. A first-word loss means a drop above 20% in lip excursion over the first 400 ms relative to the uncued output. A missed deadline means over 1,280 ms. The eight restarts are correlated, so their percentiles describe these cases only.

## Reproduction

Start from the [completed pulse experiment](PULSE_RESULTS.md#reproduce-privately). Use the same private inputs and output directory. The GPU job checks the hashes of the existing controls. The review command requires FFmpeg and produces silent clips. Keep media and raw logs outside Git.

```bash
set -eu
umask 077
R=research/chertavatar
"$GPU" "$R/run.py" select --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/run.py" select-sc --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/select_regions.py" "$OUT/select"
CHERT_JOB=select CHERT_ASSETS="$ASSETS" CHERT_OUTPUT="$OUT" PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" "$CPU" "$R/replay/select_motion.py"
"$REPORT" "$R/select_report.py" "$OUT/select"
"$CPU" "$R/select_review.py" "$OUT/select"
```

For the measured run, the uniform comparator initially missed its 2% norm tolerance on a restart by rounding to a 2.78% mismatch. The correction splits only entries tied across adjacent BF16 rounding thresholds. All six previously completed single-cue runs were within tolerance and retained. All eight restart comparisons were repeated in a new folder, excluding the failed attempt. The largest final relative mismatch was 0.42%. The default commands above run both sections together. To read the saved split run, pass `--restart-dir "$OUT/select-retry"` to the report and review scripts. The initial private CPU export uses filenames that must be fresh.
