# Phase 1 | Speaking and listening transitions

14 December 2026 · [Checklist](PHASE1.md) · [Baseline study](README.md)

**Decision. Keep joint rendering for the demo.** A quiet cue in layers 16–31 substantially reduced mouth openings during pauses. It missed the 100 ms median target, weakened articulation in six clean replays and exceeded the compute budget. No weights, serving code or live settings were changed.

### Full clean comparison after layer selection

| Metric | Joint | Middle layers |
| --- | ---: | ---: |
| Median signed opening error | −180 ms | +80 ms |
| Median absolute error at 25 Hz and at 24 FPS | 180 ms | 120 ms |
| Absolute p95 | 320 ms | 160 ms |
| Already open at the start of the scoring window | 23/64 | 1/64 |
| Missed openings | 0 | 0 |
| Open while the reference was closed during a pause | 333/768 ticks | 36/768 ticks |
| Mean pause aperture error | 0.0671 | 0.0248 |
| Pauses without two consecutive closed ticks | 4 | 0 |
| First-word range losses above 20% | baseline | 6/64 |
| Extra movement flags | baseline | 3 |
| Median head / shoulder flow in pixels per tick | 0.427 / 0.100 | 0.415 / 0.094 |
| Background flow / iris speed | 0.0076 / 0.0057 | 0.0077 / 0.0056 |
| Eyelid dips | 63 | 69 |

On the **41 pairs with observable crossings for both**, median absolute error was 120 ms for both, while p95 fell from 280 to 160 ms. The clearest benefit was suppressing false openings. Under the original edge convention, 36 pairs improved, 18 tied and 10 worsened. Middle-layer slopes were 0.96 on call07 and 0.83 on call02, with 3 of 63 observable openings exactly on a boundary.

The 56 additional pairs cover the other 28 shifts on each portrait. They produced a 120 ms median and 170 ms p95 for the middle group, with all six first-word losses. Five losses came from call02 at shifts 3–6 and 29. The sixth came from call07 at shift 31. The worst excursion loss was 31% at call02 shift 3. Tick 56 of shift 4 showed a downward head dip and blur. The slip in the initial completion marker (48 additional renders) was corrected to the 56 entries in the per-clip log. The runner now counts completed clips directly.

Across **92 matched blocks** that applied the middle-layer update and had a timed joint counterpart, median / p95 block compute was 544 / 547 ms for joint and 584 / 593 ms for middle (+8.4% p95). These were separate, same-input jobs. This partial timing excludes the CPU detector, setup, playback and network. A full serving benchmark belongs to step 4.

**Follow-up completed.** See [cached attention and articulation results](FAST_CUE.md).

**Original follow-up plan.** Keep the middle layers as a research candidate. Test tapering the listening cue as speech resumes within the allowed audio window. Focus on the six failed offsets and then repeat the full grid. Avoid another full text-attention evaluation by computing the alternative only for affected query tokens. Require a paired quality and cost check before training or deployment.

## 1. Does the mouth follow the block clock?

The uncontrolled and whole-block renders both followed changes in audio timing. The original two examples happened to open exactly at a block boundary after the intervention. Across all shifts, that happened in 3 of 42 observable openings with the intervention and 2 of 41 without it. A fixed block boundary cannot explain most of the error.

One unflagged recording × two portraits × 32 offsets gives **64 paired tests of one event**. Three flagged recordings each used two portraits and four offsets, giving 24 separate stress pairs. The first 16 renders used shifts of 0, 8, 16 and 24 ticks. Both unshifted joint outputs reproduced all 152 RGB frames and the final RNG digest. The saved 66-frame crops for both methods also matched the earlier replay on both portraits.

| Panel | Method | Median signed / absolute error | Absolute p95 | Open at left edge | Missed | First-word losses | Jump flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | Joint | −180 / 180 ms | 320 ms | 23/64 | 0 | baseline | baseline |
| Clean | Prior block | −80 / 160 ms | 320 ms | 22/64 | 0 | 14/64 | 2 |
| Stress | Joint | −280 / 280 ms | 560 ms | 5/24 | 0 | baseline | baseline |
| Stress | Prior block | −120 / 120 ms | 554 ms | 2/24 | 0 | 6/24 | 8 |

The table follows the original scoring convention and counts the first visible sample for an already-open mouth. That gives only a lower bound on how early it opened. In the 36 clean pairs with two observable crossings, both medians were **120 ms absolute error**. Using the original convention, 18 clean pairs improved, 16 worsened and 30 tied. The prior-block cue reduced false openings from 333 to 276 of 768 closed reference ticks. It failed the timing and articulation criteria.

| Change in generated opening per 1-tick shift of the recording | call07 | call02 |
| --- | ---: | ---: |
| Joint | 0.94 | 0.84 |
| Prior block | 0.92 | 0.77 |

Slopes use observable crossings only, separately by portrait. Perfect tracking would give 1.0. The changing subset of observable crossings limits this comparison. At shift 4 on call02 the prior cue produced a downward movement and visible blur around tick 56. This was the largest extra head or shoulder flow in the sweep, 5.76 pixels per tick.

## 2. What can be decided from live audio?

All experiments used the same two-step sampler, one H100, BF16, 512 × 384, 89 warm-up ticks, a 25 Hz model clock and the 24 FPS frame selection. The timing sweep alone used annotated restart times to select the preceding block. The controller receives seven preceding ticks and the current block. The renderer also receives up to seven future ticks. Neither policy receives a pause label, cut time or recorded mouth target.

- **Joint** leaves the renderer unchanged. **Volume** and **classifier** switch fully quiet blocks to listening using −46 dBFS or the frozen past-only classifier. **Tail** switches the whole block if the last eight ticks are quiet.
- **Hard** and **blend** apply 100% or 50% of the quiet attention change just to the last cell when quiet. **Wrong** sends that change to the first cell instead. **Zero** executes the masked update with weight zero.
- **Local** changes every fully quiet eight-tick cell. **Ramp** starts at 50% and reaches 100% on the next consecutive quiet cell within the block. **Learned** uses the existing classifier to select cells.
- **Video** and **face** restrict the change to video attention, either the entire frame or a disk around the reference mouth. **Early**, **middle** and **late** restrict the local audio and video update to blocks 0–15, 16–31 and 32–47 respectively.

Only current selected tokens receive direct changes in the localized arms. Downstream attention can still propagate a change to other parts of the block. Identical initial block sequences share computation. A null duration means reused work, never zero latency. The second attention evaluation in the intervention is experimental. No speedup is assumed.

### Original comparison set

One event at shifts 0, 8, 16 and 24 on each original portrait. Each row has eight observations. Pause errors count generated open ticks among 96 closed reference ticks. Movement losses count declines greater than 20% in aperture range in the first 400 ms after speech restarts, paired with the identical joint control. Layer choices were selected on this panel.

| Condition | Signed median | Absolute median / p95 | False openings | Movement losses | Jump flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint, volume or classifier | −180 ms | 180 / 292 ms | 35 | 0 | 0 |
| Tail | −40 ms | 140 / 292 ms | 24 | 1 | 0 |
| Hard last cell | −20 ms | 140 / 292 ms | 24 | 0 | 1 |
| Half-strength last cell | −140 ms | 160 / 292 ms | 30 | 1 | 1 |
| Mistimed | −200 ms | 200 / 320 ms | 41 | 0 | 0 |
| Every quiet cell | +80 ms | 80 / 146 ms | 1 | 1 | 2 |
| Gradual | +100 ms | 120 / 160 ms | 3 | 1 | 1 |
| Past-only cell classifier | +60 ms | 140 / 292 ms | 17 | 0 | 1 |
| Full video | +100 ms | 100 / 146 ms | 0 | 1 | 1 |
| Face region | +100 ms | 100 / 146 ms | 1 | 0 | 2 |
| Early | −240 ms | 240 / 320 ms | 40 | 1 | 0 |
| **Middle** | **+60 ms** | **60 / 146 ms** | **0** | **0** | **1** |
| Late | −160 ms | 200 / 306 ms | 36 | 1 | 1 |

The whole-block gates produced identical frames to joint in this panel. Directly modifying a smaller area did not guarantee a stable pose. At shift 8, call02 had a shared blur near tick 52 and a stronger head movement in the face and middle variants. The original middle-layer advantage is a selection result.

### Synthetic probes

Each probe reused a 17-tick voiced excerpt. The stop cut through active speech after 13 ticks. The quick restart inserted a 120 ms gap. The short backchannel surrogate retained six voiced ticks. No transcript or phoneme alignment certifies exactly which word was interrupted. The original reference trajectory has no meaning for these edited samples and was excluded from their scores.

With the all-layer local policy, the first two consecutive closed ticks started 280 ms after the stop, compared to 1,520 ms for joint. After the short pulse, those delays were 200 and 960 ms respectively. The silent clip remained above the opening threshold for 32 of 64 ticks for both. An open mouth may be resting slightly parted, so this measure alone cannot establish perceived speech.

Across both the all-layer local and middle-layer policies, 20/20 prefix checks matched byte for byte with changed audio after the permitted 16+7 or 32+7 cutoff. Every later suffix changed. The middle group also closed in 280 ms after the stop and 200 ms after the pulse. Its quick restart peak, sustained speech open count and silent open count matched joint. These offline probes establish cutoff behavior for these inputs only.

The first control run stopped when its crop assertion caught a mismatch between the 64-frame edited clip and a 66-frame recording window. The replacement run used the complete 64-frame edit. The failed attempt contributes no measurements.

## 3. Does the timing change preserve motion?

| Additional panel | Pairs | Median absolute, joint → middle | False openings, joint → middle | New first-word losses | Jump flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Second seed per original portrait, shifts 0 and 16 | 4 | 140 → 80 ms | 16 → 0 of 48 | 0 | 0 |
| Two portraits unused in the timing sweep, same two shifts | 4 | 240 → 40 ms | 29 → 2 of 48 | 0 | 0 detected |
| Three flagged recordings, both original portraits at shift 0 | 6 | 280 → 100 ms | 46 → 22 of 150 | 1 | 3 |

Only the last row changes the recording. On that row the face mask had 80 ms median error, five false openings, no first-word losses and two jump flags. All-layer local control gave 40 ms median error, five false openings, no first-word losses and three jump flags. The middle group had a 420 ms p95 there. There is no reliable ranking across speakers from these recordings.

At the eight original comparison points, joint → middle head flow was 0.436 → 0.439, shoulders 0.093 → 0.107 and background 0.007 → 0.008 pixels per tick. Relative iris movement was 0.005 → 0.006 eye widths per tick, with 7 → 11 eyelid dips. Static frame estimates are noisy. Neither dips nor iris speed validate natural blinking or eye contact. Both shoulders lacked enough trackable points on call03 with its low-contrast shirt. Its shoulder measurement is missing and its zero jump count covers the head only.

**Visual checks.** The worst stress transition for the hard last-cell update was case 2, call02, tick 45. In the matched frames the baseline looks forward while the altered version looks down and to the side. At the same restart the face-restricted version shows a head tilt. Restricting a residual to a facial region does not isolate pose. This inspection used private frame strips, without a blinded preference panel.

### How to read the scores

- Opening is the first lip-gap ratio above 0.08, measured from nine ticks before the cut through twelve ticks after speech returns. Negative times mean early. The plot uses the native 25 Hz clock to avoid losing crossings when the presentation phase changes. The reducer also reports the 24 FPS selection. Linear p95 interpolation can give values between ticks.
- False openings are measured from three ticks after the pause starts through the tick before the cut, only where the recorded gap is at most 0.08. Closure requires two consecutive ticks below or at that threshold. First-word range is measured over ten ticks. A missed active tick means the reference mouth is open but the rendered mouth is closed. None of these measures certifies phoneme accuracy or intelligibility.
- Optical flow compares the face and bilateral shoulder tracks to background motion over the capped frames and divides by elapsed native ticks. A flag requires at least a twofold local increase and more than one extra pixel per tick over joint on a latent cell boundary. Missing tracks are excluded. These are screening flags, not a count of perceptually proven glitches.

## Reproduce

Use the [baseline environments and private inputs](README.md#original-inputs), including the pinned two-step adapter, continuous recordings and approved pilot set. Set OUT to a fresh private directory outside the repository. Keep the original portraits call02, call07, call03 and call04 in the checkout. The CPU environment also needs Matplotlib for the plot and FFmpeg for optional video exports.

```bash
set -eu
R=research/chertavatar
for job in cue sweep control confirm; do
  "$GPU" "$R/run.py" "$job" --assets "$ASSETS" --output "$OUT"
done
for job in sweep-sc control-sc confirm-sc; do
  "$CPU" "$R/run.py" "$job" --assets "$ASSETS" --output "$OUT"
done
"$CPU" "$R/phase1.py" "$OUT"
```

The archived run reused cue0.pt from the earlier cue job. Private outputs include run conditions, source and model hashes, actions, prefix checks, render digests, raw tracks, pairs.csv, summary.csv and timing.png. In pairs.csv, the eight original middle rows appear once in the original comparison panel and once in the complete sweep. Filter by panel before aggregating. The [review utility](phase1_review.py) creates side-by-side silent clips and strips from selected method=digest pairs in a single job. The frame captions count native ticks from the selected point. Do not publish private media.
