# Recovering from slow fades during silence

14 December 2026 · Private offline follow-up to [the first recovery trial](AUTO14.md)

**Decision. Keep this in research.** The saved-history rule eliminated dark frames below 64 on both known replays. The harder case used a rejected experimental variant. Neither new run failed on its own, so neither provides evidence of recovery on an unseen failure. The new detector also reacted to five of six simulated mild lighting changes.

## What changed

| Replay | Frames under 64, unchanged / early / stable | Minimum brightness, stable | Largest boundary change, unchanged / early / stable |
| --- | ---: | ---: | ---: |
| Original failure, call02 | 124 / 0 / 0 | 123.95 | 18.63 / 5.27 / 6.14 |
| Rejected variant, call07 | 1157 / 1095 / 0 | 74.78 | 30.20 / 11.83 / 6.87 |
| Dark scene, call03 | 2458 / 2458 / 2458 | 41.71 | 3.70 / 3.70 / 3.70 |
| Bright scene, call04 | 0 / 0 / 0 | 158.53 | 3.41 / 3.41 / 3.41 |

- **The dark scene is a measurement trap.** It started at 45.21 and retained at least 92% of its initial brightness. All 2,458 silent frames had measurable face landmarks. Visual inspection confirms that the avatar remained visible. The same absolute cutoff would have counted the entire scene as dark. Both new trials were pixel identical across methods, including the restart.
- **Earlier recovery matters.** On call07, stable first fired at block 209 versus 212, a 3.84 s difference. It fired twice versus eight times. On call02 both methods fired once at 234. The original scene still showed a green cast and a shirt color shift. Stable also had a slightly larger boundary change than early on call02.
- **Speech motion needs further work.** On call07 the first above-threshold mouth sample came 40 ms into the first active burst versus 360 ms with early and 0 ms with control. The opening span fell from 0.5002 to 0.4194 versus control, a 16% reduction. On call02 the corresponding span fell from 0.3937 to 0.3583. The two new portraits were above the mouth threshold on 14.32% and 3.30% of silent frames. These numbers do not establish perceived speech or lip-sync.
- **Compute.** 795 measured generation calls across 720 control blocks and 75 additional candidate blocks. All 520 previously archived control comparisons passed. The earlier known-failure branches were read from the matching archive. The candidate's block p95 was 548–549 ms rounded on the two failures. Shared-prefix timings include detector work for each active arm. No measured evaluation block exceeded 1,280 ms. There was no second model pass for any single trajectory.
- **Display smoothing.** On the stable runs, the additional screen filter reduced peak brightness changes from 13.60 to 9.02 on call02 and from 13.39 to 10.19 on call07. On call03 and call04 they went from 3.46 to 3.13 and from 4.56 to 2.49. It had little effect on the largest single-frame changes.
- **False alarms.** The early detector fired on one of six mild synthetic changes. Stable fired on five. Both detected both severe synthetic fades before the traces crossed half brightness. These are detector-only simulations on the two intact controls. Any nonzero sample disables both rules, including low-level background noise.

## Next decision

Require independent evidence of image collapse before restoring history. Test whether loss of local contrast or clipped shadow area distinguishes failed generation from a normally lit dark scene. Check mild changes, real pauses with residual audio and new unmodified failures before considering deployment. Keep manual ratings of color, head motion, mouth onset and continuity separate from brightness scores.

## Question

Can we keep an earlier, still-usable history when the renderer fades over several blocks? The original early trigger compared only the first four and final two frames of a single block. In the Brick room stress replay, much of the brightness had already been lost when it fired.

## Frozen experiment

The new rule holds one reference video latent for a continuous stretch of exact digital silence. It starts from the previous history and the mean of the first four frames. At least four blocks must elapse before a refresh. A refresh requires a change within the block of at most two brightness levels and a final level at least 97% of the reference. Refreshing replaces the latent with the current one and moves the brightness reference one eighth of the way to the new level. This avoids averaging multiple poses into one latent.

If the decline exceeds five levels inside a block or the final two frames average less than 90% of the reference, reuse the saved latent for the next generation. Reset the detector when any sample in the current 32 ticks or seven lookahead ticks is nonzero. The renderer's audio, random state, position, prompt state and starting context must match the paired control. Decode from the actual preceding video. Never replace a displayed block or render it twice for the same trajectory.

| Portrait | Noise seed | Silent interval | Why it is in this test |
| --- | ---: | ---: | --- |
| call03 | 170914 | 102.4 s | Dark scene, new long replay |
| call04 | 170915 | 102.4 s | Light scene, new long replay |
| call07 | 170911 | 64 s | Previous failure of the rejected outer correction |
| call02 | 170912 | 64 s | Previous failure of the original joint renderer |

The additional portraits had appeared in short experiments. These long sequences and seeds are new. All four trials use the same underlying repeated audio excerpt, with silence inserted at block boundaries. The two new trials have a 12.8 s lead-in after warm-up. The known failures retain their 256 s lead-in. All four include another 12.8 s after silence. These are matched simulations, with no independent speaker replication, human ratings, FaceTime, transport or phone measurements.

## Measurements

- Preserve 512×384 BF16, two steps, the frozen adapter and fixed random seeds. Evaluate only the ticks kept at 24 FPS. The decoder produces 25 native ticks per second. Trigger decisions use all 32 native frames, subsampling spatially every eight pixels. The controls are hash matched. Identical trajectories share rendering until they diverge.
- Count frames below 32 and 64 as in the first experiment. After seeing the naturally dark scene, add a separate descriptive count below half the median luma of the first silent block. This extra metric never changes the trigger.
- Measure the largest mean RGB difference across a block boundary, divided by elapsed native ticks. Measure within-block differences separately. A smaller number alone cannot establish a natural transition.
- Use static face landmarks on raw displayed frames. Track inner-lip separation divided by mouth width. Report gaps above 0.08, missing measurements and the span of mouth opening during 21 native ticks from the first audio above −46 dBFS after silence. A crossing at zero can include a mouth that is already open. This is a motion proxy with no ground-truth first-word timing.
- For the candidate, run the previous smooth display filter separately starting at the silent interval. Compare full-resolution grayscale mean against the median of the first 1.28 seconds of unfiltered silence. Contrast is the difference between the 95th and 5th grayscale percentiles sampled every four pixels. The display adjustment never feeds back into generation.
- Test detector sensitivity offline by multiplying mean brightness on the two new intact controls by a time-varying gain. Start at 13.12 s. Simulate 8% and 15% declines over 16 s, a 6% decline over 320 ms and a 90% decline over 8 s. Stop counting at the first alert. This checks whether a reset would be requested. No synthetic lighting change was passed to the model.

## Replay

Use the [private replay setup and runner](AUTO14_REPLAY.md) with the earlier two, a14rate, a14guard and a14fade outputs in place. Run these commands from research/chertavatar. Pick a fresh output location with those prerequisites and about 12 GiB of additional free space. The supplied runner refuses to overwrite previous jobs. The scorers can also follow a running job if launched separately.

```bash
gpu a14prospect replay/auto_prospect.py
cpu a14prospect-sc replay/auto_prospect_score.py a14prospect
cpu a14prospect-vis replay/auto_prospect_visual.py a14prospect
python auto_prospect_report.py "$OUT"
python auto_prospect_stress.py "$OUT"
python auto_prospect_screen.py "$OUT"
python -m unittest test_auto_prospect
(cd replay && python -m unittest test_auto_watch)
```

Keep all media, raw traces and private source assets out of Git. Read the private chart with the matching CSV. The stills show the unchanged, early and stable trajectories from top to bottom. Columns are the start, the next block after the first stable alert or the midpoint, the control minimum, near the end, and two speech frames. They are selected for comparison and need not be in time order.
