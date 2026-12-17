# Audio timing and articulation

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 14. Can we recover the missing audio rows?

A 40 ms tone sweep through the frozen encoder put most of the feature energy for input tick 19 near row 13 of the 32 audio rows. With only three lookahead ticks a 16-tick window cannot observe tick 19. The next window starts committing at row 16. A portion of that signal may miss **both** committed feature intervals. We can examine this separately from the necessary future audio for articulatory motion discussed in [Hallo-Live](https://arxiv.org/html/2604.23632v1). Its asynchronous approach trains a model. Here the existing time-indexed cross-attention from [LTX-2](https://arxiv.org/abs/2601.03233) lets us test a narrower intervention with frozen weights.

**Predeclared comparison.** Use [CPU encoding](../../phase4/context_probe.py) to perturb one 40 ms interval at a time, then study four recorded waveforms in four alignments, three blocks around the restart and both halves. Measure error against each corresponding row with the complete 32+7 input. Compare the camera model's normal 16+7 control, 16+3 with ordinary zero padding (`omit3`), reading the encoder four rows earlier (`delay3`) and also moving the cross-modal rotary coordinates 160 ms earlier (`retime3`). The latter two read rows 35 through 66 after the 32-tick input history, instead of 39 through 70. Only those rows change. The signal sent to playback is identical. The two time axes use independent embedding caches. Both run the same CUDA graph.

Use the existing 32 paired restarts, same random draws and separately scored 8 screened and 24 stress restarts. Accept a shorter configuration only if it preserves the joint control's coverage and all four error counts, with ≤5% higher median 400 and 800 ms error, ≤5 ms higher mean absolute offset in the independent sync model, no late halves, ≥90% of all three movement amplitudes, ≤5% more worst and typical seams and brightness step, ≥95% detail, at most 0.5 MUSIQ loss on either portrait, no more than 5% higher p95 compute. Check that rotation brings timing closer than the earlier rows alone. The scheduling benefit in Experiment 13 would still need an actual queue and audio test.

**Feature check.** In all 32 interior probes the maximum response was at the perturbed tick minus six. For ticks 19–22, the first sixteen rows contained 92.4%, 84.5%, 66.7% and 29.9% of the squared feature response to that probe. Using only three future input ticks changes rows 12–15. The pooled RMS error divided by RMS contrast to silence was 0.642. With zero future ticks, the error started at row 9 and the ratio was 0.799. Earlier indexing brought that residual to zero **against the corresponding earlier rows** across all 96 windows. No future speech was predicted. [Tone response](../../evidence/phase4/influence.csv) · [Speech results](../../evidence/phase4/context.csv) · [Rows](../../evidence/phase4/vectors.csv)

### The shorter context failed its first check

On the 32 restart trials in Experiment 14, moving to earlier rows without changing their clock increased mean absolute SyncNet offset from 50 to **135 ms** on the eight screened starts and from 18.3 to **133.3 ms** on the stress set. Time correction brought these to **45 and 20 ms**. It also reduced false openings from 26 to 13 on the screened starts and from 124 to 114 on stress starts. Omitting the rows without compensation raised stress false openings to 161. Changing the coordinates made timing much closer to the original.

However, on the screened recording with time correction, head excursion fell 13.7%, shoulder excursion fell 11.8%, and the worst join increased from 4.27 to 5.41. The stress brightness step rose 8.7%. Median pair service was within a millisecond of control. The 160 ms shorter input budget could help a scheduler, but none of these alternatives passed the motion and appearance criteria. The four offsets repeat speech. There are only four recordings.

## Experiment 28. How many rows can we move without changing motion?

The earlier-rows control in Experiment 14 changed sync. Matching the cross-modal time of those rows recovered most of the offset. Now keep that clock correction and test 200, 160, 80 and 0 ms right context. The encoder input always comprises observed audio and explicit zero padding. All four comparisons use their own cache of positional rotations. Test each against another concurrent 280 ms control and require its RGB, latent and random-state hashes to match the first study. Shortening context never advances speech relative to the picture.

Use exactly the same screened/stress speech, timing, image, movement, deadline and texture thresholds as Experiment 14. The four additional variants are exploratory. If one or more pass, take the shortest passing context to a separately seeded confirmation. In the absence of a pass do not optimize settings against individual clips. The 200 ms comparison is selected in advance for private viewing.

All four candidates finished on time, with p95 block service 480–482 ms versus 480 for the control. None cleared both speech and appearance. Counts below are repeated samples and starts under the same eight combinations of recording and portrait.

| Right context | Screened opens | Stress opens | Missed active on stress | Screened mean absolute offset | Largest screened join |
| --- | ---: | ---: | ---: | ---: | ---: |
| 280 ms | 26 | 124 | 5 | 50 ms | 4.27 |
| 200 ms | 28 | 129 | 2 | 50 ms | 4.99 |
| 160 ms | 16 | 146 | 4 | 45 ms | 4.32 |
| 80 ms | 27 | 115 | 6 | 35 ms | 4.27 |
| 0 ms | 18 | 108 | 9 | 30 ms | 5.56 |

Zero right context actually brought the smallest mean absolute offset. Median head motion on the screened recording dropped by 15%, however, and the worst join rose by 30%. The 160 ms version preserved head motion and gained 0.105 / 0.198 paired median technical points at 512 / 640. Stress openings increased 18% and its median p95 brightness step rose about 11%. Do not select a context by best sync alone. [All measures](../../evidence/phase4/screen_cases.csv)

## Experiment 53. Can the head and mouth read different times?

[The Attention Triangle](https://arxiv.org/html/2609.03586v1) describes a route for information to return from sound to video through successive cross-attention layers. [Synchrony-aware sparse attention](https://arxiv.org/html/2608.15522v1) asks which interactions carry synchronization. The shared audiovisual position embedding in our frozen checkpoint offers a way to test spatial timing without a second denoising run. The shared embedding changes both directions, so this cannot identify a purely one-way effect.

In experiment 14 correcting the audio coordinates recovered much of the phonetic timing. Head and shoulder motion fell. Can we leave articulation at the corrected time while allowing the other regions to respond a little later? Keep the original 120 ms lookahead trial with four earlier audio rows and a four-tick correction, alongside the 280 ms control. Require the input, seed, latent and RGB checks of *both* controls to match the earlier runs. From the initial portrait [mark nine mouth cells](../../phase3/regions.py). Move the audiovisual position of the other 183 cells in each current group back by two ticks, preserving their duration, spatial position, reference coordinates and self-attention. The waveform and playback clock stay fixed. Cache each altered embedding separately. No extra model invocation.

The primary [regional setting](../../phase4/regional_clock.py) is `lagBody`. Reverse the sign, move the reserved cells three rows up, or give all cells the same adjustment as negative controls. Apply the previous short-context criteria on all 32 replays. To credit the regional mechanism specifically, require the primary to pass, recover both head and shoulder motion relative to `retime3` and beat the area and uniform controls on first-word error without worse mean absolute sync offset in either group. Even a pass still needs dynamic prompt and streaming tests.

**Some movement recovered. Speech and appearance failed.** On the first recording the joint, shortened and body-delayed settings gave head motion of 0.492, 0.425 and 0.476 and shoulder motion of 0.070, 0.062 and 0.071 respectively. Absolute sync error was 50, 45 and 30 ms. Missed openings were 0, 0 and 1. On the stress recordings the same rows gave 5, 5 and **11** misses and 124, 114 and 120 open ticks during silence. The primary also lost on first-word error on the first recording to both the displaced mask and the uniform delay. All 1,896 packets were on time. Block p95 was 480 ms for joint and 481 ms for `lagBody`. Across six settings none passed all the checks. Different conditioning times can affect movement even with a frozen model. A fixed mouth area does not isolate articulation from the rest of this backbone.

## Experiment 77. Can a local signal estimate replace future audio?

Try five and six lookahead ticks without retiming any rows. Repeat three and seven as controls and test two alternative completions at three. The reflection arm mirrors 160 ms of observed audio. The periodic arm searches for a similar past window at lags of 120 to 800 samples at 48 kHz. Require normalized correlation ≥0.65 and a minimum energy, otherwise leave zeros. Both fade quadratically to zero. Only the visual encoder sees this prediction. The caller and committed PCM history still get the measured audio. [Signal code](../../phase4/continuation.py) · [Decisions](../../PHASE4_RUN.md)

**Reject all five shortened inputs.** The zero-padded three-tick control reproduced the earlier full frame and history digests on all starts. No half was late across the 948 timed blocks. Each recording appears at four offsets on two portraits. The 32 measurements repeat the same conversations.

| Future input, completion | False openings screened / stress | Missed activity on stress | Median word error on stress | Head / shoulder on stress | Mean absolute sync error on stress | Block p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 280 ms, unchanged | 26 / 124 | 5 | 0.0788 | 0.426 / 0.064 | 18.3 ms | 479.4 ms |
| 240 ms, zeros | 23 / 143 | 2 | 0.0832 | 0.404 / 0.064 | 21.7 ms | 479.7 ms |
| 200 ms, zeros | 48 / 124 | 2 | 0.0814 | 0.388 / 0.063 | 21.7 ms | 478.8 ms |
| 120 ms, zeros | 20 / 161 | 3 | 0.0876 | 0.389 / 0.053 | 25.0 ms | 480.6 ms |
| 120 ms, reflection | 35 / 155 | 4 | 0.0878 | 0.375 / 0.056 | 25.0 ms | 480.3 ms |
| 120 ms, pitch | 23 / 109 | 2 | 0.0997 | 0.343 / 0.055 | 20.0 ms | 479.3 ms |

The 200 ms input raised the 95th-percentile brightness step from 0.0781 to 0.0843 on the hard group. The periodic method beat zero padding on the count of false openings in that group, but increased median first-word error about 27% versus full context and reduced head motion by 19%. This rules out the tested repeated-wave and padding policies across every half, leaving room to ask whether changing only the first half can contain that error. [All comparisons](../../evidence/phase4/screen_cases.csv)

## Experiment 2. Where does the listening cue act?

[PAGE](https://arxiv.org/html/2610.13301v1) separates face and body guidance. [DiTCtrl](https://arxiv.org/html/2412.18597v1) uses spatial masks to direct attention when conditioning changes. Neither supplies pretrained guidance for this checkpoint. Our [test](../../phase3/interval_cues.py) varies which **video queries** read a second, cached quiet text projection inside the middle 16 layers. Ordinary self-attention can propagate any change beyond those queries. There is no face paste, pixel mask or second denoising run.

**Short pauses.** Retain the [same offsets and noise](../../phase3/notes/speech.md) as the preceding 32-start replay. Change only quiet 320 ms intervals inside a speaking or onset packet. Compare zero, full, nine cells over the supplied mouth, nine shifted upward, the other 183, and full mouth plus half weight outside. Require the base and full treatments to repeat prior results. If the upper control is equally effective, the result does not support mouth-specific routing.

Check the screened phrase and three stress recordings separately. Relative to zero, require at least 50% fewer false openings, no more than one extra opening per 100 closed samples compared to full guidance, no extra missed speech or closures, 90–115% of median head, shoulder and mouth movement, and at most 5% higher median 400 and 800 ms gap error. Allow at most a single 40 ms offset step in eight starts on average. Keep p95 render time within 5% of zero with no missed halves. We chose these thresholds for engineering tests. Their relation to perception is unknown.

**Long pauses.** After six fully quiet packets, locate a closed mouth on the preceding decoded frame and freeze that location for the rest of the pause. If there is no valid anchor the spatial change stays off. Compare nine nearby cells, the displaced nine, a 25-cell lower-face region and the inverse of the nine against ordinary listening and the full middle-band cue. Use the [same quiet-mouth criteria](../../phase3/notes/motion.md#separate-solver-passes-and-depth) on both 48-block replays and require the original controls to reproduce. This is distinct from improved eye contact. Check motion when speech resumes.

All runs use private inputs. Numerical checks can disprove a proposed improvement. They cannot establish viewer preference or visual naturalness. The working demo, model weights, 24 FPS publication cap and 4:3 geometry are unchanged.

### Where the cue changes the mouth

The [short panel](../../evidence/phase4/short.csv) covered 192 renders from two portraits, four recordings and four offsets. Both prior controls reproduced exactly at all 32 starts. All six treatments used the same graph with both reads, so this isolates spatial routing. Cost versus the ordinary one-read graph must be measured separately.

| Quiet projection | False openings, screened / 102 | Other recordings / 580 | Absolute onset error, screened / other (ms) | First 400 ms error, other | Block p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 12 | 140 | 105 / 185 | 0.08085 | 494 |
| All active positions | 3 | 49 | 70 / 90 | 0.08732 | 494 |
| Nine near mouth | 4 | 51 | 75 / 90 | 0.08946 | 494 |
| Nine above | 12 | 140 | 105 / 178 | 0.08224 | 496 |
| All except nine near mouth | 11 | 136 | 100 / 175 | 0.08550 | 495 |
| Full near mouth, half elsewhere | 3 | 50 | 70 / 92 | 0.08358 | 494 |

The nine queries recovered 8 of 9 avoided openings on the screened sample and 89 of 91 on the others. Giving the same cue to 183 other positions recovered just 1 and 4 respectively. This supports a specific effect of **where** the cue is read. It does not show a 21× speedup. The experiment evaluated both attention reads for every active query and blended afterward.

Only two of the eight screened starts improved. Both were on the same portrait. On the other 24 starts, ten improved, eleven tied and three worsened. The aggregate early-mouth count masks that variation. Three treatments passed every screened check. On the harder recordings all three failed the speech-shape screen. With the nine near-mouth queries the median 400 ms error grew 10.6%, although missed active events fell from five to two. Those inputs already had source warnings. That counterexample limits how far we can generalize the gain. It cannot quantify the effect on real speech quality.

## Experiment 36. When to relax the mouth cue

The nine locations from experiment 2 may hold the lips too tightly just before a word starts. Use the original intervals and the original threshold. Vary only the gain of the second text read inside those nine cells. A quiet eight-tick interval gets 0.5 or 0.75 throughout, or 0.5 only when the next seven observed ticks contain speech, or 0.5 only when those ticks have no detected speech. Both time-dependent versions otherwise use gain one. Never introduce another lookahead tick.

The last two arms form a two-by-two comparison with the full and half-gain controls. Only 20 of the 90 eligible quiet intervals have detected speech immediately ahead. Keep all seven arms including both original controls. Require the earlier full spatial hashes and use exactly the same screens on both groups. These are development clips. An apparent winner still needs different audio, motion and a continuous test before deployment.

The initial follow-up on brief mouth controls timed out in the launcher after 211/224 cells. The incomplete run is excluded. The new bound is 2,400 s for a complete fresh run at the same settings.

**The full repeat finished with 224/224 cells.** The spatial control reproduced all 32 original clips. At full strength on the nine cells, there were 4/102 quiet openings on the cleaner speech and 51/580 in stress conditions, down from 12 and 140. Halving the cue only before speech gave 5 and 50. Halving it elsewhere gave 6 and 77, identical total counts to always halving. The three-quarter cue gave 5 and 56. Larger totals when we eased the cue away from the onset suggest most of its closure benefit occurs during the sustained pause.

None of those settings met the joint quality tests. The onset-only change left the stress median absolute word error at 0.089 versus 0.081 for the original prompt, beyond the 5% tolerance. All seven methods met their half-block deadlines. The p95 pair time was 503–506 ms. [Events and speech shape](../../evidence/phase4/ease_short.csv) · [Timings](../../evidence/phase4/ease_short_speed.csv)

## Experiment 55. Are the false openings sustained?

The count of aperture threshold crossings treats a one-frame event like one frame of a prolonged opening. The timing of actual human visible movements relative to sound varies with the gesture ([Schwartz and Savariaux](https://pmc.ncbi.nlm.nih.gov/articles/PMC4117430/)). Measure uninterrupted excess on the visible clock and report both sides of a pause. The cut is an edit boundary. A threshold crossing next to it does not prove that a specific human would find the movement inappropriate.

In [episodes](../../phase4/episodes.py) keep the same visible reference samples with normalized aperture at most 0.08. Do not count the first 120 ms after speech. A frame covers 40 ms, 80 ms when the next sample is skipped for the 24 FPS cap, truncated at the cut. Stop at missing data or a nonquiet reference. For this descriptive analysis, report runs lasting at least 160 ms and vary the *prediction* threshold from 0.05 to 0.11. Also track the ten source ticks before the pause, including any mouth openings missed there. These post hoc measurements do not override prior failures.

| Condition on 32 aligned restarts | Flagged / 682 | Total ms | Runs ≥160 ms | ms in those runs | Longest ms | Open samples missed before the pause |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary dynamic prompts | 152 | 6,160 | 9 | 4,560 | 1,520 | 8 |
| Cue above mouth | 152 | 6,160 | 8 | 4,360 | 1,520 | 9 |
| Cue outside mouth | 147 | 5,960 | 9 | 4,360 | 1,520 | 9 |
| Nine cells at mouth | 55 | 2,200 | 2 | 400 | 240 | 12 |
| All cells during eligible quiet intervals | 52 | 2,080 | 1 | 200 | 200 | 10 |
| Nine cells plus portrait phase | 56 | 2,240 | 2 | 440 | 240 | 10 |

For the mouth cue, all 2,200 residual milliseconds lie near the edges. The first 120–400 ms after speech accounted for 1,000 and the last 200 ms before the cut for 1,200. With the combined treatment the count fell on 12 trials, tied on 14 and rose on 6. The reductions at the five thresholds were 114, 108, 96, 94 and 60 samples. Removing the two largest reductions at 0.08 leaves 40 of 96. Removing any one recording leaves 43–97. The extra measure points to a specific control location. It also shows why a silence-only score could reward less articulation.

## Experiment 56. Can an earlier closure spare the last word?

Compare the original prompts, nine-cell mouth cue and all-cell cue with three [mixed-interval variants](../../phase4/closing.py). Keep the exact PCM and the usual seven observed future ticks. In either group of eight ticks, require at least one of the first six ticks to be at or above −42 dBFS and the last two ticks plus the following seven below −48 dBFS. For this one group add one quarter of the listening condition at the mouth. Compare with half strength and with the same quarter strength above the mouth. Retain the usual mouth cue on completely quiet groups. The quarter-strength mouth arm is the primary test.

Require the same controls and half as many false openings or fewer on each set, with the speech, motion, timing and display checks of experiment 47. Permit up to 5% lower detail and at most half a MUSIQ point loss in the paired median overall and on either portrait. Also require no increase in missed open samples in the last 400 ms of speech and at most a 5% increase in median last-word error, independently on both sets. Finally require less time in runs of at least 160 ms than the mouth cue alone. These are tightly matched development tests.

The [extra cue](../../evidence/phase4/open_runs.csv) acted at 36 mixed groups per applicable arm. None passed. On the screened recording it cost two additional pre-pause opening samples on Studio desk. On stress tests, first-word error rose from 0.081 to 0.097 with the quarter gain. Moving that control above the mouth did not improve sustained quiet time relative to the mouth cue alone. All 1,920 halves met their deadlines. The visible openings around the threshold can be subtle. In particular an automatic miss is not evidence that the viewer could identify a lost syllable.

| Condition | Flagged / 682 | Sustained ms | Pre-pause misses | Block p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 152 | 4,560 | 8 | 494 |
| Mouth only | 55 | 400 | 12 | 494 |
| Full area on silent groups | 52 | 200 | 10 | 495 |
| Mouth and quarter on mixed ending | 49 | 360 | 14 | 495 |
| Mouth and half on mixed ending | 46 | 320 | 14 | 495 |
| Mouth and quarter above | 54 | 400 | 11 | 496 |

## Experiment 61. Can we protect the word by leaving its onset alone?

In experiment 55 all **four additional** missed end-of-word samples occur in recording 3. The 97 fewer false-open samples split as 8, 53, 37 and −1 by recording. The cue activates during 28 onset and 38 speaking windows. Only 24 have both latent groups quiet under a nonquiet prompt. An onset window can straddle a word, and the first word can in turn affect future motion through the saved features. No source tells this controller which group is a real word.

[EmbodiedHead](https://arxiv.org/html/2604.17211v1) separates speaking and listening at the level of conditioning. Keep the ordinary onset prompt unmodified. During an established speaking prompt, [let the quiet read operate](../../phase4/closing.py) only in a silent eight-tick group. Compare with restricting it further to full 16-tick quiet packets and with moving the same mask above the mouth. Require the old full videos and ending states of the ordinary and always-eligible arms on 32 identical starts. Validate the exact number of activations against the prior event log. Test the existing first-word, motion, alignment, detail and deadline rules of experiment 56, including at most half as many false openings in each stratum. Also require no additional pre-pause misses, at most 5% extra pre-pause error in either stratum and at least 75% lower total sustained quiet-error time than ordinary. This is a diagnostic on known errors. A winning rule would need independent speech.

**Result.** The full-strength cue applied on 90 quiet latent groups. `holdStart` applied on 62 and `wholeRest` on 48. All 160 starts completed with warm, compiled inference and zero thermal count changes. The earlier failed warmup, before any scored start, had mistaken a parent method named `arm` for a configured condition. It is now a separate field covered by a startup test.

| Prompt schedule | Open frames out of 682 | Episodes ≥160 ms, summed | Misses before pauses out of 140 |
| --- | ---: | ---: | ---: |
| Ordinary | 152 | 4.56 s | 8 |
| Always eligible | 55 | 0.40 s | 12 |
| Protect first words | 85 | 1.76 s | 8 |
| Move the protected cue up | 154 | 4.60 s | 8 |
| Whole packets only | 101 | 2.40 s | 8 |

The primary reduced sustained errors by **61.4%**. This missed the 75% goal. Openings fell from 12 to 5 on the screened recording but from 140 to 80 on the others, ten over the limit. The movement, alignment, runtime and technical quality tests passed. Block p95 was 506.0 ms against 506.7 and the median paired MUSIQ change was zero. The four extra missed samples with the unrestricted cue all came from the third recording, one at each offset. Every changed start had only one affected onset group. This suggests separating the two directions of the transition. [Episode records](../../evidence/phase4/open_runs.csv)

## Experiment 62. Which denoising evaluation controls the last word?

[Routed Forcing](https://arxiv.org/html/2609.30963v1) varies training supervision by region and noise stage. Our [solver experiment](../../phase4/solver_cue.py) instead asks whether a frozen sampler responds differently to the same conditioning in two evaluations. Their reported distillation results cannot predict this effect. The second evaluation in our two-step sampler still starts at σ = 0.909375. The first starts at 1.0. Equal numbers of interventions need not have equal influence.

Use the same nine visual sites, two groups per 16 ticks, prompt eligibility, text bank, audio, 16 layers, sampler, and 32 replay starts as experiment 55. Give each evaluation its own fixed mask address in the CUDA graph. Reproduce both untreated and full mouth-cue images and final state. Put the cue only on the second pass (`secondLip`, primary), only on the first (`firstLip`), half strength on both (`halfEach`), or only on the second pass at nine displaced sites (`secondUp`). This changes the cross-attention mixture without touching samples or their timestamps.

Apply all the onset, pre-pause word, silence, image, motion and response deadlines of experiment 61. Also require a larger total reduction in sustained excess than either displaced or first-pass conditioning before crediting *second-pass mouth placement*. Report the equal nominal weight comparison separately. The same development subjects appear in all the arms. This separates two sources of model behavior and cannot establish human preference.

[Recorded episodes](../../evidence/phase4/open_runs.csv) cover four recordings × two portraits × four starts. Each arm generated 32 clips. Total the duration of erroneous openings lasting at least 160 ms at threshold 0.08 across the matched clips. Count missed pre-pause *samples* at 140 reference-active ticks. This is a geometric error count. The track of spoken words is unedited.

| Visual text routing | False open ticks | Sustained duration | Pre-pause misses / 140 |
| --- | ---: | ---: | ---: |
| Control | 152 | 4.56 s | 8 |
| First solver pass | 112 | 2.88 s | 9 |
| Second solver pass | 60 | 0.64 s | 11 |
| Second pass above mouth | 158 | 4.84 s | 8 |
| Half on each | 83 | 1.60 s | 10 |
| Both at full weight | 55 | 0.40 s | 12 |

**Strong region and pass dependence, no eligible change.** The second pass reduced the primary duration by 86%. Eight starts improved, 24 tied, none got worse. The absolute saving ranged from 2.56 to 4.64 s over the five thresholds, with 5.92 → 1.72 s at 0.05. The second pass beats the first pass, a spatially shifted cue and splitting equal nominal weight across both steps. The three extra misses all came from recording three on portrait 07. The stress first-word error rose from 0.0808 to 0.0907 and the original panel brightness step rose from 0.0930 to 0.0989. The movement and timing screens passed (509.05 versus 507.43 ms per 32 at p95, no late halves). These results suggest testing a targeted training change before using the cue for every pause.

## Experiment 66. Apply the onset cue only on the way out of a word

In experiment 61 a second prompt applied to a quiet group at onset can affect the last word even though that prompt reads only quiet rows. Compare the first and second groups separately. The audio detector can act on the clock already in the packet. Each application is restricted to the same nine locations and the same layers as before.

[The proposed ramp](../../phase4/closing.py) leaves quiet groups preceding a word alone during onset. For a silent second group following a non-silent first, it counts consecutive quiet 40 ms ticks at the end of the first. Four or more allow full weight. Fewer scale it proportionally. The quarter increments represent one tick of a half-group. This is a design choice informed by the first four recordings. No labels enter the renderer, and no extra future samples are collected. Preserve the old behavior once speaking is established.

Compare ordinary generation, applying full or half weight on every eligible onset tail, and this ramp. Require identical control videos, placement in all 32 matched starts and identical output to the word guard where the two rules agree. Freeze the experiment 61 acceptance tests. Require lower final-word misses than full weight and fewer sustained errors than protecting the entire onset. Only prefer the adaptive ramp over the simpler constant half if it reduces sustained time with no extra misses. This is a development test, even though each result is rerendered.

[Across the original 32 starts](../../evidence/phase4/open_runs.csv), total false mouth activity lasting ≥160 ms was 4.56 s untreated, 0.24 s at full strength, 1.20 s at half and **0.24 s with the ramp**. The 94.7% reduction applies only to sustained events. The ramp changed the duration on eight starts, with 24 ties. Total false-open time including shorter events went from 6.16 to 2.16 s. The duration for the ramp at aperture thresholds 0.05, 0.065, 0.08, 0.095 and 0.11 was 0.80, 0.56, 0.24, 0.20 and 0.20 seconds. At 0.08 only recording two at shift four on Brick room still had a sustained event. The 32 starts repeatedly use four recordings. Three have source-quality warnings.

**Reject for promotion.** At full, half and ramp strength there were 10, 9 and 9 missed final-word samples respectively versus 8/140 on control and onset protection. The one new miss for the ramp is recording three, Brick room, shift four at PCM tick 19. Its mouth gap was 0.09873 reference, 0.08238 control and 0.07079 treatment. This counts a 40 ms visual observation just before the annotated pause. The word remains in the audio. Holding the source labels fixed, the counts for control versus ramp at 0.075, 0.08, 0.085 and 0.09 were 8/9, 8/9, 11/11 and 11/11. Do not change the threshold to qualify a candidate.

The first 400 ms after the pause matter too. The stress median opening error rose from 0.0808 to 0.0927 (14 worse and 10 better paired starts, median paired change +0.0006). On the screened recording median p95 brightness change rose from 0.0930 to 0.0996. The ramp met the specific comparison against full, half and protected onset and passed the movement, timing and technical image screens. Pair p95 was 508.66 versus 507.96 ms. All half-windows finished within the deadline.

[The paired cutoff check](../../evidence/phase4/tail_words.csv) keeps all 140 eligible final-word observations fixed. Leaving out each of the four source recordings in turn gives a 91.8–100% drop in sustained false openings at 0.08. One recording contributes no sustained events even in control. These are four sensitivity checks on the development panel. They are too few independent examples to justify a population confidence interval. The [trade-off plot](../../evidence/phase4/closure.svg) shows which sequences account for the difference.

## Experiment 73. Is the reduction visible after encoding?

A mouth held open and a mouth articulating words can both exceed an aperture threshold. Re-evaluate both sides of the exact [review movies](../../phase4/review.py) from experiment 66. These are already compressed side-by-side H.264 copies, with the publication cap applied. They are separate from raw generator pictures and FaceTime output. Keep all 32 starts and the same source labels, including the three less reliable recordings. Score each displayed crop independently twice, once in its original orientation and once reflected. Never concatenate the two halves before running landmarks.

Recompute time in sustained openings and final-word misses with the original aperture threshold and the same visible instants. Measure actual change between consecutive displayed frames as well. Use two tests in the quiet intervals and during the 400 ms on each side of the pause. First, RMS change in aperture per 40 ms. Second, pixel change in a fixed lower-face window after registering only the eye corners and nose, using the cheek patches to estimate global lighting change. Report the cheek change as a control. Give every starting position equal weight. Evaluate the pause interior separately from visible speech.

Require at least 75% less time in sustained openings, no new final-word misses, at least 20% less quiet movement in both measures and at most 5% loss in either movement measure during speech. Check both orientations independently. A failure cannot overturn the rejection in experiment 66. Pixel movement is sensitive to registration error, background, expression and codec changes. Neither reading supplies a human rating.
[Measurements after encoding](../../evidence/phase4/pause_pixels.csv) cover 9,288 displayed crop measurements, counting both orientations and both arms. At the original threshold, unflipped sustained openings fell from 4.72 to 0.36 seconds, and mirrored openings from 4.84 to 0.40 seconds. Pre-pause misses rose from 8 to 10 and from 8 to 9 out of the same 140 observations. Both orientations reject the change.

| Treatment divided by control | Gap movement | Mouth pixels | Cheek pixels |
| --- | ---: | ---: | ---: |
| Pre-pause, straight | 0.999 | 0.990 | 0.994 |
| Pause, straight | 1.001 | 0.958 | 0.966 |
| Restart, straight | 1.017 | 1.015 | 0.994 |
| Pre-pause, reflected | 0.995 | 0.993 | 0.993 |
| Pause, reflected | 1.025 | 0.959 | 0.960 |
| Restart, reflected | 1.029 | 1.029 | 0.978 |

The **amount of opening and the speed of opening give different answers**. A stable open smile costs duration but has little motion. A mouth can close completely and reopen just before speaking, reducing duration while increasing speed. In recording three at shift 20 on Brick room, a sustained opening went from one second to zero. RMS movement at the same time increased from 0.0063 to 0.0085 per tick. A reduction in the threshold count cannot establish a better listener.

### Where does the movement come from?

Follow-up after seeing the results. For each displayed step divide squared change in aperture by elapsed model ticks, then sum. The final six ticks before the annotated restart account for 66.9% of this energy in the unflipped control and 73.4% in the treatment. The mirrored shares were 70.9% and 77.5%. Only pairs inside the original pause mask contribute, so the last three ticks before the restart are already excluded. Recording four alone contributes 72.9% and 69.3% respectively in the straight view.

Looking only from six ticks after the pause starts through seven ticks before the restart, at least five pairs per clip remain. The aperture movement ratio fell to 0.550 unflipped and 0.521 reflected. The fixed mouth patch ratios were 0.931 and 0.935. These are exploratory subintervals selected after the overall failure. They cannot replace the original test.

**Reference timing matters.** Search from 280 ms before the return of speech for two consecutive displayed apertures above 0.08. The reference crossed at −120, +40, +80 and −160 ms on the four recordings. The result depends on the gesture. A rule that prohibits all visible preparation until speech will be late on two. In recording four the median crossing for both versions was −240 ms, a lead of 80 ms relative to the reference. Across 32 starts, the count at least 120 ms earlier than reference fell from 13 to 4 in each orientation, with two equivalent late errors. However, **nine controls were already open at the left edge**. Over the 23 pairs with observable crossings in both arms, mean absolute timing error fell only from 78.3 to 74.8 ms straight and 90.4 to 87.0 ms reflected. At 0.095 the straight-view paired comparison even reversed (69.2 to 72.3 ms). This supports closing lingering openings more than retiming natural articulation. In the table of per-clip observations, `reference80` and `return80` are bins from the start of that search. Subtract seven and multiply by 40 for signed milliseconds. The two orientations are repeat readings of the same encoded video.

## Experiment 78. Which layers need the mouth cue?

Test four groups of four layers and one group of eight against the complete 16-layer policy from experiment 66 and ordinary generation. Layers are zero based. Each branch reads the same prompt projections and nine spatial cells on each denoising step. A dedicated mask in GPU memory sets unused layer groups to zero without re-capturing the graph. Only the correction changes. No speed claim can follow from zeroing a mask. [Layer assignments](../../phase4/depth.py) · [Criteria](../../PHASE4_RUN.md)

Both repeated controls matched all 64 prior raw renders. At a mouth aperture of 0.08, the 32 starts gave the following totals. A sustained opening here is a run of at least 160 ms of displayed opening during a nominated pause. The activity check counts individual pre-pause ticks where the reference mouth was clearly open.

| Blocks | Sustained opening, ms | Retained reduction | Pre-pause misses | False openings, screened / stress | Render p95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 4,560 | — | 8 | 12 / 140 | 495.7 |
| 16–31 | 240 | 100% | 9 | 5 / 49 | 499.8 |
| 20–27, primary | 3,320 | 29% | 8 | 10 / 109 | 496.1 |
| 16–19 | 4,600 | −1% | 8 | 12 / 141 | 494.7 |
| 20–23 | 4,080 | 11% | 8 | 12 / 133 | 496.6 |
| 24–27 | 3,480 | 25% | 9 | 11 / 116 | 494.9 |
| 28–31 | 600 | 92% | 9 | 6 / 55 | 494.5 |

Reject the primary. Blocks 28–31 retained 3,960 of the 4,320 ms gain. The extra miss there and in the full intervention came from the same sample in recording 3 on portrait 07 at shift 4. Reference aperture was 0.0987, ordinary generation 0.0824, all 16 layers 0.0708 and the last four 0.0697. This single threshold crossing warrants checking the edge for an audible error. The waveform never changed. None passed the joint speech and appearance checks. See the [event counts](../../evidence/phase4/open_runs.csv) and [paired screens](../../evidence/phase4/screen_cases.csv).

## Experiment 81. Does the exit ramp transfer to other faces?

The previous pause measurements came from only two portraits. Cross all four recording sources with each of the ten reference images, two new seeds per combination and offsets +6 and +22. Eight inputs are new to this correction. They have been used for other experiments. The four speech sources are unchanged. [Fixed design](../../phase4/generalization.py) · [Paired evaluation](../../phase4/general_report.py)

Ablate the ramp, move its nine spatial cells above the mouth or add the upper-face color correction. The source recording defines which frames have a closed mouth in the quiet interval and which are eligible for missed articulation. Use the same display clock as experiment 66. An open smile can count as an error. Look for a consistent decrease in sustained openings without losing active speech, and report the displaced control as well as the two development portraits. Noise must stay shared within a row. The color correction is applied to the decoded picture alone, so the final sound and video latent states must agree with the plain ramp.

The 320 clips cover ten faces, four recorded transitions, two phase and seed combinations and four methods. The held-out group changes portrait only. The recordings were used in development. All figures below use these eight portraits and the displayed clock. Each row pools 32 trials per arm.

| Shift | Treatment | Sustained open, ms | Shorter open, ms | Missed active / final | Median absolute onset error | Head / shoulder ratio | p95 pair, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +6 | Unchanged | 6,200 | 1,120 | 21 / 25 | 120 ms | 1.000 / 1.000 | 507.52 |
| +6 | Mouth | 2,200 | 1,200 | 23 / 25 | 80 ms | 0.976 / 0.972 | 508.14 |
| +6 | Above mouth | 6,120 | 960 | 20 / 25 | 100 ms | 0.994 / 1.016 | 510.47 |
| +6 | Mouth and color | 2,200 | 1,240 | 22 / 25 | 80 ms | 0.976 / 0.972 | 509.39 |
| +22 | Unchanged | 5,240 | 640 | 13 / 26 | 160 ms | 1.000 / 1.000 | 505.30 |
| +22 | Mouth | 2,560 | 840 | 11 / 26 | 160 ms | 1.012 / 0.988 | 507.35 |
| +22 | Above mouth | 4,920 | 920 | 11 / 24 | 160 ms | 0.997 / 0.993 | 507.56 |
| +22 | Mouth and color | 2,600 | 800 | 11 / 26 | 160 ms | 1.010 / 0.986 | 506.59 |

**The local change reduced sustained opening time by 58.4% across the two runs** (11.44 to 4.76 s of 56.32 s labeled quiet). Above the mouth the total was 11.04 s. The reduction at +6 was 64.5% and at +22 it was 51.1%. The first and last active samples have the same aggregate counts of misses, 34/512 and 51/280, but this conceals opposite changes on the two phases. The +6 group had two more misses near the start of speech, both in recording four on portrait 06. At two of these displayed positions the measured mouth gap went from 0.091 to 0.073 and from 0.107 to 0.076. Adding only a color change also moves these estimates. A threshold is an imperfect measure of articulation.

The per-portrait totals for unchanged → mouth, in ms, were 01 3,040 → 720, 03 720 → 320, 04 160 → 160, 05 1,960 → 600, 06 0 → 0, 08 160 → 160, 09 1,400 → 680 and 10 4,000 → 2,120. At all five thresholds (0.05–0.11), both runs showed a decrease. At 0.095 the second run missed the 50% target (4,360 → 2,200 ms). At 0.11 the first panel had four more missed final-word samples. The development faces had 2.64 → 0.68 s of sustained opening, but gained a missed first and final sample at +22. Do not use these offsets to tune a threshold.

No rendering half exceeded 640 ms across 3,200 halves. Speech alignment confidence, technical scores, timing and median relative motion cleared their margins. The original shoulder measure was available for only 28/32 clips per panel and arm, although all displayed face landmarks were available. Experiment 89 reports a separate measurement. **Keep the closure finding. Reject deployment under the original criteria.** [Outcomes](../../evidence/phase4/portrait_turns.csv) · [Timing](../../evidence/phase4/portrait_service.csv) · [Predeclared margins](../../PHASE4_RUN.md)

## Experiment 82. Does the correction survive a paced call?

[Put the ramp in the serialized renderer](../../phase4/play_cue.py) and give it the same receipt and packet deadlines as the control. The stage uses an already captured graph and an independent immutable quiet bank. A failed render clears pending control weights. An ordinary turn still uses the service's 16-tick request plus seven ticks of context. Score three prerecorded responses at eight phases and eight cancellations per setting. All three arms pay for the second attention read, including the zero-mask reference. Any comparison with an earlier unmasked graph is a separate run.

[Reconstruct the audio](../../phase4/play_cue_score.py) using the recorded attributions to check the transmitted samples. Align every displayed video tick to the corresponding audio, excluding the one hidden frame per 25 source ticks. Restrict paired comparisons to ticks shown in all three methods. Clearly active ticks have RMS at least −42 dBFS. Quiet ticks require the current and two adjacent ticks to stay below −48 dBFS after at least one active tick. Count internal quiet ticks separately when followed by active audio. The visual measure is an acoustic proxy. Even a perfectly spoken consonant can require the lips to close.

**Reject.** The exit ramp removed 13 of 131 open readings in the 374 jointly visible quiet ticks. Ten of the 24 pairs improved, 12 tied and two worsened. The gain comes from the tail. Inside real pauses, the count rose from 95 to 96 in 182 ticks. The upper-face variant lost 12 active openings. All 14 opening checks passed for each variant, but that only covers the start of speech.

| 24 [turns](../../evidence/phase4/spoken_turns.csv) per arm | First sound median / p95, ms | Median hold, ms | Active open / 1,639 | All quiet open / 374 | Inside / 182 | Largest cut hold, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero mask | 3,260 / 4,020 | 476 | 1,419 | 131 | 95 | 37.6 |
| Exit | 3,260 / 4,156 | 505 | 1,420 | 118 | 96 | 43.6 |
| Exit and upper face | 3,320 / 4,156 | 507 | 1,407 | 124 | 94 | 42.1 |

The marked arithmetic median stayed at 3,420–3,540 ms. Explanation moved from 4,060–4,180 to 4,076–4,196 and 4,140–4,260 ms. The retrieval answer is unmarked. Schedules sample different phases of three identical recordings. The p95 is descriptive. All 72 regular turns reconstructed the exact expected audio. The exit arm still produced two short waits outside the spoken interval (30 and 32 ms) on turns with 198–223 ms collector pauses. On the [24 cuts](../../evidence/phase4/spoken_cuts.csv) the mute was clean, but the last old picture still lasted up to 700 ms from the cut in every arm. Correcting a quiet region does not flush a committed stream. [Aligned ticks](../../evidence/phase4/spoken_ticks.csv) · [Scoring](../../phase4/play_cue_report.py)

## Experiment 84. Does the effect continue into the last third of the model?

The previous experiment stopped at block 31. Extend the same four-block comparison to blocks 32–47 and repeat the original, full and 28–31 comparisons within that graph. Also test the word guard from [decision 9](../../PHASE4_RUN.md) at 28–31 and 16–31. The guard can only turn the intervention off for a silent second group if a previous active tick ended within 160 ms of that group's start during an onset. A later speech interval retains the original rule. No change reaches the audio output. [Code](../../phase4/depth.py)

All 288 replays completed. The three repeated arms matched the earlier final states and pictures. The nine sites at 28–31 accounted for **91.7% of the decrease** with 16–31. The last four bands on their own barely changed the result. This result applies only to the quiet text read. The last blocks could affect other properties.

| Blocks | Sustained quiet opening, ms | Missed final-word samples / 140 | Stress opening error on return |
| --- | ---: | ---: | ---: |
| None | 4,560 | 8 | 0.0808 |
| 16–31 | 240 | 9 | 0.0927 |
| 28–31 | 600 | 9 | 0.0893 |
| Each later band separately | 4,480–4,600 | 8–9 | 0.0809–0.0821 |
| Guarded 16–31 | 1,200 | 8 | 0.0883 |
| Guarded 28–31 | 1,480 | 8 | 0.0838 |

The guard at 28–31 recovered the extra miss and brought return error within 5% of control. It retained only 71.3% of the full reduction, below the required 90%. Its screen brightness step rose from 0.0930 to 0.1030. No treatment passed all speech and appearance checks. The measured p95 of both halves together was 505 ms for guarded 28–31 and 508 ms for control. All nine arms still ran the wide graph. Experiment 87 tests whether physically removing unused reads helps.

[Runs by cutoff](../../evidence/phase4/open_runs.csv) · [Speech and appearance](../../evidence/phase4/screen_cases.csv)

## Experiment 85. Are we recovering an advantage the original model already had?

Repeat the phase grid of experiments 78 and 84 with the full 32-tick generator. Use automatic prompts and the forced speaking prompt with both four and two denoising evaluations. The latter also uses the fixed trained adapter. Keep our existing 512 × 384 preprocessing, BF16, audio, portrait initialization and asset versions. This is the unsplit path of the project's worker. We use it as a local control for the new design. Reproducing the paper's complete system and quality benchmark would require a separate test. [Registered design](../../PHASE4_RUN.md)

**The split is faster and gives fewer long openings during silence. The four-step worker moves its shoulders more and preserves the last word better.** These are 32 short paired starts per arm across four recordings, two portraits and four offsets. The input spans 39 versus 23 ticks, including seven ticks of right context. That is 1,560 versus 920 ms of input before a first output can be computed from a new window. We did not measure savings on a live call.

| Steps and prompt | 32 ticks p50 / p95, ms | First output p50, ms | Long opening, ms | Active misses / ending misses | Mean absolute lag, ms | Head / shoulder | MUSIQ 512 / 640 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 automatic | 902 / 932 | 902 | 10,160 | 7 / 7 | 32.5 | .446 / .114 | 61.57 / 57.06 |
| 4 speaking | 902 / 927 | 902 | 8,280 | 3 / 13 | 40.0 | .436 / .128 | 61.24 / 56.91 |
| 2 automatic | 547 / 559 | 547 | 7,880 | 7 / 8 | 36.3 | .545 / .085 | 60.71 / 56.13 |
| 2 speaking | 546 / 563 | 546 | 6,040 | 2 / 13 | 33.8 | .486 / .073 | 60.89 / 56.15 |
| 2 split | 495 / 508 | 310 | 4,560 | 5 / 8 | 27.5 | .460 / .067 | 61.31 / 56.60 |
| 2 split with full ramp | 495 / 503 | 310 | 240 | 5 / 9 | 27.5 | .477 / .071 | 61.32 / 56.61 |
| 2 split with guarded 28–31 | 497 / 505 | 310 | 1,480 | 5 / 8 | 27.5 | .452 / .073 | 61.28 / 56.60 |

The 1.82× speed ratio compares 160 whole windows per arm. No unsplit window exceeded 1,280 ms. No split half exceeded 640 ms. Peak allocated memory in this run rose from 40.35 to 53.46 GiB with the split test graph. These times include the decoder. The lag is the minimum-distance offset in the local sync test, averaged in absolute value. Automatic four, automatic two and split gave mean match distances 9.66, 8.95 and 8.51. Their median return errors were .107, .098 and .090. Their last-word errors were .054, .060 and .068. The separate active and ending misses refer to different time ranges. The head and shoulder figures are within-study motion proxies. Less motion can come from smoother lighting or an unnaturally still person.

| Aperture threshold | .050 | .065 | .080 | .095 | .110 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sustained opening, 4 automatic, ms | 12,920 | 11,440 | 10,160 | 8,960 | 8,200 |
| 2 automatic | 10,000 | 9,160 | 7,880 | 7,160 | 6,560 |
| 2 split | 5,920 | 5,360 | 4,560 | 4,320 | 2,800 |
| Full ramp | 800 | 560 | 240 | 200 | 200 |
| Guarded 28–31 | 1,920 | 1,640 | 1,480 | 1,280 | 1,000 |

At .080, sustained opening fell from 1,800 to 320 ms on the screen recording and 8,360 to 4,240 ms on the three stress recordings. The ramp reduced the four split totals of 320 / 2,600 / 1,640 / 0 to 0 / 240 / 0 / 0. But final-word misses on stress rose from 2 in four automatic to 5 in the split and 6 with the ramp. On recording 3 alone those counts were 2, 5 and 6. The screen-only result (5 / 3 / 3) would have hidden the regression. Keep both references for longer checks.

[Control costs](../../evidence/phase4/origin_speed.csv) · [Clip metrics](../../evidence/phase4/origin_cases.csv) · [Threshold counts](../../evidence/phase4/origin_runs.csv) · [Matched analysis](../../phase4/origin_report.py)

## Experiment 87. Verify the depth result on a separate clock

Repeat the comparison on four fresh shifts, changing both the render order and the noise seeds. In the first run, all variants share the same 16-layer graph, varying which text contributions they use. These include an equal-area intervention away from the mouth and a policy that checks the next seven ticks for voice before applying a correction. A second graph physically removes all extra reads outside 28–31. Measure the actual code paths and check whether the bytes stay the same. [Design](../../PHASE4_RUN.md) · [Layer control](../../phase4/depth.py)

**The four layers transferred part of the effect, with no practical speedup.** Total time in quiet mouth openings lasting at least 160 ms at 0.08 follows. Each recording aggregates two portraits and four timings. Noise, timing and order changed, the people and audio did not.

| Source | Ordinary | All 16 layers | Guarded 28–31 | Same area above mouth |
|---|---:|---:|---:|---:|
| 1 | 640 ms | 0 ms | 0 ms | 680 ms |
| 2 | 1920 ms | 600 ms | 600 ms | 2040 ms |
| 3 | 1960 ms | 480 ms | 840 ms | 2040 ms |
| 4 | 1600 ms | 1040 ms | 1400 ms | 1600 ms |
| Total | 6120 ms | 2120 ms | 2840 ms | 6360 ms |

The full change reduced sustained opening by 65.4%. The four layers reduced it by 53.6%, recovering 82% of the full gain. Both miss the 75% reduction rule and the smaller version misses the 90% retention rule. All arms missed 5 of 138 speech ticks just before a pause. The two guards each reproduced the unguarded pixels on all 32 starts, so this panel supplies no evidence of protection. Omitting the last quiet group near speech left 3920 ms. The upper-face control did worse than ordinary, consistent with a location effect. During the difficult cases the smaller correction raised the brightness step from 0.0633 to 0.0654.

Physically narrowing the graph reproduced the full RGB, state and noise fingerprints in all 96 matched clips. Across 152 blocks per arm the guarded median changed from 492.64 to 491.30 ms while ordinary changed from 492.05 to 491.37 ms. The guarded p95 went from 504.16 to 506.57 ms. No half was late. Sampling an intervention at fewer layers barely moved the cost of the full network. One early warm-up stopped on a missing guard name before any scored work. Binding the methods before warm-up fixed it. The fresh offsets produce 152 blocks per arm, accounted separately from the older 160-block grid. [Episodes](../../evidence/phase4/open_runs.csv) · [Block timing](../../evidence/phase4/screen_speed.csv)
