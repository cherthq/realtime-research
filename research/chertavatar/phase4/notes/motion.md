# Pose, expression and natural pauses

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 30. Do we measure the same eyes when we flip the image?

A gaze change can come from the avatar or from the estimator. For each of five runs (four portraits) use the exact same 1,920 decoded control pictures, one every 160 ms. Re-estimate all landmarks on horizontally flipped pixels, reverse the horizontal coordinate in the local eye frame, and measure displacement from the correspondingly flipped warm-up image. Include the five reference images in the test, for **9,605 paired inputs**. Exclude a closed eye in either orientation from the iris score. The original orientation must reproduce all prior measurements. The outputs are distances in eye widths for iris, distance between the outer eye corners for head bearing, and mouth widths for lip separation.

| Quantity | Agreement across flips | Agreement on silent intervals | Valid on both sides |
| --- | ---: | ---: | ---: |
| Lip separation | 0.984 | 0.957 | 100% |
| Eye opening | 0.940 | 0.932 | 100% |
| Head bearing | 0.844 | 0.699 | 100% |
| Iris offset | 0.704 | 0.751 | 95.4% |

Each number is a median over the five trajectories. Agreement is the correlation of the two centered measurements, using both signed coordinates for position. A fixed error in the starting frame cancels in this statistic. [Paired measurements](../../evidence/phase4/bearing.csv) · [Calculation](../../phase4/bearing_report.py)

**The anchor mattered most on Brick room.** On this seed, median iris distance was 0.040 in the original and 0.093 after the flip. Replacing the last warm-up frame with the median of open eyes in all eight warm-up frames brought those figures to 0.019 and 0.026. The p95 absolute difference fell from 0.079 to 0.032. Using the actual input photo as the anchor yielded 0.054. Across all five runs the eight-frame anchor helped three and increased disagreement on two. It leaves the trajectory and within-clip scatter exactly the same. Use both orientations with the multi-frame anchor as a sensitivity check. Treat small one-view changes as inconclusive. Neither the estimator nor the comparison establishes whether a caller perceives eye contact. [Reference sensitivity](../../evidence/phase4/openings.csv)

## Experiment 31. Is there a compact signal for expression in the video code?

[InterFaceGAN](https://genforce.github.io/interfacegan/) finds linear directions in a GAN's latent space. [FactorPortrait](https://arxiv.org/abs/2512.11645) separates expression, pose and viewpoint in a trained portrait model. Neither implies that a direction in a frozen video autoencoder can change one of those traits in isolation. First test if those changes can even be *read* across different generated portraits.

Use the 960 unmodified blocks from experiment 16. Read four 128-channel code maps per block and the eight corresponding expression measurements from both orientations in experiment 30. Average each successive pair of samples, then difference adjacent averages within each clip. A blink invalidates just the corresponding iris target. Derive fixed pooling masks from the open-eye median during warm-up. The nose mask is centered between the eyes and mouth. Do not track using the scored images.

* Fit a ridge regression with a fixed penalty of 0.18 after scaling each channel by its training RMS. Transfer to the fourth portrait, rotating the test portrait four ways. The same audio recurs, so the test isolates a portrait change and cannot show transfer to new recordings.
* Compare with a whole-map average, an upper-left patch and labels circularly shifted by 73 codes per training clip. Also fit on the same portrait's first half with a gap of 16 codes before the test portion. These comparisons all use the same number of channels.
* Score the fraction of squared error removed compared with predicting no change. Require the selected region to beat zero, the shifted-label control and the corner on all four transfers, with median fraction ≥0.10 and better than whole-map averaging. Preselect eyes for lids and iris, nose for pose and mouth for lip separation. **Only a pass justifies testing an intervention.** A successful regression could still use a correlate of a movement, or a feature describing motion elsewhere in the picture.

The fit uses existing generated controls only. It neither trains AvatarForever nor sends any images out of the research host. [Probe](../../phase4/features.py) · [Audit](../../phase4/feature_report.py)

**Readout result.** None of the regions passed the transfer test. Here a negative score means the predictor did worse than predicting zero change. Each cell is the median over four portraits, except the count column.

| Quantity | Same face, later time | Transfer | Shifted labels | Whole frame | Transfers beating zero, wall and shifted labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lip separation | 0.523 | 0.053 | 0.007 | 0.008 | 2/4 |
| Iris offset | 0.101 | 0.115 | −0.059 | 0.005 | 3/4 |
| Eyelid gap | 0.414 | 0.274 | −0.127 | 0.045 | 3/4 |
| Head turn | 0.395 | 0.108 | −0.059 | 0.123 | 4/4 |

The head-turn result lost to whole-frame averaging. Do not treat a direction in the 128-dimensional map as a shared causal control. [Probe scores](../../evidence/phase4/readout.csv)

## Experiment 34. Does motion move out of the probe, or does the readout depend on the portrait?

The first study gave a promising same-portrait fit but no reliable mouth predictor on a new face. Compare [four masks](../../phase4/personal.py) for *changes* in mouth aperture. Keep the opening center fixed, follow the last detected mouth from a fully completed prior block, widen a fixed mask and track an unrelated corner. Apply the same weights to both maps in each difference to avoid mistaking movement of the mask for movement of the mouth.

The target is always the last 463 differences after an unused 16-code interval, including on the transfer test. Train on three other portraits’ first halves or on 32, 128 or 480 initial codes of the same portrait. Also compare fitting the residual of the foreign predictor and shifting the early labels by a quarter. Use the same ridge penalty throughout. Only try manipulating the video codes for a **calibrated** portrait if fitting the fixed local mask on the first 128 codes gives positive held-out gains against zero, wrong time and corner on all four, with a median reduction of at least 20% in squared error. This requires 40.96 seconds of prior synthetic output. A held-out time slice of the same recording cannot establish generalization to new speakers, utterances or natural faces.

On the matched test interval, a 128-code fit reduced median squared error by 40.2% versus 2.9% for the cross-portrait fit. It **increased** error on Brick room by 27.9%. Following the earlier mouth location still increased its error by 25%. Brick room moved farther from the warm center (16.3 pixels median versus 5.7–7.1 pixels), but the moving mask did not rescue it. Of the four faces, only three passed. No code edits were authorized by this result. [Calibration controls](../../evidence/phase4/personal.csv)

A control also showed why long replays are a dangerous training signal. Shifting the training labels by one quarter in the 480-code fit leaves a median score of 0.288. The [fixture](../../phase3/waveform.py) repeats every 20 codes except for an inserted silence. This shift is **120 codes**, or six exact cycles. Include a seven-code control and freeze all readout coefficients before replaying four other recorded inputs on the same portraits, restarting from the same openings. Never difference the end of one recording against the beginning of another. These recordings have been used in other experiments. They are separate from the readout fit.

The [different-recording test](../../evidence/phase4/other.csv) produced **positive** gains against predicting no change on each portrait with the 128-code fit, from 17.3 to 38.7%, median 32.7%. Median for the unadapted cross-portrait fit was 15.3%. Both shifted controls were worse on each face. At 480 codes the median wrong-time control still predicted 15.7%, versus −14.6% when shifted seven codes. Calibration can transfer to another utterance on these images, even though the long continuation of Brick room still failed. The readout is a diagnostic of generated motion. Predicting the movement already in a latent supplies neither a target for correct articulation nor a direction guaranteed to change it.

## Experiment 42. Can the listener intervene only when needed?

On the last 208 sampled images of the long pause, Studio desk (02) crosses an opening threshold of 0.08 mouth widths 123 times. Multiple sampled pictures can belong to the same event. Brick room (07) has zero such samples. The always-on nine-cell listener brings both to zero. Studio desk head motion falls from 0.415 to 0.254 and shoulder motion from 0.108 to 0.069. Brick room head motion falls from 0.272 to 0.131. Eye displacement on Studio desk increases. At restart the mouth still moves and no half misses its deadline. The motion gate rejects this fix.

[EmbodiedHead](https://arxiv.org/html/2604.17211v1) introduces explicit listening state. [MoCoTalk](https://arxiv.org/html/2605.08050v1) learns to route condition streams. Here the control signal for the frozen attention comes from a previously generated image. Apply a [short burst of regional text conditioning](../../phase4/feedback.py) only after six quiet packets. The alarm uses the measured opening divided by mouth width at the end of the previous packet. Nothing in the call identifies the test portrait or the time of the problem to this controller.

Compare 1 or 3 intervals at full strength, 3 at half strength and a periodic single interval every eight. The first three are triggered at 0.05. Lapses in face tracking drop the intervention. Any observed speech, including lookahead, disables it. Include measurement time and require the baseline and continuously conditioned pictures, latent and random states to reproduce. Require unchanged output before the first action. Test the same late, restart, motion and gaze limits as experiment 2 on both portraits. Report sensitivity to the use of an image-based mouth detector at both decision and evaluation. A lower aperture statistic alone cannot qualify this intervention.

**Result.** No policy passed both portraits. On call02 the triggered three-interval correction (`dwell`) cut late opening samples from 123 to eight of 208. Restart and timing passed. Median head motion fell from 0.415 to 0.303 pixels and shoulder motion from 0.108 to 0.080. Median iris speed rose from 0.015 to 0.021. The same rule never activated on call07, where the control already had zero detected openings. Half strength retained more movement but left 67 opening samples. Every variant met its timing screen. [Behavior](../../evidence/phase4/pulse_behavior.csv) · [Timing](../../evidence/phase4/pulse_cost.csv)

**Check for detector bias.** The [mirrored pass](../../evidence/phase4/pulse_mirror.csv) found 128 and eight openings on call02. The separate lip-region pixel-change metric fell from 9.39 to 5.82 while the skin control went from 5.87 to 4.61. Triggered control reduced motion outside the mouth too. Neither these 208 late samples nor the flipped views are independent people. The evidence supports a real change in the pictures. It does not establish a natural-looking listener.

## Experiment 58. Which motion actually happens during a pause?

The forced gap and the measured pause are different. A [48 kHz source check](../../phase3/voice_clock.py) compares each 1,920-sample slice against two frozen activity records. Nonzero PCM defines the strict silence edge. A −42 dBFS RMS floor picks out the stronger parts of speech. Each internal tick lasts 40 ms, independent of the display cap. The 24-block recording contains an injected blank at [256,384), but it has contiguous **digital silence from 183 through 416** (9.36 seconds). The first higher-energy tick after this is 418. Only six such ticks fall in the original [392,424) restart measurement. The mismatch matters because this test is about the first visible articulation. For 36 blocks the strict gap is [343,577) and for 240 it is [2560,3841). The old inserted-gap counts remain available for comparison. Other waveforms need their own checks.

An open mouth by itself can just be a smile. [Chandrasekaran et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2700967/) found rhythmic variation in mouth opening and acoustic speech envelopes. Use the 2–7 Hz band as a diagnostic, without assuming that movement proves speech. Measure the gap between the inner lips in units of mouth width, its mean absolute change per tick and RMS in that band with a Hann window and weighted mean removed. Compare the central 112 ticks of the original blank [264,376) to a phrase at [420,495), repeat on a centered 75-tick quiet window to match lengths, and check the other silent intervals excluding 8 ticks at each edge. Measure head and shoulder motion separately. Repeat the speech range only on energetic ticks and measure the first 32 ticks from the real restart. These measurements describe the existing 10-portrait recordings, with just one utterance pattern.

**Before and after encoding.** All five selected baseline portraits met the same two conditions on the mirrored coded track. The tenth portrait stayed above 0.08 on all 112 quiet frames but its quiet-to-phrase RMS ratio was 0.026 raw and 0.037 on the mirrored coded track. The eighth was above threshold on 41 raw frames, with ratios of 0.327 and 0.251. On the selected five, portrait-aligned starting noise removes 123 raw false openings yet raises median paired quiet RMS by 22% and reduces head and shoulder motion by 38% and 39%. It also loses 108 openings on the mirrored track while RMS increases 7%. These aggregate differences alone are enough to disqualify counting opens as the sole endpoint. The mirror uses the same detector family, with H.264 CRF 22 and mirrored images, at the internal 25 Hz before output decimation.

**Color estimates are also sensitive.** In experiment 35, coded portrait 06 has 97.38% of the control lip range on the energetic frames and 94.78% on the original wider measure. In experiment 26, coded portrait 03 shows the reverse, 92.92% and 101.54%. Retain the original decision and require the narrower check as well. Neither candidate passes both on all ten. All four five-minute color runs retain the added range check.

## Experiment 59. Reduce idle articulation without suppressing a smile

Use [two feedback rules](../../phase4/rest.py) at the last complete 16-frame boundary. Only consider a completely zero 23-tick input including the right context. Require the preceding half to have been quiet too. Read the prior mouth location and normalized gap on the last rendered image. The level-only rule asks for the alternate quiet text attention read for a gap of at least 0.05. The motion rule additionally requires a change of at least 0.025 in the last 120 ms. A lost observation resets the gate. No new parameters or image edits. Compare with no intervention on the same text engine and charge landmark calls inside the renderer. Require the same draws, all 240 control blocks and starting states as the previous ten-portrait test.

The baseline has five portraits with a threshold crossing and at least 0.10 quiet/phrase RMS (01, 02, 03, 05, 08). On that subset require the median of paired ratios for both quiet RMS and gap speed to be at most 0.75. Cross-check with equal durations, the other pauses and mirrored analysis after encoding. Require at least three of five to improve on both measures, no increased total opening count, no deterioration on the other five exceeding 0.01 absolute quiet/phrase ratio in the median and no interventions on the two near-still controls 07 and 10 for the motion rule during the central quiet window. Require median ratios of 0.90–1.15 for head and shoulder motion in the quiet window, energetic speech range and the actual restart. Also check the metrics for all ten. Reject missing mouth detections, a median loss exceeding 0.5 MUSIQ points or 0.005 source similarity, over 5% higher median brightness steps or seams, over 5% higher p95 time or missed half-window deadlines. Compare level-only as a mechanism control. Tuning and testing on the same portraits cannot establish generalization or preference.

With quiet10 on the first set of draws, the motion rule failed its primary screen (0.802 quiet RMS ratio). The simpler aperture rule passed the development screens. For the five preselected portraits, all five improved on both metrics. Median quiet RMS and speed ratios were 0.610 and 0.622, 0.561 RMS on the shorter matched window, and 0.615 and 0.601 on horizontally flipped encoded frames. This is not an independent replication. Median head, shoulder, active speech and actual restart ratios were 1.142, 1.014, 1.039 and 0.990. Across **all ten** the median RMS and speed ratios were 0.940 and 0.986. There were 248 fewer above-threshold ticks in the central pause. Other pauses were mixed (0.962 RMS raw, 1.415 mirror on the five). The aperture gate also fired three times on the near-still controls. It can treat a sustained smile as activity. Median paired MUSIQ change was +0.018, with no median source change. At 512×384, p95 over 240 pairs of halves per arm was 473.06 ms fixed, 492.29 ms aperture and 494.39 ms motion. No missed 640 ms halves.

**Independent starting noise check.** Freeze the aperture rule at 0.05, the motion rule at 0.025 change over 120 ms, the five IDs above, all ten portraits, script, schedule, balanced text banks and screens. Run `restseed` with seeds 3716598–3716607 in the same portrait order, including fresh initial warmups. Require a new starting image hash and new random stream on every corresponding control block compared to the original study. Require all arms within that run to share the portrait, starting state, PCM and draws, and match the unmodified control until first intervention. Test the original five as a fixed group even if their activity changes. Report all ten as well. Treat the two-seed check as a test of repeatability on these portraits and this recording only.

**Earliest change.** [Match each trigger to the same untreated time](../../phase4/resumption.py). Before the first intervention the raw lip-gap traces matched point by point. Over the next 16 ticks after the first aperture trigger the mean gap decreased on all nine exposed portraits, with median paired change −0.018 mouth widths. The stricter movement rule did the same on six of six. Neither the audio state nor the random stream changed in any of the 240 aperture pairs. The video history changed in 136. These matched effects cover the immediate transition. The naturalness of the whole pause still needs review.

Use the first 14 consecutive energetic ticks (560 ms) after each pause longer than two seconds. On the first ten trajectories the previous video state differed at 25 of 40 restarts. The 90th-percentile opening in this early window was under 85% of the control once and above 115% four times. None of the openings that reached 0.08 in the control fell below that mark. These bands measure sensitivity. They cannot tell whether the avatar said the right words. Keep them fixed on the second set of draws. [Paired measurements](../../evidence/phase4/rest_peaks.csv).

**Which part of the history carries the difference?** [From Diffusion to Real Time](https://arxiv.org/html/2612.18661v1) keeps a separately trained mouth expert outside the recurrent path. We can test the motivation for separating those paths even without an expert. Replay the two original histories and require the original video, terminal latents, sound and random-stream fingerprints at every block. At the four restart boundaries, cross the previous 4 video codes used for denoising with the previous 4 used to start decoding (including the previous overlap feature). Neither path gets any active mouth guidance in this half. Match the new two codes to the parent that supplied denoiser history. Never continue a hybrid. The counterfactual needs a second trajectory and is only a diagnostic.

Compare 14-sample gap trajectories from the two crossed renders to their own matched control. For each restart use the RMS change in opening from a fixed history, with the other pathway fixed. Count exact ties, and compare the two pathway effects on cases where the underlying history differs. Require double the median effect and a larger effect on at least 75% of those cases in each seed group before calling one pathway dominant. Repeat the comparison starting from the guided history. Report the residual interaction since paths can reinforce or cancel each other. Always report the number of matched restarts per seed group. A pathway swap can produce out-of-distribution transitions and cannot be treated as a serving feature.

**Independent starting noise result.** The original qualification did not repeat. On the previously active five portraits, the aperture rule had a median quiet/phrase RMS ratio of **1.000** and speed ratio **0.866** vs control, winning both measures on only two. Mirroring the coded pictures gave 1.000 and 0.834. The raw head movement ratio was 0.789 and the phrase movement ratio 1.160. Both missed their bounds. Across ten, RMS was 0.837 before encoding and 0.951 in the mirrored analysis. The count of openings fell by 179 raw samples, but the aggregate contains long episodes. Only three of the original five portraits triggered in the central window. The movement rule failed too. The aperture rule's p95 time increased from 472.9 to 492.8 ms per block, with no late halves. [New motion](../../evidence/phase4/rep_rhythm.csv) · [Interventions](../../evidence/phase4/rep_decisions.csv) · [Timing](../../evidence/phase4/rep_timing.csv)

Immediately after the first intervention at **any** pause, the average gap decreased on all eight exposed portraits (−0.0162 in the median). The stricter gate did so on five of five. Across 40 restarts, 27 inherited a changed video state. Four aperture-rule restarts gained over 15% in peak opening. None lost over 15%. In the earlier group one lost 22.3%. The immediate decoder response and the success of the complete feedback policy are different questions.

**Measurement repair.** The first exchange replay stopped at portrait 07 because the feedback worker rejected a face during scoring. Keep the guard intact for actual feedback. Rerun all cases with an independent scoring worker matching the original single-face aperture measurement. Record missing observations explicitly and reject incomplete exchanges. Require the same original block hashes and restart peaks.

**Which history changes the restart?** Across both runs, all 960 original block comparisons reproduced their motion latents, audio latents, random state and pixels. The crossed histories preserved the fresh codes from the selected generation path. Every restart was readable with the matched single-face scorer. The original peaks still matched the previous independently scored files within 0.00002. On the 28 restarts with identical histories, crossing paths did nothing.

| Seeds and intervention | Changed of 40 | Generation RMS | Decoder RMS | Combined RMS | Interaction RMS | Larger generation effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial, add guided history | 25 | 0.0321 | 0.0116 | 0.0294 | 0.0170 | 24/25 |
| Initial, restore control | 25 | 0.0322 | 0.0151 | 0.0294 | 0.0170 | 25/25 |
| Repeat, add guided history | 27 | 0.0308 | 0.0144 | 0.0306 | 0.0245 | 25/27 |
| Repeat, restore control | 27 | 0.0299 | 0.0170 | 0.0306 | 0.0245 | 25/27 |

RMS is the median per-restart root mean square change in normalized lip separation over 14 consecutive speech samples. Each line measures a different intervention. The two single-path effects are **not additive**. The motion history had the larger median effect all four ways, but the last ratio was 1.76×, short of the 2× criterion for dominance across both runs. The interaction in that run was almost as large as the motion effect itself.

![Aperture change when swapping one history at a time](../../evidence/phase4/history.svg)

**Exploratory time course.** Average the squared changes over both intervention directions within each restart, take the root and use the median over restarts for each portrait. Then take a median across exposed portraits, first over all 14 samples and again over the first and last seven separately. Over the whole period, the motion effect exceeded the decoder effect in 9/9 and 7/8 portraits. Over the last seven samples it did so in 9/9 and 8/8, with median effects 0.0249 vs 0.0064 and 0.0287 vs 0.0054. This suggests that overlap matters near the join while the generated motion carries more of the later change. These tests establish an effect of the earlier cue on subsequent motion. They do not tell us that every change is an error or that correcting only one path will improve the next word. [Per-sample readings](../../evidence/phase4/rest_paths.csv) · [Original measurements](../../evidence/phase4/rest_peaks.csv)

## Experiment 70. Can two motion samples fit inside one code?

[Factor Forcing](https://arxiv.org/html/2612.10571v1) uses learned approximations of pixel-space models on latents for training. [FlashLips](https://arxiv.org/html/2512.20033v1) separates speech motion control from image reconstruction. Here the question is whether we can **measure** two changes in a mouth before decoding it. These plain linear readouts have no teacher gradients. They cannot edit a face or establish whether the lips say the right word.

One code spans eight ticks, or 320 ms. Experiment 34 averages the two aperture samples in a code. A mouth that opens and closes can have the same average in consecutive codes. Score two signed differences separately, from the previous second sample to the current first and then from the first to the second. The labels are four ticks apart. Predict the two components from one feature change (current), two sequential changes (history), or a prior change only (stale). Hold the local pooling mask fixed. The pooled control predicts the two labels' average twice, using the same two changes as history. Also rotate the history targets by seven codes within calibration, away from the periodic input. No subsequent video is an input to prediction.

Use 128 calibration codes per portrait, no extra recordings, and the same ridge penalty and four portraits as experiment 34. Score the last 463 changes in the long call and four different recordings with two warm codes omitted **per clip**. Never subtract across clips. Withhold all generated test pictures until the fitting choices are fixed. Require history to explain at least 20% of squared change in median versus predicting zero on both sets, a median gain of ≥0.05 over current and pooled, a gain over shifted labels and stale input for **every** portrait, and positive scores on both time slots on every portrait. Assess the four recordings separately. A success here would only justify a motion diagnostic. An adjustment to the generator would require a new controlled test.

**The finer measurement failed on different speech.** Report the median over four faces, summing residual and target energy within each face before dividing. On the 463 later differences per face, history explained 38.1% against a static mouth, compared with 33.7% for current, 10.0% for pooled and 11.6% for stale input. The median paired advantage over current was 0.044. The first sample on one face was worse than predicting no motion (−0.026). The calibration speech repeats.

Across four other recordings (26 comparisons each per face), history explained only **1.6%**, behind current at 5.0% and pooled at 10.5%. Its separate median scores for each recording were −0.188, −0.240, 0.172 and 0.130. Both sets beat the mistimed and stale controls on all four faces. Predictability over repeated speech would be misleading evidence for a general mouth controller. [Paired sample scores](../../evidence/phase4/intratick.csv)

### Does a longer calibration substitute for different speech?

Keep the two time slots. Fit on three of the four short recordings and score the fourth, taking all four turns at holding one out. Repeat independently per face. These generated clips all restart at their portrait's opening and share random draws. They vary **speech** while holding the seed and person fixed. Check the same three recordings with their labels rotated across clips at the matching relative time. A time-only control repeats their mean two-value trajectory. An optional centered fit subtracts the training mean at each step from both features and targets and adds back the training target mean in prediction. This diagnostic requires a known restart.

The primary comparison uses 126 examples in each fit. Compare the first 126 differences on repetitive calibration with 78 from other recordings plus 48 from its start. Also try 478 repetitive examples and 78 examples from different speech alone. Exclude the test utterance from **all** predictors, including the time control. Only call the mixed fit useful if it beats repetitive (both counts), time and mismatched labels on every face, explains a median ≥20% of energy on the combined test, is positive in both slots per face, and is positive on at least three of four held recordings in median. This is a diagnostic reusing the same four recordings after seeing the initial failure.

[At matched sample count](../../evidence/phase4/crossvoice.csv), mixing speech raised median explained change from 1.6% to 29.4%. More repetitive samples alone reached 24.1%, and just the 78 different-speech examples reached 18.3%. The mismatched label, time-only and centered controls gave −25.3%, −21.4% and −6.6%. The mixed estimate was positive in median on all four held recordings and beat the same-size repetitive fit on all four faces. It lost to the long repetitive fit on one face. Another had one time slot at −0.003. **Do not pass the mixed readout.**

### Does the mouth occupy a different fraction of the probe?

The smallest picture of a face in the opening had a 47 px separation of the eye centers, compared with 74, 75 and 85 px. It also had the weakest mixed result. Try a mask width set only by this opening. Set one standard deviation to 3/8 of the distance between those centers in the averaged straight and mirrored measurements, divided by 32 pixels per latent cell. This keeps the width near the old 0.88 on the two medium faces. Include the same mask at the eye midpoint as a control. Cross the three masks with the earlier 126-row mixture and all 556 available training rows, still excluding all 26 samples of the test recording. Also test these fitted probes on the later long trajectory with no test-time adaptation. Four training folds give four predictions per long trajectory. Average scores within each portrait before reporting medians.

A scale explanation needs a gain over fixed size on the small face for both sample counts and speech tests and a positive median gain on other faces. A data-volume explanation needs higher combined median score for both speech tests with the full mixture and **no** face with a negative score in either time slot. Keep all outcomes. This is an exploratory interaction test, prompted by the preceding results.

[The full mixture passed the volume test for the lip region](../../evidence/phase4/facescale.csv). For the fixed mask, median explained energy climbed from 29.4% to 42.4% on other speech and 23.2% to 58.3% later on. The minimum across portraits and both time slots on different speech was only 2.3%. Scaling the width brought that floor to 14.6%, with a 42.2% median. The upper-face control had a −12.0% median there. The scaled mask gained on the smallest face for both training volumes and both evaluations. Gains on other faces were roughly zero, so there is no general mask-size win. These scores measure the readout. Avatar quality requires a separate evaluation.

## Experiment 71. Can a mouth predictor change a mouth?

[InterFaceGAN](https://genforce.github.io/interfacegan/) motivates checking whether changing a latent along a readout direction affects the target attribute. A good fit can also predict a side effect of some other motion. Test direction, spatial selectivity and cost separately. Use different initial seeds for every recording and portrait. Keep the original weights, both steps, exact audio, resolution and checkpoint sequence. Use the full fixed mask from experiment 70, the higher median on held speech. Freeze its calibration excluding each tested recording. The predictor never sees the new render in fitting.

In each of seven blocks per trial, intervene on the **last code** before decoding the final sixteen frames. The two output coefficients predict a change from the previous code and then a second change inside the current code. Their weights in the mean gap are 1 and 0.5. Project their weighted sum back into those 128 channels and the fixed spatial mask. Test both signs at 0.12 RMS in the strongest spatial cell. Use the same energy with a cyclic shift of 37 channels as a placebo. Keep predictions for the base. Decode the unaltered output again after all branches and require identical frames. Only unmodified state is carried into the next packet. These extra branches measure effects, with no claim of real-time throughput.

Measure both mirrors and the two sampling points in each code. Compare half the difference in aperture between positive and negative branches, averaged over the two points, against zero and the shifted control. For a usable direction require median ≥0.01 aperture ratio, ≥75% positive signed changes, positive median on every face and every recording, and at least double the median absolute sham effect. Report the preceding code and image changes outside the target. Keep the scale fixed. The final 16 frames are generated together, so symmetric decoder leakage into the preceding code is possible. Measure prediction again on the new seeds. No intervention is eligible to ship from this study alone.

**The direction changed the decoded face.** Of 112 matched contexts, the intended sign appeared in **96**, versus 44 with the shifted vector. Median half-difference was +0.0132 mouth widths vs −0.0009, or 4.7× the median absolute placebo response (0.0028). This passed the specified direction checks. Each portrait had a positive median effect (0.0099–0.0177), as did each recording (0.0112–0.0163). The signs of direct and mirrored estimates agreed in 83.0% of the real-direction cases. The median change was 0.0078 at the earlier sample and 0.0181 at the later one. Even the preceding code changed by a median 0.0011. Median absolute pixel change was 3.00 levels inside the mouth area and 0.197 outside it. Editing one location does affect surrounding pixels.

On the new seeds the calibrated predictors explained 27.1%–31.9% of change energy for the four portraits. A [copy and add](../../evidence/phase4/direction_cost.csv) cost 0.014 ms in the median of eight batched measurements. That omits the decoder, gate and validation. This establishes a usable direction for a blinded sign check at these fixed sites. Repeating the original decode preserved the unaltered output and endpoint. [Signs and placebos](../../evidence/phase4/direction_effect.csv) · [Transfer](../../evidence/phase4/direction_fit.csv)

## Experiment 72. Can one code control two moments independently?

Two speech events 160 ms apart share the same video code. For the final word before a pause, closing both moments could lose articulation. [InterFaceGAN](https://arxiv.org/abs/2005.09635) projects one facial attribute away from another in GANs. Apply the projection to **time** here. The architecture, latent representation and task differ. [Counterfactual Concept Edits](https://arxiv.org/abs/2612.08545) also raises a reason to check signs for individual subjects. A predictive direction can depend on the image.

At fixed history let `a` be the current-code coefficients for the early change and `b` be those for the second change within the code. The late gap then depends on `a + b`. Compare the two raw directions against the part of each perpendicular to the other. In a linear predictor the projection cancels the effect on the other sample. The VAE need not respect that constraint. Match all four directions at the same RMS as experiment 71. Decode both signs at every one of the 112 earlier contexts with the same order randomization and state verification. Check the unmodified frames, latent and prediction results against that experiment. Each comparison has a matching untreated decode. Use the shifted channel control from that experiment.

For each direction measure the half-difference of signed aperture on the intended sample, the neighboring sample and the preceding code. To call the edit selective require the original strength, sign, sham, recording and portrait checks on its own target. Also require a median absolute change on the neighbor at most half the target and reduce that neighbor effect by at least 25% against the raw direction. Report the early and late tests separately. Require both to claim independent control. These data test the hypothesis in the decoder. They do not measure final-word intelligibility or change any caller state.

**The decoder couples the two moments.** One run hit the thermal guard (0.406 s of software throttling) and was excluded. The complete repeat with extra time between blocks reproduced the controls. On 112 contexts per edit the [results](../../evidence/phase4/slot_effect.csv) were

| Direction | Median signed effect | Positive | Neighbor, median absolute | Sham on target | Meets strength | Selective |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Early | 0.0095 | 83 | 0.0156 | 0.0021 | No | No |
| Early projected | 0.0024 | 74 | 0.0053 | 0.0021 | No | No |
| Late | 0.0182 | 100 | 0.0094 | 0.0044 | Yes | No |
| Late projected | 0.0112 | 91 | 0.0063 | 0.0044 | Yes | No |

Projection reduced the late edit's footprint on the earlier sample by about a third, but its target effect shrank too. The unwanted change still measured 56% of the target, above the 50% limit. The early edit had more influence on the later sample than its own target even before projection. The smallest affected unit shown by these tests remains a whole code. Keep the word boundary untouched when testing sustained pauses.

## Experiment 74. Does the decoder direction work on a whole pause?

Freeze the single negative dose and channel-shifted control from experiment 71. [Apply](../../phase4/display_code.py) only to a copy of decoder input, replaying the same decisions over the overlapping codes. Never change history for the transformer. After encountering a tick above −42 dBFS, require two preceding, eight current and four following ticks all below −48 dBFS. Use only the 23-tick local input, with two remembered flags and four prior code decisions. Do not read a pause label, future PCM beyond the existing lookahead, model response, landmark or held recording during the decision. The complete axis was fitted separately for each tested portrait, excluding each tested audio file. Keep the new seed offset 1,926,203 for all arms. A dry input check finds no eligible group for recording 4 at these four start phases. Report it and require equality when untouched.

Require the same final latents, draw state, audio schedule and decisions across all arms, and no edits on unexposed clips. Compare 32 paired starts with the existing pause masks. For a positive result require at least 25% less accumulated time in sustained openings at 0.08 than both controls with improvement on both portraits and at two neighboring thresholds. Require no additional missed active samples on any start, no additional mean absolute sync error over 10 ms in either screened or stress group, and head, shoulder and mouth range between 90% and 115% of control in both groups. Keep at least −0.5 median paired MUSIQ change, at most 5% worse brightness or seam step, no late halves and at most 5% increase in block p95. Inspect individual cases and decoded video before inferring naturalness. This is a forward-only replay. A live checkpoint would also need the audio decision state at every rollback point.

**Reject.** The frozen decoder direction changed 24 starts and left eight unexposed. The transformer state and the input schedule remained identical. The guard checks passed but the primary outcome failed. At 0.08 the control, targeted edit and scrambled direction produced **8.48, 8.68 and 8.40 seconds** of sustained openings. Brick room went from 1.40 to 1.68 s and Studio desk from 7.08 to 7.00 s. At 0.065 the edit improved 10.08 to 9.40 s and at 0.095 it improved 8.04 to 7.24 s. Neither meets the declared margin.

An exploratory check of the edited ticks on Studio desk recording 2 shows why a small mean effect is inadequate. Of 123 eligible displayed samples, 108 were already over the threshold. Their median control aperture across all 123 was 0.152. The median signed change was only −0.006. A small decoder perturbation can move an aperture estimator without actually closing a persistently open mouth. [Duration by threshold](../../evidence/phase4/open_runs.csv)

## Experiment 89. Does missing shoulder flow indicate no motion?

An unmeasurable interval is different from one with low motion. The original tracker needs at least six reliable corners per shoulder after a contrast check and a forward/backward consistency check. A dark, nearly uniform shirt failed that test throughout all four recordings of portrait 03 in the first panel, even for the untreated renderer.

Repeat the readings on the same unmodified pictures. Use a 4-pixel grid in place of 7 and a power of 0.55 on luminance in the measuring code. Keep the person mask, optical flow, number of points and display clock fixed. This tests the combined measurement change. It cannot isolate which of density and contrast helped. Measure two artificial dark regions translating two pixels against a fixed textured background. Require the tracker to return missing for a blank input. The first attempt neglected to keep the previous frame’s region and stopped before writing a clip. The complete passes restart from the first record. [Second measurement](../../phase4/torso.py) · [Paired coverage](../../evidence/phase4/portrait_body.csv)

The known shift measured 2.00003 px per tick or 1.00002 over two ticks. Blank texture returned no reading. The +6 panel went from 2,014/2,304 shoulder estimates in the mouth arm to 2,303, and +22 from 1,995/2,280 to 2,280. The single remaining step had adequate texture but too few points survived the round-trip test. Median relative shoulder motion on jointly visible steps was 0.953 and 0.996, compared with 0.972 and 0.988 on the original smaller common set. Rank correlations on jointly measurable clips were 0.991 and 0.991 for the mouth arm. This helps separate a measurement failure from motion loss, without certifying naturalness or changing the original decision.

## Experiment 90. Persistence over repeated turns

The short shifted examples test the end of one word. Do the gains survive another turn? Replay the same 30.72 seconds on ten portraits without resetting between replies. Keep the clock from the original drift test. Verify every untreated block against the earlier decoded output before comparing the full exit ramp with a guarded four-block version and its displaced control. Score an ordinary decode and the same frames mirrored before landmark detection. Check both onset and pre-pause motion, including the end of the trajectory. Measure control reach on the actual input before reading results. [Protocol](../../PHASE4_RUN.md) · [Implementation](../../phase4/repeated.py) · [Measurement](../../phase4/repeated_report.py)

**The primary full ramp failed.** Across the eight transfer portraits and the same 30.72 s timeline, it reduced sustained opening from 43.08 to 24.96 s but increased missed active samples by 11, and the median brightness step grew 5.38%. The opposite reading missed 18 fewer active samples. Counting only the favorable orientation would reverse the conclusion.

**The secondary guard at 28–31 passed this panel.** Sustained opening fell from 43.08 to 28.28 s (34.4%) and from 43.00 to 29.60 s after reflection (31.2%). The displaced guard removed only 15.4 and 17.8% and added 20 and 15 missed active ticks. In the ordinary orientation, the four-block guard reduced apparent misses from 626 to 614 among 1,888 active samples. Early misses fell by nine but the last window added two (reflected, ten fewer early and one more late). The head and shoulder motion ratios were 0.913 and 0.969, median source similarity changed by −0.0007 and technical scores changed by −0.064 and +0.051. All 1,920 halves across the four paths met the deadline. Block p95 was 471.8 versus 471.6 ms. These are repeated observations on one sound track, with movement measured before compression.

Five transfer portraits improved, one tied and two worsened on each reading. Removing one portrait can reduce the saving to 24.0% or 20.5%, below the 25% target. Aggregate speech success also masks specific losses. On portrait 03 the ordinary reading showed 6.56 s less sustained opening but three extra end misses. A new seed and separate synchronization test are necessary. [All coded observations](../../evidence/phase4/continuous_coded.csv) · [Motion](../../evidence/phase4/continuous_motion.csv) · [Timing](../../evidence/phase4/continuous_timing.csv)

## Experiment 91. Compare the same long conversation with the unsplit worker

[Avatar-Forcing](https://arxiv.org/html/2603.14331v1) and [Avatar Forever](https://arxiv.org/html/2608.12107v1) report long-form video results. A fast renderer that looks good only at the first restart is of limited use in a call. Use all 240 windows of one fixed trajectory on ten portraits for each model setting. Compare the split system to the unsplit four-step worker that selects a prompt from the audio, plus an always-speaking variant and both two-step controls. Use a 32-picture deadline for the unsplit worker and the stricter 16-picture deadline for the split version. The cost excludes loading, the first 89 warm ticks and file writes. [Protocol](../../PHASE4_RUN.md) · [Unsplit controls](../../phase4/lineage.py)

**Faster service with a motion cost.** Ten source portraits, one repeated 30.72 s waveform per person and arm, 240 warmed blocks per arm. All RNG, input and warm-start checks passed. Times below exclude launch, graph preparation, portrait initialization, H.264 and playback. The original jobs logged backend load time. Experiment 104 separates initialization and graph preparation on fresh launches. The first column of times measures how long a complete 32-tick interval took to render. The last measures the median to the first returned packet once its input was ready.

| Path | Median / p95 per block, ms | First packet, ms | Head / shoulder / mouth ratio | Prolonged opening, s | Active misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four steps, automatic cue | 892.7 / 937.1 | 892.7 | 1 / 1 / 1 | 74.08 | 747 |
| Two steps, automatic cue | 543.8 / 561.0 | 543.8 | 1.154 / 0.888 / 0.979 | 75.68 | 698 |
| Two steps, split | 465.1 / 471.6 | 293.4 | 1.042 / 0.895 / 0.972 | 59.84 | 707 |
| Split plus four-layer guard | 465.4 / 471.8 | 293.6 | 1.017 / 0.897 / 1.007 | 36.84 | 702 |

The unchanged split saved **47.9% at median and 49.7% at p95**. It kept all 480 half deadlines. On direct decode its median paired source similarity rose by 0.006 and MUSIQ improved by 1.29 at 512 and 0.50 at 640. Median brightness-step and join ratios were 0.20 and 0.11. Compressed bytes increased by 13%. Mirroring gave 739 versus 739 missed active samples. The eight transfer portraits retained only 87.0% shoulder motion, also 87.0% with the guard. The corresponding mirrored active misses for the unchanged split were 660 versus 658. **No candidate met the joint standard.** The two-step model has an adapter. The split changes its input, motion history, presentation interval and output correction. This comparison cannot credit one operation for the difference. [Measured intervals](../../evidence/phase4/continuous_timing.csv) · [Four-step controls](../../evidence/phase4/lineage4_timing.csv) · [Two-step controls](../../evidence/phase4/lineage2_timing.csv)

## Experiment 92. Does measured audio alignment persist after a long pause?

An open mouth on voiced ticks is a weak indicator of synchrony. On the same encoded clips, follow the display clock and reconstruct held frames before testing the local audio and video match. Compare lag estimates before and after a long silence to separate a fixed shift from drift. Render timing, muted pictures, phone delivery and human preference are different outcomes.

**The split tracked audio more closely on this recording.** The local SyncNet readout recovered all 480 in-range shifts to within 40 ms. Displacing the audio by 2.92 s worsened zero-lag distance in 78/80 whole clips including all ten for the primary split and the four-step reference. With automatic prompts, average whole-clip absolute offset was 60 ms for four steps, 72 ms for two and 36 ms for the split. The split improved six of ten by one 40 ms bin and tied on four. Average zero-offset distance fell from 11.91 to 10.79 (nine improved, one worse). At the optimal shift, distances were 8.85 and 8.43. Before and after the pause the absolute offsets were 68 and 60 ms for four steps, 48 and 36 ms for split. The guarded split averaged 40 ms overall and 10.43 distance at zero. These are content offsets detected on encoded frames with the known PCM. They exclude network and device skew and do not measure response latency. [All shifts and sections](../../evidence/phase4/long_alignment.csv)

## Experiment 94. Does reduced flicker account for less shoulder movement?

Dense optical flow can move on a change in brightness. Measure the same frame pairs on their original gray levels and after subtracting the local mean and dividing by local contrast. Compare a short step and a longer displacement. Match measurement sites, texture screening and forward/backward validation. Use only pairs whose endpoints survived the display cap. [Measurement](../../phase4/span.py) · [Protocol](../../PHASE4_RUN.md)

The first reader stopped before scoring. It expected all 160 computed ticks, while the stored comparisons cover the 66, 79 or 91 ticks around each recording. The repaired reader checks the exact source digest, time positions and length against the original scoring pass.

All 608 synthetic checks succeeded. On identical scenes with 4% gain and a three-level lift, combined with either zero or two horizontal pixels of displacement, median absolute vector errors were .022–.036 px on grayscale and below .001 px after normalization in each group. All 2,000 short pairs and 1,998 of 2,000 longer ones had the required support. Calculations below require coverage across all four variants at identical endpoints. First average speed within a clip, then divide by the corresponding four-step speed and take the median ratio.

| Method | 40 ms gray / normalized | 320 ms gray / normalized | Less motion than four in normalized pairs, 40 / 320 ms |
| --- | ---: | ---: | ---: |
| Two steps unsplit | .795 / .776 | .727 / .711 | 28 / 27 of 32 |
| Split | .542 / .507 | .494 / .473 | 31 / 28 of 32 |
| Split with guarded 28–31 | .530 / .524 | .454 / .443 | 31 / 28 of 32 |

Removing this kind of illumination change from the measurement does not recover the shoulder displacement. The effect appears with both the adapter and the switch to the split renderer. The latter changes several things at once. A larger displacement can also mean more drift. The experiment does not tell us what a human prefers. [Paired endpoints](../../evidence/phase4/motion_span.csv)

## Experiment 95. Where in the renderer does the motion change?

Work backwards through the exposure correction, the anchor on decoder features and reconciliation across packet boundaries. Then change the amount of input visible on the first pass. In the longer-input comparison the automatic speaking or quiet prompt still comes from the active 16 ticks, with the same seven-tick waveform lookahead for the second half. [Variants](../../phase4/isolate.py) · [Decision 20](../../PHASE4_RUN.md)

**Access to the missing audio explained most of the difference in this comparison.** With the ordinary 23 ticks, removing only the exposure step changed the paired displacement ratio to 1.000 at 40 and 320 ms. Removing feature anchoring alone gave 1.004 and 1.002. With both controls and the overlap removed, the ratios were 1.008 and 1.004. Every output-only change reproduced the original latent state, yet the stripped renderer increased the median 95th-percentile brightness step from 0.077 to 0.251.

| Configuration | Relative to split at 40 / 320 ms | Relative to native two at 40 / 320 ms |
| --- | --- | --- |
| Ordinary split | 1.000 / 1.000 | .784 / .719 |
| Raw split, 23 real ticks | 1.008 / 1.004 | .789 / .717 |
| Raw split, 39 real ticks | 1.311 / 1.421 | .989 / .974 |

The front with all the audio increased movement in 26 and 25 of 32 pairs. Each scale passed the synthetic controls. The final two rows differ only in the information admitted to the first packet. The last row accounts for much of the **extra** deficit versus native two. The adapter difference versus native four remains a separate comparison. This is an offline diagnostic. It asks for 640 ms more input. Compared with the ordinary split, missed active samples rose from 5 to 8, sustained open time from 4.56 to 6.64 s and mean absolute lag from 27.5 to 37.5 ms. None of the 1,920 halves missed a deadline. Extra waiting is excluded there.

[Short control](../../evidence/phase4/striplight_cases.csv) · [Calibrated pairs](../../evidence/phase4/striplight_span.csv) · [Unsplit comparison](../../evidence/phase4/motion_span.csv) · [Proposed causal follow-up](#experiment-105-can-previous-sound-stand-in-for-the-unobserved-motion-cue)

## Experiment 96. Can the two-step prediction supply its own motion cue?

[Frozen by the Mean](https://arxiv.org/abs/2611.28762) separates shared content from temporal variation in classifier-free guidance. [Characterizing Motion Encoding](https://arxiv.org/abs/2512.22175) studies when appearance and movement respond to conditioning. [TSD](https://arxiv.org/abs/2611.39940) targets motion during distillation. Our frozen renderer produces no unconditional guidance branch. Here the two code estimates inside a **single** half supply the contrast. Subtract a masked fraction of the difference from the first estimate and add it to the second. In real arithmetic their sum is unchanged. Try both denoising evaluations separately. The gain applies to the clean prediction, so the effective sizes differ under the Euler step.

The second version projects the difference onto horizontal and vertical derivatives of the pair mean. This small-motion approximation asks whether amplifying only changes consistent with translation better separates movement from color. The solve is regularized, with no keypoints from generated frames and no second pass through the network. The disjoint upper mask has the same weights in reverse vertical order. Neither version changes the audio stream or consults an uncommitted later half. [Implementation](../../phase4/harmonic.py) · [Decision 21](../../PHASE4_RUN.md)



**The late solver update affected the torso in both directions. It did not restore enough movement.** The nominated 30% increase in within-pair contrast on the second evaluation gave 1.083× movement over 40 ms and 1.088× over 320 ms, with gains in 24 and 22 of 32 paired starts. The same mask displaced upwards gave 1.009× and .980×. Reversing the gain gave .897× and .899×. The earlier evaluation gave 1.001× and .982×. Translation along the two feature derivatives gave .994× and .965×. Both calibrated motion measures agree on the direction for the late contrast intervention.

The late treatment lowered first-word misses from 5 to 3 but increased missed endings from 8 to 9. Sustained quiet opening increased from 4.56 to 5.32 s. Its block p95 was 502.3 ms and the unchanged control 502.9 ms. No half exceeded 640 ms in 2,240 attempts. The opposite-signed controls are evidence that the solver update changes motion, but the speech errors give us no reason to escalate the gain. Stop here. [Predictions](../../evidence/phase4/harmonic_cases.csv) · [Matched flow](../../evidence/phase4/harmonic_span.csv) · [Durations](../../evidence/phase4/harmonic_pauses.csv)

## Experiment 102. Does the four-layer effect replicate on other noise?

Repeat the continuous panel with another seed. [Require the same video, noise and terminal latents](../../phase4/trajectory_report.py) as the previous untouched render at that seed. The guarded cue is now the primary comparison. Pool the two sets only when checking final-window errors and show individual results.

**The duration effect repeated. The complete test failed.** Eight transfer portraits and the same 30.72 s waveform. [Second-seed video readouts](../../evidence/phase4/replica_coded.csv), [alignment controls](../../evidence/phase4/repeat_alignment.csv), [motion](../../evidence/phase4/replica_motion.csv), [service](../../evidence/phase4/replica_timing.csv).

| Noise and view | Opening duration before → after | Change | Better / tied / worse portraits | Minimum reduction leaving one out | Active / first / last miss Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 43.08 → 28.28 s | −34.4% | 5 / 1 / 2 | 24.0% | −12 / −9 / +2 |
| Original, reflected | 43.00 → 29.60 s | −31.2% | 5 / 1 / 2 | 20.5% | −4 / −10 / +1 |
| Repeated | 36.36 → 24.40 s | −32.9% | 6 / 1 / 1 | 30.3% | −10 / −6 / −2 |
| Repeated, reflected | 36.64 → 25.12 s | −31.4% | 7 / 1 / 0 | 30.0% | −3 / 0 / 0 |

The two direct comparisons together gave 79.44 → 52.68 s, a 33.7% reduction. Both alignment screens passed. For the second seed the mean absolute lag tied, the distance increased 0.28%, p95 block time was 484.5 → 483.2 ms and neither arm missed a half deadline.

Two failures remain. The second seed's median paired ratio of p95 brightness change at joins was **1.104** against a maximum of 1.05. The median paired difference was only 0.0097 gray levels. This check does not tell us how visible the change is. Across both seeds the direct view tied on final-window misses and the reflected view had **one extra**. These samples fell below a mouth-opening threshold. We do not know whether viewers would perceive missed words. Do not promote the cue or relax the rule after seeing the data.

## Experiment 105. Can previous sound stand in for the unobserved motion cue?

The frontend consumes 16 ticks plus seven real right-context ticks. It encodes a 39-tick array. In the regular split its last 16 ticks are zero. The rest of the native prediction can still inform the first two video codes. Use four different values for that provisional tail, preserve the observed inputs exactly and return to real PCM at the second half. The filled samples must never enter the committed PCM or be sent. [Tail construction](../../phase4/continuation.py)

**Past sound did not substitute for missing future sound.** The change in calibrated displacement went in the opposite direction on both scales. This rules out these four continuations as a way to recover shoulder displacement. The extra 16 real ticks are an offline control that could add up to 640 ms of waiting with real-time delivery. They are not an upper bound on visual quality.

| Right-hand slots | One-frame / longer shoulder ratio | Sustained opening | Missed first / last samples | p95 ms per block |
| --- | ---: | ---: | ---: | ---: |
| Zeros | 1.000 / 1.000 | 4.56 s | 5 / 8 | 494.4 |
| Last 16 | 0.806 / 0.776 | 4.96 s | 6 / 7 | 495.4 |
| Reversed 16 | 0.852 / 0.825 | 4.76 s | 5 / 6 | 496.4 |
| Loop 7 | 0.893 / 0.834 | 2.12 s | 4 / 12 | 498.5 |
| Energy condition | 0.879 / 0.855 | 4.92 s | 4 / 10 | 494.6 |
| Actual future audio | 1.318 / 1.427 | 6.68 s | 7 / 7 | 495.0 |

Only 5/32 starts moved more at the shorter interval for the primary arm, compared with 25/32 for actual future audio. Looping seven ticks more than halved the measured sustained openings but added four missed endings. No arm missed a 640 ms render deadline. [Paired movement](../../evidence/phase4/bodyfill_span.csv) · [Word checks](../../evidence/phase4/bodyfill_cases.csv) · [Timing](../../evidence/phase4/bodyfill_speed.csv)

## Experiment 106. Can attention distinguish absent audio from evidence of silence?

[PAGE](https://arxiv.org/html/2610.13301v1) separates face and non-face guidance using a different training and inference approach. Try that distinction inside the current visual queries. In the 16+7 renderer, unobserved future sound is padded. Its learned audio tokens need not be zero. Keep all history keys, remove the final 16 keys from a second audio-to-video read and blend the resulting difference into the selected queries. This changes a connection inside attention. No additional diffusion pass or classifier is used. It does not isolate other paths through audio self-attention. [Attention experiment](../../phase4/observed.py)

**Reject.** All six arms used the same captured graph and the same noise on 32 paired starts. The unmodified output reproduced all 32 pixel and state checks against experiment 84. With the mask below the mouth, foreground shoulder displacement was 0.975× at 40 ms and 0.974× at 320 ms, up on 13/32 starts at each interval. The displaced mask reached 0.996× and 1.011×. Both intervals needed 1.15× and 24 wins. Missed word endings rose from eight to nine and sustained openings from 4.56 to 4.92 s. At p95, work per 32 ticks took 493.0 ms versus 494.5 on the graph control and 507.9 without the hook. All 1,920 half deadlines passed.

**The attention implementation matters even when the keys match.** Taking the extra read with all keys changed the exact pixels and terminal state on all 32 starts. The replacement read uses a sliced query and an explicit mask. A nonzero gate alone can therefore cause small changes. Relative to this closer control, blocking the 16 keys gave 0.983× and 1.014×, up on 14 and 18 starts. The conclusion holds under either control. The test covers this connection only. [Paired checks](../../evidence/phase4/bodykeys_cases.csv) · [Motion at two intervals](../../evidence/phase4/bodykeys_span.csv) · [Speed](../../evidence/phase4/bodykeys_speed.csv)

## Experiment 107. Do the long-run results transfer across four recordings?

The long trial measures stability on one repeating input. The 32 short development starts use two portraits. Cross the earlier four recordings with the two predeclared starts on all ten portraits. Report the eight other portraits separately. Reuse the split control from experiment 81 only after its exact paired reconstruction. The mouth and timing measures compare the model with the timing and reference activity of the recording. A participant is not expected to reproduce another participant's expression. [Paired design](../../phase4/crossed.py)

**Speed transferred. Shoulder movement and word endings did not.** There are 80 starts per renderer. The table uses the 64 starts outside development. Timing covers all five blocks per start, with both halves charged for a split block. Active misses are out of 1,848 sampled speech positions. The final column counts missed samples in the final window, which can overlap the active count. None of the four renderers missed a deadline.

| Renderer | Median / p95 per 32 ticks (ms) | Head / shoulders vs four steps | SyncNet absolute lag (ms) | Sustained open during pauses (s) | Active misses | Final misses |
| --- | --- | --- | --- | --- | --- | --- |
| Whole, four steps | 897 / 930 | 100% / 100% | 53.8 | 20.92 | 178 | 42 |
| Whole, adapted two | 549 / 557 | 125% / 101% | 47.5 | 18.40 | 176 | 43 |
| Split, adapted two | 494 / 505 | 112% / 82% | 39.4 | 11.44 | 186 | 51 |
| Split with guarded quiet cue | 493 / 502 | 111% / 81% | 40.0 | 7.48 | 183 | 51 |

[Speech and motion](../../evidence/phase4/cross_turns.csv) · [Block timings](../../evidence/phase4/cross_service.csv) · [Paired variation](../../phase4/resampling.py)

![Paired differences and sensitivity to which recordings and portraits we include](../../evidence/phase4/contrasts.svg)

The changes in the figure use paired differences of means for service and quiet duration. Each motion comparison uses the median of paired ratios, so consecutive ratios need not multiply to the combined one. The split system also changes audio availability, history and rendering controls. Its estimated 51 ms saving relative to the whole two-step method includes these differences.

* **Movement.** Drop any one recording and the split retains 78–85% of four-step shoulder movement. Drop any one portrait and it retains 76–85%. Both ranges lie below 90%. The technical score rose by a median 0.71 points at the smaller evaluation size. No track was lost. Neither observation measures naturalness.
* **Endings.** The split missed 2 and 7 more samples than four steps at starts +6 and +22. One recording contributed 15 extra misses. Without it the difference reverses to six fewer. Retain the failure, with substantial dependence on speech content.
* **Quiet cue.** Against its own split control, the guard saved 2.72 and 1.24 seconds of sustained opening in the two panels. Total active misses fell by three, with word endings unchanged. Recording 1 gained one active miss for only 40 ms less opening. The requirement on each recording failed. There are only four recordings here, even though the [resampling calculation](../../phase4/resampling.py) takes 10,000 draws. The ranges describe the dependence of the result on these choices.

The long trajectory in experiments 91 and 109 and this short grid disagree on the effect of whole-block two-step rendering on the shoulders. The shorter grid isolates a loss on the switch to the split system. Keep both protocols when testing a repair.

## Experiment 109. Does the long-run motion change survive a different measurement?

The boxes in experiment 91 never move. At the display cadence [measure each shoulder separately](../../phase4/shoulder_path.py) against the segmented background, adapting regions every fourth displayed image. Measure actual displacement over a second, wider interval without adding up one-frame speeds. Jitter can raise path length even when a shoulder ends up where it started.

**The two-step variants still lose shoulder displacement.** Across ten portraits, 7,358 of 7,360 one-frame and 7,290 of 7,300 long intervals have valid support in *all four* arms. On eight transfer portraits the median ratios to four steps are:

| Two-step policy | Next displayed frame | At least eight ticks | Inside / across joins, next frame |
| --- | ---: | ---: | ---: |
| Native | 83.5% | 81.3% | 83.3 / 89.3% |
| Split | 83.8% | 76.7% | 84.8 / 59.7% |
| Split with guarded read | 83.2% | 81.9% | 86.2 / 61.8% |

Long-interval ratios over all ten are 85.5%, 80.6% and 81.5%. No candidate passes both 90–115% bounds. Native two already loses movement. The extra weakness at short joins is specific to splitting in these comparisons. Even away from the joins the loss persists. These displacement ratios cannot say which motion looks more natural. [Measurements](../../evidence/phase4/shoulder_path.csv)

## Experiment 110. Do the three mouth cues act now or in a later turn?

Only three late reads fired on the repeated input. Changing a cue in one turn can change the picture well into a later one. [Replay every combination](../../phase4/attribution.py), with the same recorded sound and the same noise for all histories. Each off/on pair remains identical until the selected intervention. The switches define a counterfactual measurement and never enter live playback.

**The immediate effect repeated across histories. The amount it changed later speech varied.** The two jobs each rendered 770 distinct blocks. Both reproduced the unmodified and always-enabled trajectories, including their coded outputs. Changing a later cue never changed the previous half. On eight transfer portraits the current read reduced sustained opening in all 28 comparisons of a cue at a given prior history, seed and tracking orientation. The smallest reduction was 1.36 seconds, summed over eight portraits. These contrasts share material.

| Orientation and seed | Saved by current read | Saved by earlier reads | Total saved | Fewer active misses from current / earlier |
| --- | ---: | ---: | ---: | ---: |
| Original, first | 17.50 s | −2.70 s | 14.80 s | 14 / −2 |
| Original, repeat | 11.94 s | 0.02 s | 11.96 s | 30.5 / −20.5 |
| Reflected, first | 16.10 s | −2.70 s | 13.40 s | 1.5 / 2.5 |
| Reflected, repeat | 11.38 s | 0.14 s | 11.52 s | 19 / −16 |

Fewer misses is positive. Negative values give back part of the saving. Half-counts split a joint effect evenly across the two possible intervention orders. The first direct run’s two additional missed word endings were attributed in aggregate to earlier reads. On the repeat those earlier reads were associated with **2.5 fewer** and the current reads with 0.5 more. The direction does not justify always discarding the preceding history. [All event measurements](../../evidence/phase4/switch_events.csv) · [Verification and attribution](../../phase4/switch_report.py)

**Can skipping a subset of triggers fix the result?** As a follow-up, apply the necessary conditions from experiments 90 and 102 to all eight schedules. Only enabling all three clears the 25% pause reduction across both seeds and both orientations. With any read disabled, the best worst-case reduction is 20.6%. Enabling all three still increases the median seam ratio to 1.104 on the second seed and adds one ending miss in the reflected total. No single fixed subset clears even these necessary conditions. This covers three opportunities on a repeated waveform. A new detector or different motion correction would need a new test. [Bytes and seam measurements](../../evidence/phase4/switch_video.csv)

## Experiment 112. What did distillation change besides the number of steps?

[Align Your Steps](https://proceedings.mlr.press/v235/sabour24a.html) treats noise levels as consequential choices. We can test that here without learning a new schedule. [Keep or omit two evaluations independently](../../phase4/solver_grid.py) with the rest of the original weights fixed. Compare the learned correction separately at the two-step schedule. Every arm starts with its own 89-tick warmup and generates whole blocks with the same adaptive prompts. These are whole-pipeline interventions. They can change subsequent input history as well as the immediate predictions.

**Skipping two solver evaluations accounted for nearly all of the speed gain.** In each row the same 64 starts on eight portraits outside development produced 320 blocks. All blocks met 1,280 ms. Every schedule visits 1, 0.909375 and 0. The two optional levels are high (0.98125) and low (0.421875).

| Extra levels | Adapter | Median / p95 ms | Head × | Shoulder × | Missed active samples | Missed ending samples | Sustained opening, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Both | Off | 897 / 930 | 1.000 | 1.000 | 178 | 42 | 20.92 |
| Low only | Off | 718 / 738 | 1.146 | 0.961 | 188 | 49 | 19.68 |
| High only | Off | 718 / 731 | 0.979 | 1.058 | 202 | 52 | 18.08 |
| Neither | Off | 551 / 559 | 1.188 | 0.942 | 181 | 51 | 17.28 |
| Neither | On | 549 / 557 | 1.253 | 1.051 | 176 | 43 | 18.40 |

We used [common tracked positions](../../evidence/phase4/solver_body.csv) across these five methods (99.89% coverage). Changing which trajectories must be simultaneously visible can change the shoulder ratio from experiment 107. Compare rows within a panel. Ending samples are a subset of active samples.

Averaging both orders of removal, cutting the high level saved 173.3 ms and cutting the low one saved 173.1 ms at the median. Their effects on head motion differed substantially (+0.178 and +0.011 in units of the original ratio). Attaching the adapter changed the median another −2.3 ms, too small to infer a separate speed effect. It recovered eight ending samples, seven on recording 3, at a cost of 1.12 s of additional sustained opening across the 64 starts. Neither three-step schedule saved 25%. No changed arm met the joint criteria. Retain the existing adapter for the two-step research path.

[New schedules](../../evidence/phase4/solver_clips.csv) · [Block timing](../../evidence/phase4/solver_clocks.csv) · [Reused controls](../../evidence/phase4/cross_turns.csv) · [Paired decomposition](../../phase4/solver_report.py)

## Experiment 115. Is the listening prompt suppressing shoulder movement?

[DiTCtrl](https://arxiv.org/html/2412.18597v1) uses spatial masks with attention sharing between prompts. Here the two prompts and projected keys already exist in the renderer. Use a [local second read](../../phase4/body_text.py) in 16 video-to-text attention layers. Keep the ordinary choice at the face. Change only active lower-body query outputs toward their values under the normal speaking prompt. A vertically displaced mask tests specificity. A uniform mask matches total intervention weight.

**Changing the prompt at the shoulders left most of the deficit intact.** The six arms agreed on all 322 prompt choices per arm including warm-up. The primary region outperformed an equal treatment above the face but failed the 15% recovery and 24/32 consistency criteria. None of 1,920 measured half requests exceeded 640 ms.

| Visual read | Shoulder × over 40 / 320 ms | Higher, of 32 | Missed onset / ending | Sustained opening, s | p95 ms per block |
| --- | --- | --- | --- | --- | --- |
| Unchanged | 1 / 1 | — | 5 / 8 | 4.56 | 506 |
| Below face, both cues | 1.007 / 1.017 | 17 / 18 | 2 / 7 | 5.36 | 506 |
| Only when quiet | 0.993 / 0.990 | 15 / 14 | 4 / 7 | 4.96 | 510 |
| Only at onset | 0.996 / 0.997 | 15 / 15 | 5 / 8 | 4.08 | 506 |
| Displaced | 0.988 / 0.967 | 13 / 11 | 5 / 7 | 4.84 | 507 |
| Uniform | 0.969 / 0.960 | 13 / 13 | 3 / 11 | 4.92 | 507 |

The primary treatment affected the face indirectly. All four recovered speech samples were on stress inputs. There was also one extra failure to close the mouth and 11 more false openings there. The maximum seam score on the screened inputs rose by 7.7% against a 5% allowance. A spatial mask at one internal operation does not guarantee spatial isolation at the output. No prompt change qualified.

[Scores](../../evidence/phase4/bodytext_cases.csv) · [Motion](../../evidence/phase4/bodytext_span.csv) · [Pauses](../../evidence/phase4/bodytext_pauses.csv) · [Timing](../../evidence/phase4/bodytext_speed.csv)

## Experiment 116. Can the decoder restore some of the motion already present?

[Eulerian magnification](https://people.csail.mit.edu/mrub/evm/) and [motion magnification in learned features](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Tae-Hyun_Oh_Learning-based_Video_Motion_ECCV_2018_paper.php) motivate an intervention after denoising. This is a frozen decoder with a small extra connection. Track a slow average of its features, emphasize departures that last more than a tick and remove changes that are uniform over the region. Mix the result back only below the face before the last convolution. The two temporal scales give a way to reject rapid alternation, unlike multiplying all frame differences. A control without the short filter tests that distinction. There is no warping or modification of rendered pixels. The decoder could still amplify noise or double an edge.

**Calibration passed.** For a bright bar oscillating by ±0.40 units in one channel, the measured amplitudes were 1.245×, 1.277× and 1.255× at 0.5, 1 and 2 Hz. The largest absolute phase shift was 22.5 ms at 0.5 Hz. The same translation alternating every sample stayed at 1.000×. The FP32 tests leave a stationary map plus a spatially uniform time-varying channel bias unchanged within 10⁻⁶. They also compare a sequence of two independent calls against an explicit recurrence and replace the temporary seventeenth sample. Only the first 16 update the filter state.

[Decoder implementation and bar test](../../phase4/feature_band.py) · [Input controls](../../test_phase4.py). Recreate with `python -m unittest test_phase4.TemporalFeatureControl` in the PyTorch environment. The two-frame history, exponential mean and preceding correction live in a filter for one linear replay. Branching this variant at a new checkpoint would require copying that small state as well.

The first GPU attempt stopped during warm-up. When the first input is silent, the renderer decodes a 32-tick speculative interval before returning the first 16 frames. The original filter expected only short tensors. For that case, filter the committed 16 plus the one right neighbor needed by the final convolution, pass the rest through and retain only the 16-tick state. A regression test checks equality against the cropped calculation and changes every provisional tick to check the next committed state. The failed directory was set aside before repeating all arms.

The second attempt stopped at an input check. The reused attention mask had an extra singleton channel axis. Remove that axis before interpolation and flip the spatial rows for the displaced control. A second regression test uses the actual 12 × 16 mask construction, a 33-position tensor and the full filter. Neither failed run produced a scored clip.

**We could influence the motion score reliably, but the effect was too small.** At 320 ms, filtered shoulder displacement rose in 31 of 32 matched starts. Reversing the sign lowered motion. Moving the mask off the shoulders had almost no effect. The 5.6% median increase missed the required 15%. The moving bar calibration overestimated the gain on actual decoder features.

| Treatment | Shoulder × at 40 / 320 ms | Higher at 320 ms | Missed onset samples | Sustained opening, s | Median / p95 per block, ms |
| --- | --- | --- | --- | --- | --- |
| Unchanged | 1 / 1 | — | 5 | 4.56 | 485 / 499 |
| Filtered below face | 1.033 / 1.056 | 31 | 6 | 4.56 | 487 / 495 |
| Displaced mask | 1.000 / 1.000 | 14 | 5 | 4.60 | 487 / 501 |
| Inverted sign | 0.944 / 0.922 | 0 | 5 | 4.56 | 487 / 495 |
| Skip short filter | 1.050 / 1.056 | 31 | 5 | 4.56 | 487 / 500 |

Each arm saw 98 short fronts, 63 speculative fronts and 161 backs including warm-up. All 160 clips preserved the ending denoiser state. All 1,600 measured calls met the deadline. The primary arm increased the mean technical score by 0.27. We did not evaluate a stronger gain, speech after compression or human preference. Higher displacement alone is insufficient to establish natural movement.

**A threshold can flip on a very small perturbation.** On one displayed tick (recording 1, call07, +20, cropped tick 39) the observed lip gap fell from 0.0825 to 0.0798 of lip width, crossing 0.08. We retained that missed sample in the decision. In a 94 × 48 region fixed at the original mouth, 24 RGB pixels changed, each by at most one level out of 255. Across all 32 fixed regions and all ticks, 770,010 of 46,271,232 channel values changed. Maximum difference was one. This check measures sensitivity to using a fixed box. The box cannot follow the lips. The count does not show that a spoken word disappeared. The motion criterion fails independently.

[Motion](../../evidence/phase4/bodyband_span.csv) · [Speech and appearance](../../evidence/phase4/bodyband_cases.csv) · [Quiet intervals](../../evidence/phase4/bodyband_pauses.csv) · [Cost](../../evidence/phase4/bodyband_speed.csv)

<details>
<summary>Recheck mouth-region sensitivity on the private RGB buffers</summary>

Run with `CHERT_OUTPUT` set to the original private data folder.

```python
import hashlib, json, os
from pathlib import Path
import numpy as np

root = Path(os.environ["CHERT_OUTPUT"])
regions = json.loads((root / "lipsroi/regions.json").read_text())
clips = [
    json.loads(line)
    for line in (root / "bodyband/clips.jsonl").read_text().splitlines()
]


def read(row):
    x, y, w = map(round, regions[row["key"][-6:]]["region"])
    image = np.load(root / "bodyband" / (row["digest"] + ".npy"), mmap_mode="r")
    assert hashlib.sha256(image).hexdigest() == row["digest"]
    return image[:, y - 24 : y + 24, x - w : x + w].astype(np.int16)


table = {(r["key"], r["shift"], r["method"]): r for r in clips}
errors = []
for k, s, m in table:
    if m == "joint":
        diff = abs(read(table[k, s, m]) - read(table[k, s, "bandBody"]))
        errors.append(diff.ravel())
        if (k, s) == ("case-1-call07", 20):
            print(np.count_nonzero(diff[39].max(axis=-1)), diff[39].max())
assert len(errors) == 32
values = np.concatenate(errors)
print(values.size, np.count_nonzero(values), values.mean(), values.max())
```

</details>

## Experiment 119. How much additional real speech restores body movement?

The older controls compared zero extra input with 640 ms of extra speech. [Vary the available input](../../phase4/isolate.py) in smaller amounts while leaving the real second half unchanged. Keep both the normal and displaced speech phases. Compare with the availability limit in experiment 118.

**No tested extension met all the criteria.** With 160 ms more real sound the median paired shoulder displacement rose 6.0% at 40 ms and 6.7% at 320 ms. The target was a 15% gain at both spans with at least 24 increases out of 32 on each. The additional context shifts when a render can begin. Across all six arms, the median render cost of 32 ticks stayed between 483.6 and 485.6 ms. No half exceeded 640 ms in 1,920 requests.

| Extra real sound | Shoulder, 40 ms | Shoulder, 320 ms | Higher, out of 32 | Sustained openings | Misses at endings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms | 1.000 | 1.000 | reference | 4.56 s | 8 |
| 40 ms | 1.015 | 1.006 | 19 / 18 | 4.08 s | 8 |
| 80 ms | 0.994 | 1.006 | 16 / 17 | 4.32 s | 8 |
| 160 ms | 1.060 | 1.067 | 22 / 20 | 5.16 s | 7 |
| 240 ms | 1.095 | 1.120 | 21 / 21 | 4.24 s | 7 |
| 320 ms | 1.111 | 1.121 | 24 / 24 | 4.32 s | 5 |
| 640 ms, experiment 105 | 1.318 | 1.427 | 25 / 25 | 6.68 s | 7 |

Ratios use the calibrated foreground tracker. Durations and missed sample counts sum over all 32 starts. The 640 ms row comes from `fullCue`. The ordinary renders in both experiments matched the same control on all 32 input and output digests, noise, latent state, seed, offset and pause.

Some totals hide a failure on the screened positions. With 160 ms extra, a net improvement of one ending sample meant one **more** miss there and two fewer in the stress cases. Sustained opening increased by 1.08 s on the screened starts and fell by 0.48 s on the others. Even at 320 ms the screened starts gained 400 ms of unwanted opening. Only the 640 ms condition met the movement criterion, and it violated speech and appearance criteria. There is no evidence of a useful gain at the zero to two spare ticks seen in experiment 118. We did not locate a minimum working context.

[Paired measurements](../../evidence/phase4/bodydose_cases.csv) · [Two time spans](../../evidence/phase4/bodydose_span.csv) · [Pause screens](../../evidence/phase4/bodydose_pauses.csv) · [Time in render](../../evidence/phase4/bodydose_speed.csv) · [Positive control](../../evidence/phase4/bodyfill_span.csv)
