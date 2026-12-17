# Portrait consistency across a conversation

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## Does the effect last five minutes?

I replayed 240 blocks for each condition on Brick room and Studio desk, or 307.2 s per generated sequence. The audio repeats a 6.4 s recording, with 51.2 s of digital silence from 102.4 to 153.6 s. The comparison includes ordinary listen, onset and speaking cues. Each run was paced and scored at 160 ms intervals. The clips are synthetic stress tests. They do not represent six independent live calls.

| Portrait and measure | Cue and join correction | Global | Global and local |
| --- | ---: | ---: | ---: |
| Brick room face drift | 5.48 | 2.92 | 1.72 |
| Brick room whole-frame drift, final minute | 11.37 | 5.57 | 5.55 |
| Studio desk face drift | 6.07 | 2.75 | 1.78 |
| Studio desk whole-frame drift, final minute | 12.71 | 6.80 | 6.82 |

No face detections were missing in the 11,520 samples. Across 2,880 half-windows none ran late. Block p95 for the local correction was 569 and 571 ms. The last minute still has obvious potential for brightness drift. On Studio desk the local correction began with a median global drift of 0.23 in the first minute. [Intervals](../../evidence/phase3/endurance.csv) · [All runs](../../evidence/phase3/drift.csv)

**Watch the second half of silence.** The mouth exceeded the 0.08 gap threshold in zero of 320 quiet samples on Brick room. On Studio desk it crossed in 125 of 320 samples for the control and 124 with local lighting. The quiet-period gap's standard deviation was 0.007 on Brick room and 0.057 on Studio desk with local lighting. A fixed smile can cross the threshold. Here the repeated changes in gap after about 18 s motivate a separate test. The exposure layer does not control speech.

### Looking beyond exposure

[VBench](https://arxiv.org/html/2311.17982v1) uses DINO feature similarity to assess consistency. This is a separate, smaller [check](../../phase3/score_features.py). The frozen [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small) scorer sees one equally sized crop from the same position on each portrait every 640 ms. It compares the crop to the source still, the last warm-up frame and the preceding sample. The numerical output contains no embeddings.

[Across the eight shorter clips](../../evidence/phase3/appearance.csv) median similarity to the start was 0.9738 before and 0.9735 after global calibration. The local correction also scored 0.9735. Over the final fifth of the five-minute recording, Brick room retained 0.9713 with global calibration. Studio desk measured 0.8732, only slightly above its unadjusted 0.8699. Correcting brightness cannot be taken as evidence for preserving the rest of the appearance. Changes in pose and expression also affect this metric. A static face would score highly, which is why we report motion separately.

## Ten minutes of speech and pauses

One H100 rendered 469 blocks (600.32 seconds) per portrait. Each session followed the same [waveform schedule](../../phase3/program.py) assembled from four local recordings, with 114 onset, 242 quiet and 582 speaking windows. Deadlines were absolute. The worker saved the decoder output just before the last lighting layer for a matched comparison with its final output. Only the final view went to the timed H.264 encoder and local decoder. Both display treatments use the same autoregressive state and speech signal.

| Measured on the VM | Studio desk | Brick room |
| --- | ---: | ---: |
| Prime graphs, once | 5.69 s | 5.90 s |
| Paired 32-tick render median / p95 | 490 / 499 ms | 490 / 500 ms |
| Half-window ready p95 / maximum | 338 / 494 ms | 335 / 453 ms |
| Missed 640 ms deadlines | 0 / 938 | 0 / 938 |
| Decoded pictures | 14,408 | 14,408 |
| Encoded video payload | 53.0 MiB | 35.1 MiB |
| Peak allocated during replay | 51.2 GiB | 51.2 GiB |

Across all 1,876 windows, time from scheduled release to decoded pictures on this VM was 325 ms median, **337 ms p95**. Those times exclude waveform collection, voice generation and networking. For each half independently, median allocated memory across the first and last 60 observations agreed to 0.01 MiB on each portrait. The front and back have different live state. The highest *sampled* allocation at the endpoints, 50.36 GiB, undercounts the actual peak. [Clocks](../../evidence/phase3/ten_clock.csv) · [Timing summary](../../evidence/phase3/ten_speed.csv)

**Lighting holds up better.** In the final minute, median face luminance drift went from 4.60 to 3.03 on Studio desk and from 5.19 to 2.97 on Brick room. The corresponding p95 went from 8.54 to 5.68 and 11.55 to 7.05. Typical color difference barely changed. DINO similarity to warm-up was 0.950 → 0.949 and 0.973 → 0.973. Head displacement per sampled transition was 2.43 → 2.44 and 0.737 → 0.733. The mean technical quality scores changed very little (52.24 → 52.35, 66.25 → 66.30).

**The expressions still drift.** Of 606 sampled quiet frames per portrait that would reach playback, the mouth crossed the open threshold 205 times on Studio desk and 22 times on Brick room, unchanged after the correction. These are samples, not counts of separate events. On the Brick room clips around 117 and 495 s the eyes and head turn away in both views. The color layer cannot steer the gaze. Check those excerpts on the private ten-minute review. [Matched image measurements](../../evidence/phase3/ten_picture.csv)

### Separating listening from visible motion

I used a fixed [branch test](../../phase3/quiet_trial.py) around the long Studio desk pause. The first 76 blocks are shared. Each candidate then runs 48 full blocks with its own saved checkpoint. Every reference block must reproduce the earlier run. The renderer receives the ordinary 16 ticks plus 7 preview ticks. It does not see the evaluation intervals. The detector requires six consecutive quiet windows before firing and leaves immediately on incoming speech. All decisions use digital silence. Applying this directly to a noisy microphone would be inappropriate.

* In the first branch, keep the previous motion and [partially move the reference](../../phase3/quiet_history.py) toward the first quiet history. Test two mixing strengths. Separately, extrapolate the listening direction of the [video text values](../../phase3/values.py), holding their keys fixed. Compare all layers with each third of the network in isolation. These interventions can affect later latent states.
* [From Diffusion to Real Time](https://arxiv.org/html/2612.18661v1) separates the mouth expert used for the picture from the model that advances history. I tested that separation without training a second expert. On the [last decoder layer](../../phase3/quiet_view.py), estimate the difference between recent active and initial quiet features. Remove only the positive component of that difference under a soft mask from the portrait. Compare a bounded pull towards the initial quiet features and a control one mouth width higher. The mask cannot follow large head movements. The experiment checks that neither saved visual history nor the next block's decoder context changes, and the output samples after speech resumes must be byte-identical to the reference.

Over the last 26 silent blocks (208 samples at 6.25 Hz), the control crossed the 0.08 lip-gap threshold on **123** samples and switched open/closed 50 times. A 20% reference blend reduced those to **23** and 15. Head and shoulder motion during this interval remained close to control (0.431 and 0.097 versus 0.415 and 0.108 pixels per sample). However, only 10 of the 32 samples on return to speech crossed the threshold, down from 18, and head motion fell to 0.814 vs 1.135. These are unlabelled sounds. Neither count proves better articulation.

The 50% blend eliminated the false openings at a high cost. Median absolute face brightness drift rose from 9.86 to **20.55** intensity levels and the upper-body motion proxy on return to speech rose from 0.277 to 0.962. The final fifth's feature similarity to warm-up fell from 0.928 to 0.876. Among the four value edits, changing only the first third reduced the open count to 50, but head motion fell 33%. Keep the generator state unchanged. All seven branches were within 3 ms of one another at block p95 with no late windows.

Moving the change to the output side (`view`) preserved all 32 return-to-speech samples. At the late checkpoint the fixed-location subtraction had 124 open samples, the direct blend 120, and the misplaced control 125, versus 123 without a change. All four showed a mean lip-gap change of 0.031 per sample. The portrait has shifted substantially by this point. The open mouth is still visible in the later frames of all four versions. All treatments met their deadlines. This is a failure of the placement or the intervention, with no case to promote either one.

### When the portrait is a poor guide to where the mouth is

In a [separate check of the saved trajectories](../../phase3/score_regions.py), I measured the midpoint of the mouth corners on every fourth model tick. Across all 24 observations in the first three silent blocks, the Studio desk mouth moved down an average 45.4 pixels from the source position. Over the final 208 silent samples the center fell **outside** the original decoder ellipse on 202, and even outside the 3 × 3 attention stencil on 72. Using a single recent sample instead, median distance dropped from **51.5 to 9.1 pixels** on that clip and 20.0 to 12.4 on Brick room. All later silent samples on either clip were inside the recent ellipse. This [coverage check](../../evidence/phase3/layout.csv) uses the last saved sample of the third silent block. The actual detector below uses its last committed frame and the inner lips, a slightly different point. The check diagnoses a poor spatial prior. It does not measure the quality of a corrected mouth.

[TokenFlow](https://diffusion-tokenflow.github.io/) uses feature correspondences across video frames. I used the same idea for a different operation. A local CPU detector checks the last committed frame after six completely silent 16-tick windows. [The detector](../../phase3/idle_point.py) requires one detected face with a lip gap under 5.5% of the mouth width. There is no cue for the interval's start or end. Failure to find a usable location disarms the correction. The decoder saves the normalized features for just that frame. A [ring of features](../../phase3/idle_match.py) outside the lip area estimates translation from the face surrounding the mouth at each tick. Low confidence reduces the effect. Only a small area of the final hidden layer can move toward that quiet reference. No new denoising step, permanent generator state or rolling image warp is involved.

The fixed-location control gets the same recent reference. The mild and stronger interventions change at most 50% or 84% of the masked activation. A fourth requires local disagreement. All four must release on even one nonzero preview sample. The feature buffer travels with its branch. Neither the held motion latents nor the next decoder context may change. The return to speech must match the original samples exactly.

**Decision rule.** A useful result needs at least half as many late false openings and at least 40% less mean absolute change of the gap on the known failure. It cannot introduce repeated openings on the already quiet portrait. Keep at least 85% of the head and shoulder motion and keep block p95 within 5% of the paired control with zero missed half-window deadlines. Check aligned movement visually before calling it a quality gain. This is a test on two prior examples. It is especially sensitive to large turns and smiling.

**Rejected after inspecting both portraits.** The fixed version did achieve the numeric target on Studio desk. It added a second lip line on Brick room when her head moved. Following the features sometimes put the quiet lip contour above the real one on Studio desk. A landmark detector can lock onto either contour. The problem is visible in the sampled outputs at study block 26, sample 5 for Studio desk and block 25, sample 0 for Brick room. A small change in whole-frame MUSIQ did not reveal these local artifacts. The restarts matched and all 960 half-windows met their deadlines. These are insufficient reasons to use this layer.

| Readout | Studio desk open / 208 | Mean gap change | Brick room open / 208 | Mean gap change |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 123 | 0.0312 | 0 | 0.0022 |
| Fixed | 57 | 0.0133 | 42 | 0.0168 |
| Follow | 38 | 0.0244 | 1 | 0.0073 |
| Gentle | 66 | 0.0298 | 0 | 0.0064 |
| Threshold | 117 | 0.0321 | 0 | 0.0022 |

[Studio desk](../../evidence/phase3/listener_behavior.csv) · [Brick room](../../evidence/phase3/listener2_behavior.csv) · [Frame timings](../../evidence/phase3/listener_cost.csv)

## Can a separate listening cue reduce gaze drift?

[DiTCtrl](https://arxiv.org/html/2412.18597v1) uses masked key and value sharing to maintain continuity when prompts change. Here the [alternative bank](../../phase3/attentive.py) holds only projected text for video attention. It uses the original text encoder for an explicit listener looking toward the camera, retaining the original audio text input. We test the whole bank and each contiguous third of the 48 layers. Both solver evaluations retain their own keys and values. There is no spatial mask, blended token pairing or extra per-frame network pass. The same silent-audio rule as above permits a change only after 3.84 s of quiet. A nonzero sample including lookahead immediately disables the cue. The ordinary motion history still carries earlier behavior.

Measure iris position relative to the eye corners on both sides and compare it with the last warm-up view. Omit closed or poorly resolved eyes. Measure head direction separately by the position of the nose relative to the two outer eye corners, normalized for scale and image rotation. Neither measurement estimates a 3D line of sight. An initially off-axis subject can have a small offset. Use visual inspection to interpret any reductions.

**Screen before further use.** Require at least 20% lower median iris offset and 10% lower p95 offset in late silence on both cases. Require ≥85% valid iris samples, no increase in median head-direction error or silent open count, ≥85% of median head and shoulder motion, ≥90% of baseline restart mouth excursion, p95 within 5% of control and no missed halves. These rules are a failure screen on known trajectories. Passing would warrant a new prompt, portrait and noise test.

[Residual Guidance](https://arxiv.org/html/2611.32820v1) studies poor responses to new prompts when preceding video dominates the model output. Its extra forward pass after a change is costly on a two-step renderer. I kept the first test to a different prompt bank, leaving the forward count fixed.

| Video layers, zero based | Studio desk iris median / p95 | Open / 208 | Head / shoulder motion | Brick room iris median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Original cue | 0.0150 / 0.0511 | 123 | 0.415 / 0.108 | 0.0225 / 0.0634 |
| 0–15 | 0.0159 / 0.0521 | 54 | 0.300 / 0.096 | 0.0239 / 0.0643 |
| 16–31 | 0.0260 / 0.0591 | 0 | 0.225 / 0.068 | 0.0169 / 0.1268 |
| 32–47 | 0.0154 / 0.0456 | 94 | 0.464 / 0.113 | 0.0222 / 0.0745 |
| All | 0.0229 / 0.0410 | 0 | 0.234 / 0.065 | 0.0223 / 0.0803 |

None passed. The extra precomputation took about 0.59 s and the full additional video bank held 1.5 GiB. Block p95 changed by less than 1 ms and all 960 halves were on time. The middle layers closed the mouth on [Studio desk](../../evidence/phase3/watch_behavior.csv) throughout the measured late interval, but head motion fell by 46%. The [Brick room](../../evidence/phase3/watch2_behavior.csv) median iris offset fell by 25%, while the p95 doubled. None of the five arms showed an open mouth in late silence on that portrait. The samples show a continued sideways look on Brick room. Avoid a general switch to the extra prompt.

### Separate solver passes and depth

Use the silent-mouth failure to ask a different question. Can we keep the mouth closed without losing the movement recorded in the unmodified sequence? Split layers 16–31 into halves, then try the entire middle band on only the first or only the second solver evaluation. Each option changes 32 projections including both K and V. The capture still runs the two solver steps and uses the same audio, text encoder and CUDA graphs. Repeat the original middle band and its control. Require exact sampled images and latent hashes for both repeats.

On Studio desk, require at least 75% fewer open samples during late silence and no rise in mean gap change. Require no open samples on Brick room. On both, keep head and shoulder movement within 85–120% of control and at least 90% of the initial speech excursion on restart. Require at least 85% valid iris points. Neither the median nor p95 iris offset or the median head-direction error may rise by more than 10%. Keep p95 block time within 5% of control with no late halves. The stricter test for improved gaze above is separate. This screen reuses the same two trajectories and needs another check on fresh poses if it passes.

The two control streams repeated on both portraits. [Late-silence behavior](../../evidence/phase3/depth_behavior.csv) on Studio desk separates the layers. Changing only 16–23 left 109 of 208 mouth samples open, compared with 123 untreated. Changing only 24–31 left zero. The second solver pass alone across both groups also left zero. Changing the first pass alone left 32. The 208 samples cover one contiguous interval per portrait, so their count gives coverage, not the number of independent trials.

| Treatment | Studio desk openings | Studio desk head / shoulder motion vs control | Brick room head / shoulder motion vs control | Brick room restart excursion |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 123 | 100% / 100% | 100% / 100% | 100% |
| 16–31, both passes | 0 | 54% / 63% | 174% / 151% | 97% |
| 16–23 | 109 | 114% / 106% | 57% / 86% | 80% |
| 24–31 | 0 | 72% / 77% | 190% / 158% | 100% |
| 16–31, first pass | 32 | 77% / 74% | 290% / 198% | 85% |
| 16–31, second pass | 0 | 73% / 77% | 103% / 121% | 80% |

All late mouth checks on [Brick room](../../evidence/phase3/depth2_behavior.csv) were closed, including the control. The second pass met the gaze tolerances there, but speech restarted with 20% less mouth excursion. On Studio desk that same intervention raised median iris offset from 0.0150 to 0.0317. No arm passed the joint screen. No measured half exceeded 640 ms. The block p95 was 571–575 ms. With 32 projections varied per partial treatment, depth and solver step both mattered. This gave a reason to test a spatially restricted read, especially before touching frames that contain speech.
