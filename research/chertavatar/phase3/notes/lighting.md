# Light, color and local detail

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## Does the lighting hold up during conversation?

A separate cue-controlled run used four 46-second sequences. The two rows marked fresh use portraits held back from choosing the lighting settings. Every column compares the same poses with and without the calibration. The average brightness of each frame is compared with the final warm-up frame. Face brightness uses a smaller region after aligning the face.

| Portrait | Median drift, whole frame | p95 brightness step | Median drift, face |
| --- | ---: | ---: | ---: |
| Brick room | 3.71 → 0.95 | 0.435 → 0.341 | 5.43 → 2.54 |
| Studio desk | 1.85 → 0.67 | 0.295 → 0.173 | 1.84 → 1.97 |
| Home office, fresh | 6.29 → 1.03 | 0.308 → 0.238 | 8.97 → 4.76 |
| Desk call, fresh | 6.54 → 1.42 | 0.526 → 0.380 | 2.49 → 4.17 |

The [full-frame measurements](../../evidence/phase3/lighting.csv) cover 1,106 displayed frames per arm per portrait. The [face and motion measures](../../evidence/phase3/drift.csv) use 288 samples each, one every 160 ms. The global correction reduced drift in all four sequences. **Face drift rose in two.** Brick room still had a single-frame step of 6.53 units. Desk call had one of 5.83. A cleaner background alone is insufficient evidence for a release.

Using the initial texture as an extra spatial anchor (`still`) cut Brick room shoulder motion from 0.183 to 0.118 pixels per sample and mouth excursion from 0.301 to 0.273. I left it off. With the regular calibration, the mouth gap crossed 0.08 on 0, 1, 31 and 10 out of 48 silent samples respectively. The corresponding controls were 0, 1, 31 and 11. A resting smile can count as open. Neither the dynamic cues nor the lighting layer reliably fixes that issue.

### Stabilizing the face separately

[Localized video style transfer](https://people.csail.mit.edu/tfxue/papers/wacv2021_video_style_transfer.pdf) suggests controlling appearance in separate regions. The [experimental `portrait` output](../../phase3/portrait.py) uses the supplied portrait to locate a rough region near the eyes. A [normalized correlation](https://arxiv.org/abs/1705.08593) filter matches the first generated view at one eighth resolution on each frame. A soft mask reduces exposure changes near a confident match by up to eight luma levels. It changes no coordinates. It runs after conversion to RGB and needs no temporal state or per-frame landmark detector.

I compared `portrait` with the global correction at 24 FPS over eight 30.72-second runs. The random state and denoised latents matched for every pair. All 737 displayed frames in each run had a detected face. Times include readback. The 192 sparse samples per run supply the movement measures.

| Median across portraits | Global | Global and local |
| --- | ---: | ---: |
| Absolute face drift | 1.534 | 1.510 |
| p95 face drift | 4.83 | 3.96 |
| Median step in face brightness | 0.235 | 0.211 |
| p95 step in face brightness | 1.114 | 0.959 |
| p95 drift of the full frame | 1.203 | 1.277 |
| Render time per 32 ticks | 560.1 ms | 561.1 ms |

The [median brightness step](../../evidence/phase3/face.csv) fell for every portrait. Face drift improved for six. Brick room fell from 8.14 to 4.50. Two others worsened, 1.15 → 1.96 and 3.55 → 4.83. The local correction also raised upper-tail drift of the full frame. No half missed its 640 ms budget in any of the three arms (384 halves per arm). These brightness measurements respond to changes in pose too. They provide no proof of stable gaze or better identity.

### Measure motion before adjusting the light

The first local filter can mistake motion across a dark edge for a dimmer face. I used [Lucas–Kanade alignment with appearance variation](https://publications.ri.cmu.edu/efficient-image-alignment-using-linear-appearance-models) to separate those effects. A fixed matrix from the warm-up patch estimates small translations, scale, rotation and brightness changes in three bounded updates. This [registration layer](../../phase3/photometry.py) moves the **measurement region only**. The model's face, eyes and mouth are never warped.

Replaying the original global output through the layer on CPU lowered the median face drift from 1.53 to 1.13. The median across portraits of the p95 drift fell from 4.83 to 2.71. Seven portraits improved, including Brick room (8.14 → 3.82). Home office worsened (3.55 → 4.26). The p95 of changes in full-frame brightness fell on all eight. Reducing the weight of pixels with large residuals gave slightly lower aggregate face drift (1.12) but helped only six portraits. I picked the simpler estimate for a new run.

### Did reducing brightness drift disturb detail?

Inspired by [Lai et al.](https://arxiv.org/abs/1808.00449), I aligned each displayed step using the same bidirectional optical flow from the control for both methods. A forward-backward mismatch above one pixel masks out a location. The [flow check](../../phase3/score_flow.py) uses a fixed box near the face. Motion estimation is only used in scoring. At least 94.6% of pixels survived on average per portrait.

With groups of four H.264 packets, the [median absolute change in mean luma](../../evidence/phase3/motion.csv) after alignment fell on all eight portraits, 0.103 → 0.079 across portraits. The overall aligned absolute difference went **up**, 0.976 → 0.984, and improved on only two. Median edge strength was 9.063 → 9.062. The local change reduced one source of flicker without solving general temporal consistency.

A [bias-only alternative](../../phase3/photometry.py) starts from the same saved cue render without hidden-channel normalization. It estimates one brightness change per frame plus a separate correction near the face. The simple global shift reduced face drift, but the p95 of whole-frame steps rose on all eight portraits, from 0.167 to 0.628. Spatially averaging the residual, with less weight at moving edges, brought this down to **0.091**. The spatial version (`field`) also reduced median face drift from 1.53 to 0.95 and the p95 face step from 1.11 to 0.89, compared to the global hidden-channel method. The face drift worsened on two portraits. This screening pass ran on saved RGB, so it cannot establish GPU cost.

**Does the change survive real inference and compression?** The [tracking trial](../../phase3/photometry.py) rendered matched sequences from a new start. It uses a small neighborhood search around the original face position. This light correction follows a moving subject. It never resamples the person's pixels.

* Across eight portraits the median of eight full-rate median face drifts fell from 2.80 to **1.55**. Brick room improved from 2.96 to 1.15. Studio desk degraded from 2.80 to 3.54 and a second portrait also got worse. The p95 frame-to-frame change in face brightness fell from 1.04 to 0.86. Median whole-frame drift rose from 1.05 to 1.11.
* Raw motion-compensated pixel change grew on all eight clips. After H.264 coding with four packets per group, the median pixel change improved in four. The p95 improved in seven. The median motion-compensated brightness change fell on all eight (0.110 to 0.076). Measured edge strength was similar (9.113 to 9.105). The optical-flow score covers at least 94.6% of the region on each tested clip.
* Median similarity to warm-up was 0.9688 vs 0.9686. The median of each portrait's block p95 moved from 551.7 to 552.8 ms with zero late half-windows across 768 packets. The changes above do not amount to an across-the-board quality gain.

**Changing where we correct exposure.** `field` and `subpixel` both replace the hidden-channel adjustment with a spatially smooth offset estimated against the warm-up. `field` takes already rounded pixels. `subpixel` works before conversion to RGB bytes. Both use the same rolling motion and audio latents. The eight matched controls in `track` and `field` agree on all 192 blocks.

| Eight-portrait median | Hidden-channel | After rounding | Before rounding |
| --- | ---: | ---: | ---: |
| Face brightness drift | 2.80 | 1.37 | 1.41 |
| Face brightness change p95 | 1.044 | 0.787 | 0.766 |
| Whole-frame drift | 1.051 | 0.295 | 0.727 |
| Whole-frame change p95 | 0.154 | 0.107 | 0.064 |
| Aligned pixel change after coding | 0.917 | 0.886 | 0.869 |
| Edge strength after coding | 9.11 | 8.89 | 8.87 |
| Block p95, ms | 550.3 | 550.9 | 551.3 |

For `subpixel`, seven portraits improved on median face drift. One went from 0.84 to 1.55. All eight improved on p95 face steps and aligned pixel change after coding. All eight also lost edge strength. The coding test uses four packets per group. DINO similarity to the first view was 0.9691 vs 0.9688. Median head and shoulder displacement were 0.939 and 0.386 vs 0.939 and 0.392. No half-window missed 640 ms out of 1,152. The gains on drift come with a risk of softer detail.

### What happens when the face changes color?

The Studio desk clip acquired a green cast, strongest on the left side late in the session. A brightness control alone cannot remove a color cast. [StableSR's color correction](https://github.com/IceClear/StableSR/blob/main/scripts/wavelet_color_fix.py) separates low-frequency color from fine texture. Here the reference is the model's own last warm-up frame. The [decoder output guard](../../phase3/photometry.py) works on a 64 × 48 grid, using the signed difference of the RGB planes after subtracting their luma component. A high luma mismatch reduces the contribution from a location. The output retains the current pixels, pose and fine detail. There is no reference-image warp, persistent per-frame filter or future dependency.

The first variants used bounded local shifts on top of `field`. The 32-level cap brought the median color error in the final minute from 11.57 to 8.20 on Studio desk but made it worse on Brick room, 2.63 → 3.06. For `cast5`, I used a five-cell local estimate, a 36-level limit with direction preserved and a smooth confidence based on how much of the view has shifted. The guard sits on top of `balance`. On stable shots it adds exactly zero. The nine-cell variant had higher Studio desk color error (7.68 vs 7.07).

| Last minute, sampled every 640 ms | Studio, balance | Studio, cast5 | Brick room, balance | Brick room, cast5 |
| --- | ---: | ---: | ---: | ---: |
| Typical facial color error | 11.57 | **7.07** | 2.63 | 2.63 |
| Facial color error, spatial p95 | 37.52 | **24.06** | 6.61 | 6.61 |
| Change in left/right color difference | 13.23 | **4.56** | 1.78 | 1.78 |
| p95 color step between samples | 5.54 | **5.08** | 3.03 | 3.03 |
| DINOv2 cosine against warm-up | 0.873 | 0.873 | 0.971 | 0.971 |

[Evaluation](../../phase3/score_color.py) registers the face once on the unmodified sample for every method. The 11 × 9 interior grid uses Euclidean distance in luma-subtracted RGB against warm-up. The rows are medians over 93 final-minute samples except where noted. The left/right measure compares the two outside groups of four columns. These are proxies on the same two examples used during development. **They do not show that identity is restored.** The last Studio desk frames still have a local tint. The new guard produced identical RGB on 480 of 480 Brick room samples and 224 of 480 Studio desk samples. [All variants](../../evidence/phase3/chroma.csv)

On a different 30.72-second trajectory for each of eight portraits, the guard left **5,692 of 5,896 displayed RGB frames unchanged**. The 204 corrections were all in Brick room. After H.264 encoding and decoding, that clip's median facial color error went from 3.835 to 3.721 and its p95 color step from 0.852 to 0.812. Its file grew by 2,122 bytes. The other seven decoded clips stayed identical. This checks ordinary content at the display rate, with no network adaptation.

**Shared exposure and color correction.** `joint` builds the RGB pyramid once, combines the luma and chroma offsets, then rounds once. [Fast Guided Filter](https://arxiv.org/abs/1505.00996) motivated testing a local linear estimate conditioned on the current image, with a separate 64-level cap control. On the same two long clips the guided estimate changed Studio desk's final-minute luma error only from 3.10 to 3.08 relative to `joint`, while median color error moved from 7.10 to 7.21. It also changed the DINO cosine from 0.879 to 0.889. Those results do not establish a perceptual advantage for the more complicated variant. The combined test uses `joint`, keeping the 36-level cap and avoiding the extra local regressions.

**Five-minute reproduction.** The [same 240 blocks of Studio desk](../../evidence/phase3/cast.csv) matched the previous baseline on all 240 sampled RGB hashes, noise states and terminal latents. At the 24 FPS display cap and after H.264 decoding, the final 1,440 displayed frames had median facial chroma drift **11.68 → 7.20** (−38.4%) and p95 chroma change **1.60 → 1.50** per model tick. The full compressed stream was 25.17 → 25.13 MB. Render p95 with the guard was **545.6 ms** vs 544.9 ms with no added correction. Neither arm missed any of 480 half deadlines. On the sparse MUSIQ sample the mean rose from 52.59 to 53.18.

The corrected result still shows a green edge on the cheek. At 292.48–293.12 s, the lowest adjacent DINO cosine was 0.867 against 0.907 in the control for the same pair. Looking at the neighboring frames, the location and mouth shape still track the uncorrected video while the skin and hair colors differ. Median adjacent similarity across the render stayed near 0.988. This difficult example motivated the correction, so it measures performance on a known failure. It cannot establish a benefit on unseen transcripts or portraits.

## A color correction inside the motion history

Can reducing a color error **before the next generation** prevent a cast from growing? [On Color Alignment in VAE Latent Spaces](https://arxiv.org/html/2610.07072v1) motivated testing a small set of color directions. I estimated the directions afresh for the video VAE. [The calibration](../../phase3/axis_probe.py) perturbs each of the frozen decoder's 128 input channels in both directions by 0.25. Average the resulting 128 × 3 RGB Jacobians over four independent warm-ups. Invert the response using a ridge penalty of 0.015 times the mean squared singular value. Only 384 coefficients are needed. We do not change the decoder weights.

[The check](../../evidence/phase3/color_response.csv) uses four different warm-ups. Each receives five target color fields in both directions, including fields that differ across the two sides. Require median normalized RMS error below 0.65, positive response on every signed target and mean absolute temporal change in the residual no greater than five levels per tick. All four portraits passed. Their median errors ranged from 0.290 to 0.355. The weakest projection onto an intended direction was 0.647 and the largest temporal change was 0.940. A zero edit reproduced the decoder. This tests local controllability of the decoder. The next denoising call may amplify or ignore that direction.

The [history intervention](../../phase3/axis_rollout.py) estimates the tint correction using the most recent complete group. It projects a fraction of this field onto the 128 channels at each location in the 12 × 16 grid. Apply a maximum perturbation of 0.08 RMS across channels. Both halves read the same modified **conditioning** latents. The overlap used by the decoder keeps the actual past frame latents. A reserved copy at the midpoint must still reproduce a continuation after another branch took the scratch space. Compare gain 0 with local 0.085, local 0.21 and spatially uniform 0.21. All four keep `balance` at the output.

**Acceptance check.** Require at least 20% lower median face chroma error in the last 60 s on Studio desk, at most 10% worse on Brick room, and no worse p95 color step or median warm-up feature loss on either. Retain 90% of head, shoulder and mouth motion, no more silent openings and block p95 within 5% of the control with zero missed halves. Run both trajectories even if the first fails. An apparent color win on a different pose could be misleading.

**One clear failure responded to feedback.** In the five-minute Studio desk comparison, local gain 0.21 lowered final-minute median chroma error from 11.67 to 8.08 (30.7%), side-to-side error from 13.03 to 3.77 and p95 color change from 4.69 to 4.30. Uniform gain 0.21 reached 10.65 and local gain 0.085 reached 10.72 on the first measure. Similarity to the warm-up rose from 0.930 to 0.938. Median head and shoulder displacement rose from 1.165 to 1.171 and 0.266 to 0.272, and speech range fell slightly from 0.248 to 0.246. Measured silent openings fell from 39.1% to 35.3%. Block p95 went from 493 to 497 ms with no late windows.

The correction fired in 116 of 240 blocks. Motion state differed in 139, including later blocks where feedback was off. On Brick room the same rule never fired and all 240 states matched. The second trajectory is a useful no-op check, not a second success. The first screen used global output calibration. Next test the same intervention with the local correction at output, using additional starts and portraits. Count actual activations separately from opportunities and require a paired improvement in late color on the activated cases. Reject the setting if any activated case worsens by over 10% or the earlier continuity, motion, speech and timing checks fail.

### What happens when the output already corrects local color?

[Five matched recordings](../../evidence/phase3/combined_feedback.csv) use the same local output adjustment on both sides. Only the treatment sends part of its correction into the next motion history. The first run repeats the original noise. The remaining four runs use new seeds. The original runner compared the actual random state between the two branches, then logged the first run’s reference digest in the four new runs. That field cannot identify a new run's noise. The [updated runner](../axis_rollout.py) saves the observed digest and the [replay](../../phase4/propagate.py) checks the seed, equality between branches and the previous control latent at each step. Each row contains the median error over the final minute. The tail is the 95th percentile across the 99 aligned face cells in each sampled frame, then the median over time.

| Portrait and seed | Blocks activated / 240 | Blocks with changed history | Typical color error | Tail error | Warm-up similarity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Studio desk 170911 | 116 | 139 | 7.14 → 7.77 | 25.30 → 21.08 | 0.929 → 0.938 |
| Studio desk 870053 | 172 | 177 | 8.31 → 8.03 | 34.88 → 21.36 | 0.919 → 0.903 |
| call07 870061 | 0 | 0 | 3.16 → 3.16 | 7.12 → 7.12 | 0.969 → 0.969 |
| call08 870073 | 0 | 0 | 2.81 → 2.81 | 6.38 → 6.38 | 0.962 → 0.962 |
| call10 870083 | 76 | 204 | 1.81 → 1.90 | 5.68 → 5.89 | 0.967 → 0.970 |

**Keep feedback experimental.** The paired median change in typical error over the three activated cases was +0.09, in the wrong direction. Similarity to the warm-up also fell on the second run. The Studio desk defect was real. Both tail scores fell and the final fifth of each video was closer to its start. The first run lost 5.5% on the detail proxy. The call10 trigger altered 204 blocks despite firing on only 76. That is a reason to identify false activations before feeding even small changes into autoregressive state. The detector reacts to changes at fixed image positions. A head moving past a differently colored background could trigger a change without any change in illumination. All 4,800 half windows met the 640 ms target and block p95 stayed within 1% in each pair.

### Are the images sharper?

[VBench's imaging evaluation](https://github.com/Vchitect/VBench/blob/master/vbench/imaging_quality.py) uses [MUSIQ](https://arxiv.org/abs/2108.05997). I ran a [separate diagnostic](../../phase3/score_iqa.py) using the KonIQ weights and no reference pictures. It scores the full RGB frame before compression. Short clips get eight evenly spaced displayed frames at two common viewing sizes. The larger view uses bicubic interpolation when needed. The trajectories get 16 frames from each interval at 512 × 384. The samples exclude dropped display ticks. They are sparse, correlated, and do not measure motion quality or lip-sync. This is not a VBench score.

In the second [eight-portrait exposure trial](../../evidence/phase3/technical.csv), the brightness correction before rounding (`subpixel`) moved the mean from **64.05 to 63.92**, lower on six portraits. The first face-only correction averaged 64.51 vs 64.50. These changes are too small to tell us whether anyone would prefer a given clip. In particular, there is no evidence for a sharpness gain from the brightness correction.

**At matched viewing sizes**, 25 of 32 short runs scored higher for `balance` than for the previous checkpoint at 512. Mean scores were 61.97 vs 61.76. At 640, 29 of 32 favored `balance`, 57.53 vs 57.21. The full decoder path reproduced the original scores at both sizes. Compare within a size only. A native 512 picture and a 640 image reduced back to 512 have different filtering.

The fitted 640 output scored above cubic interpolation on all eight short clips in the first detail panel (58.66 vs 58.21). With changed seeds, the temporal correction scored 56.46 vs 56.08, also higher on eight. It was slightly below the same fitted layer without the temporal correction (56.48). The comparisons share the same two portraits.

### Can one still supply missing detail?

[RefDecoder](https://arxiv.org/html/2605.15196v1) trains a video decoder that attends to the reference. [FS-VAE](https://arxiv.org/html/2612.02680v1) supervises a decoder with information at different spatial frequencies and reports a risk of periodic grain. I used those two observations to design a much smaller [decoder experiment](../../phase3/surface.py). Neither paper's trained model or dataset is used.

One still goes through the frozen VAE. I fit a regularized map from the last 128 normalized decoder channels to the missing high-frequency luminance at the 16 pixels of each patch. The 2,048 coefficients are temporary and specific to the call. A final high-pass removes slow drift. A second version reduces the amplitude and discounts low-contrast regions. Both cap each change at five intensity levels. The controls are an unchanged decoder, fixed sharpening, and an image-only fit over three bands. No motion state changes.

The [CPU check](../../phase3/surface_probe.py) reconstructs a translated, rescaled version of the portrait and nine consecutive generated frames from a different pose on each of eight identities. The latter test puts generated pixels back through the VAE, so it measures reconstruction of previous outputs. It does not stand in for source footage of a real conversation. I report the fit separately. An intervention needs lower median fine-band reconstruction error on both motion panels, no decline in median PSNR, and no increase above 2% in the median temporal error. Periodic bias is checked by averaging the error at the sixteen subpixel phases. Better reconstruction would justify a generation test, not a release.

For the [second check](../../phase3/surface_validation.py), I reserve three disjoint nine-tick excerpts from each of the four existing private reference videos. Only image zero can supply the fitted readout. One variant uses nine rescalings and translations of that one image in a single setup decode, so the fitted layer also sees the VAE's temporal upsampling. Ticks 40–48, 88–96 and 132–140 provide actual reference pixels for evaluation. This test is CPU BF16 and omits the GPU, generator, audio, compression and final display.

The damped readout (`shrink`) was the only variant to clear both initial screens. On generated pixels, median PSNR rose from 43.571 to 43.636 dB, fine error fell from 1.0132 to 1.0097 and temporal error from 0.4814 to 0.4795. PSNR and temporal error improved on all eight portraits. Fine error improved on only four. Edge strength relative to the target fell from 0.962 to 0.941. [Initial scores](../../evidence/phase3/surface.csv)

| Twelve later excerpts | Luma PSNR, dB ↑ | Fine error ↓ | Motion error ↓ | Edge ratio, target 1 |
| --- | ---: | ---: | ---: | ---: |
| Frozen decoder | 41.215 | 1.510 | 0.949 | 0.948 |
| Fixed sharpening | 40.923 | 1.601 | 0.968 | 1.009 |
| Three fitted image bands | 41.377 | 1.439 | 0.933 | 0.888 |
| Hidden features | 41.440 | 1.450 | 0.947 | 0.905 |
| Damped features | 41.321 | 1.478 | 0.946 | 0.935 |
| Damped, nine synthetic views | 41.281 | 1.485 | 0.945 | 0.930 |

Each of the [twelve excerpts](../../evidence/phase3/surface_holdout.csv) gained PSNR and lost less detail by the pixel-error criterion with the damped feature readout. But smoothing can improve this score. The edge ratio got further from one. Conversely, fixed sharpening gave the closest edge ratio while increasing error in every excerpt. These are twelve periods of four videos, not twelve speakers.

I added a contrast control to disentangle the effect. After predicting a local correction, take one bounded Newton step to restore the previous mean edge magnitude using the frame's own high frequencies. `contour` does this for the full feature readout and `faint` for the damped one. The step can restore at most 20% of the existing detail signal. The total change still stops at five luma levels. A flat image needs no step. The first screen uses the same two reconstruction panels. For a candidate to advance it should preserve edge strength to within 1% of the uncorrected decoder and meet the existing PSNR, fine and temporal gates. This is exploratory reuse of the same observations.

`faint` restored motion-clip edge strength (0.962 to 0.962) but **missed the test**. Median PSNR now fell from 43.571 to 43.538 and detail error increased from 1.013 to 1.017. On the twelve reference excerpts, the corrected version held edge strength at 0.948 and still reduced error (1.510 to 1.492), but temporal error rose slightly on eleven. The stronger correction missed both goals on the motion clips as well. Keep the contrast step off. [Motion controls](../../evidence/phase3/contrast.csv) and [reference excerpts](../../evidence/phase3/contrast_holdout.csv).

### Did still-frame calibration improve the generated video?

Each of eight portraits ran for 24 blocks with three outputs. The `fp32` control made the final type conversion without adding detail. Fitting the [local detail readout](../../phase3/surface.py) at session start cost a median 17 ms. I used `shrink` because it performed well on the twelve reference excerpts.

| Output | Mean MUSIQ | Edge strength after coding | Aligned change after coding | Median of block p95s |
| --- | ---: | ---: | ---: | ---: |
| `balance` | 64.05 | 9.113 | 0.917 | 550 ms |
| `fp32` | 64.05 | 9.102 | 0.914 | 550 ms |
| `shrink` | 63.57 | 8.926 | 0.906 | 554 ms |

Each arm met all 384 deadlines. Head and shoulder movement, mouth excursion and DINO similarity to the opening view changed by very little. The lower aligned change in `shrink` came with softer edges on all eight portraits and a lower technical score. This is why I would leave it off even though it helped the reconstruction test. Coding here used four packets per keyframe group. [Motion and detail](../../evidence/phase3/motion.csv) · [Session setup](../../evidence/phase3/polish_exposure_setup.csv)
