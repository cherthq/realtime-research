# Can a decoder feature distinguish slow closures from quick blinks?

The first eye probe on transformer codes tracked opening moderately at one sample per 320 ms. Two consecutive low predictions had low precision. Never use it to drive an eye correction. The next question is whether the last **frame-rate** normalized feature map of the video decoder can separate incomplete closure from normal blinks reliably enough to even attempt a correction.

[DAWN](https://arxiv.org/abs/2410.13726) models blinking separately. [Visual concept steering](https://arxiv.org/abs/2611.19440) motivates testing activation contrasts. This diagnostic uses different layers and controls. It does not reproduce either paper.

## Lock before the first feature pass

* Use the same four-step split generation on call02 and call07. Fit an individual linear probe from the existing rawfour01 24 blocks once per portrait. Reserve the independent four-utterance timedev sequence for testing. Do not mix frames across the boundary. Use the normalized local feature map around the eyes as defined from the reference image alone. Read once per output tick. No intervention or change to the diffusion model. Require matching RGB and end state against every saved block.
* Target is the mean of left and right landmark openings, each divided by its own 90th percentile over the fitting sequence. Keep that scale fixed. Check standard and horizontally mirrored measurements independently. Evaluate a time-displaced control. Disable the intervention if coverage is below 95%, if held-out correlation is below 0.75 or if either sensitivity or precision at 0.65 of the reference opening is below 70% on either development subject. Evaluate sustained closures of at least ten ticks separately. Correlation alone is insufficient.
* If it passes, ask whether adding a small direction from each subject's short matched open and closed pairs affects the eye without changing the rest. Apply only to the final frame-rate decoder feature map during a prolonged partial closure. Include the reversed contrast, equal-sized off-target treatment and unchanged decoder. Keep raw predictions, the ordinary landmark readout, mirrored trajectories and mouth, speech, shoulder and blink checks. No direct compositing, frame removal or repeated image. Changes need matched transfers and a separate single-pass latency test before consideration. If it fails, report the diagnostic and leave the renderer untouched.

A probe tests whether the input information is present. It is a portrait-specific calibration on generated video. No human substrate, blink labels, identity permissions beyond this evaluation, or changes to deployed weights are inferred.

### Correction to the first capture

The first feature jobs lidcalc and liddev used phase3.lip_attention.location. That helper returns the mouth. Their eyesdense result is invalid for the eye hypothesis. Leave it in the ledger and do not count it as an eligible test. The low-resolution ocular and prompt experiments independently read the eye regions. Repeat the high-resolution study under lidtrain2 and lidtest2 with the image-verified eye region from profiles.eye_region, reject a center at or below the mouth, save the box and require it to match across recordings. The same decision thresholds, speech and withheld sequences apply.
