# Preserving motion between speech packets

A shoulder can travel less because the model depends on less audio, or because a visible jump at the boundary disappeared. The jump is a delivery problem. Track net displacement, motion strictly between seams and displacement after replacing the seam velocities with interpolated values separately. Count stillness and isolated reversals. Keep the actual 24 FPS display holds and separate 25 Hz readings.

## Development before the combined recording

Two portraits, 24 blocks each. A composition-specific posture prompt was tested at the visual text attention queries. It reduced some quiet mouth motion, but the wider cue increased sustained low-aperture time on both portraits. A readout at the decoder leaves states, speaker conditioning and the full latent sequence unchanged. We require the unmodified decoder in the same instrument to match all 48 source hashes and states. Test visible effects separately from cost. The multi-decode screen is deliberately slower than real time.

The first readout screen tests the difference between each shoulder code and its pair mean, the preceding code, or a two-code trend. Amplifying first differences increased displacement inside packets, but also increased midpoint error. The 0.30 pair treatment improved 320 ms displacement between seams by 8.2% and 7.2% on the two development portraits, with typical seam velocity changing by −0.7% and −14.9%. The 0.15 trend raised typical seam velocity by 3.2% and 4.5%. These are diagnostics on the development sequence only.

## Second screen

Use two trend strengths and a combination of within-pair contrast and half as much two-code trend. Apply the spatial weight from the portrait only to the readout, with no new trainable parameters and no changes to audio or committed state. Shift the weight to the top of the scene and invert the residual as controls. A pair is inside one 16-tick packet. The earlier two codes are observable when the first packet decodes. No filter reads the next packet. The filtered support is transient.

Prefer a method with positive motion change on both portraits in strict interiors, at most 10% extra typical seam velocity per portrait and at most 15% extra p95 midpoint or block error. Inspect changes at 1.28 and 2.56 seconds, with the direction and displacement controls. Include the closest development choice on the mixed recording even when exploratory. For a positive claim require the initial [confirmation criteria](CONFIRM.md), including comparison against the original whole four-step renderer, ordinary speech and later human assessments. Separate any evidence of improved displacement from a judgment about whether it looks natural.

## Localized eye readout

[DEMO](https://arxiv.org/abs/2510.10650) and [GoHD](https://arxiv.org/abs/2412.09296) treat gaze and head or mouth behavior separately. We do not use their networks or supervision. The localized prompt in our first screen still affected the rest of the body. Can a linear readout of a frozen clean code detect prolonged closures accurately enough to consider a separate intervention on the decoding path?

For the two original 30-minute runs, measure one aperture per 8-tick code at tick 2. Use the average aperture of the two eyes relative to the first 100 samples. Exclude missing landmarks and severe exposure failures. Fit a ridge probe on the first 32 audio cycles only, skip one complete cycle, and check it on later codes. Compare with a horizontally displaced patch and a 32 s shift that preserves the input sound. Restrict inputs to the eight tokens nearest the original eye band with the spatial mean removed. No gesture labels, model training or code editing. Use the false positives to judge whether this signal is useful. For intervention work require r above 0.6 and at least 70% precision and 50% recall for samples below 0.70 in both trajectories. Even a good diagnostic does not establish that moving along its direction will yield a natural eye motion.
