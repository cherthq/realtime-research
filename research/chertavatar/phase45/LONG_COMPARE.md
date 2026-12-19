# Does the movement tradeoff last for half an hour?

The short mixed-sound controls suggest a measurable difference between a 32-frame four-step block, two four-step 16-frame packets and two two-step packets. That result need not persist when generated history is recycled for half an hour. Repeat the [eight raw transfer trajectories](VALIDATION.md) for **whole four-step** and **split two-step with the existing student**. Use the original unmodified split four-step trajectories, with no brightness correction, as the third arm. Keep all three methods in the table even if an early result favors one. These are matched, previously used portraits and a looped input, not 24 independent conversations. No configuration choices depend on the outcomes.

* Use the registered portrait, seed, opening, audio stream, 1,407 blocks, 25 Hz clock, raw RGB and 512 × 384. Alternate which new arm goes first. Check the saved pre-block random stream hashes, 45,024 media ticks, the common input hash and every sampling position, and compare both arms to the matching split reference. A different pre-block random stream invalidates a pathwise comparison. Verify the 24 Hz mask over each trajectory. The first 89 ticks are opening context.
* Primary comparison is the median over eight subjects of paired log shoulder displacement ratios at 8, 32 and 64 source intervals over spans clear of severe darkness. Use the original 95–115% descriptive envelope at all three scales and report coverage. Use the earlier two-sided percentile bootstrap over subjects, not over frames. Compare the packet split (split four vs whole four), the two-step student (split two vs split four) and the full difference (split two vs whole four). Also show opening and end windows, unrestricted and active/quiet motion separately. Compute ratios within each pair. Never infer better gestures from more movement.
* Use the earlier [face criteria](FACE_LONG.md) on the same timeline, on raw and flipped views. On fully sampled excerpts report the time in sustained partial closure. On 56 whole 32 s cycles report aperture and opening of the mouth in the fixed quiet interval. Compare only matched, tracked, sufficiently bright ticks. Report all missing observations. The eye normalization uses the comparator's first-cycle 90th percentile aperture. No inference about subtle blink time from sparse samples.
* Score every tick for severe and near-black exposure, jump events, excessive brightness, and unchanged samples. Use the split four first-cycle reference for all three methods and repeat using each path's first cycle. Include both source and 24 FPS simulated masked results. Compare appearance and edge changes between the first and last four cycles on matched audio phases. Image embeddings are descriptive appearance measures. Include terminal drift even when the path recovers from earlier defects.
* No quality or speed promotion from this test. Do not combine independent runs into interleaved timing pairs. CPU readers can run concurrently with other render jobs here. The separate timed controls apply for performance.

## Replay

Use the [same worker](README.md) and `callNN` ID and seed table in [VALIDATION.md](VALIDATION.md). Substitute `wNN` for whole and `dNN` for the two-step student. The reference is `cNN`. The `regions` job must be accessible in the same output directory.

```sh
# Example for call01
CHERT_LIMIT=2600 bash phase45/run.sh gpu longw01 duration --mode whole --steps 4 --portrait call01 --seed 127135 --cool .27 --record-rng
CHERT_LIMIT=2600 bash phase45/run.sh gpu longd01 duration --mode fast --steps 2 --portrait call01 --seed 127135 --cool .27 --record-rng
for job in w01 d01; do
    CHERT_LIMIT=2200 bash phase45/run.sh cpu "drift$job" drift "long$job"
    CHERT_LIMIT=1900 bash phase45/run.sh cpu "mirrored$job" mirror_long "long$job"
    CHERT_LIMIT=1850 bash phase45/run.sh cpu "move$job" posture "long$job"
done
# After the eight pairs and their original reference measurements
python -m phase45.long_compare "$CHERT_OUTPUT" "$OUT"
```

## Private clips

Before clearing temporary RGB and after the [mixed runs](MIXED_LONG.md) have completed, generate short movies showing the same sound over the start and end of each run. The original 24 FPS display schedule is held over the 25 Hz source grid. The command verifies that all inputs match their own traces. Keep exports private.

```bash
umask 077
people="01 03 04 05 06 08 09 10"
CHERT_LIMIT=450 bash phase45/run.sh cpu motionlong review_long --people $people
CHERT_LIMIT=450 bash phase45/run.sh cpu motionmix review_long --mixed --people $people
mkdir -p "$PRIVATE/motion_long" "$PRIVATE/motion_mix"
cp "$CHERT_OUTPUT"/motionlong/*.mp4 "$PRIVATE/motion_long/"
cp "$CHERT_OUTPUT"/motionmix/*.mp4 "$PRIVATE/motion_mix/"
```

Run the [color audit](CHROMA.md) to generate and stage the corresponding contact sheets. Use the review option there to reconstruct the time labels and open the resulting local HTML file. This viewer labels methods. For human preference work, use a separate randomized, blinded comparison.
