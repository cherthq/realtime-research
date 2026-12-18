# New joint test of the 100× dark-frame claim

In the first eight transfer runs, 581 severe dark ticks became four. The denominator came from only three subjects, on a looped sound track and a single initialization for each subject. Additional bright frames and visible appearance errors made the candidate ineligible for deployment. Keep those decisions. Do **not** tune or select a different rule on this check.

## Frozen challenge

* Use the same eight transfer images. Change both the soundtrack and the random draw to test robustness to the joint change. A failure cannot identify which factor caused it. Use 901.12 s per trajectory (704 blocks at the 25 Hz source clock). This is a fixed 15-minute request rounded up to complete blocks, with no restart, periodic correction or substitution of a cached picture. All effects and count thresholds refer to the completed blocks. The first 5 and 10 minutes are secondary views.
* Repeat exactly 768 ticks of the original four-utterance mix with 32 additional silent ticks to form a 32 s cycle. Retain all speech and the usual causal support. Each of the four 160-tick sources has been seen previously, but the cycle and initializations are new for the long measurement. Measure the center of the silent gap across the seam. The fourth source ends at tick 755 (exclusive), so use only ticks **763–799** and **0–28**. Exclude the first eight samples on either side of speech throughout.
* For image callNN choose seed 384031 + NN. Alternate order over the eight images sorted numerically. Start with plain, then weak on call01, reverse on call03, etc. Keep the exact raw, 512 × 384 four-step 16 + 16 renderer, the approved reuse policy and the untouched 280 ms of right context. Count all attempts and waits. Qualify each pair with identical PCM hashes, pre-block random sequences, sink, opening image, timing and RGB up to the first correction.
* Count every frame below half the corresponding plain first-cycle median. Repeat on the 24 Hz hold mask and at the 10% threshold. Count overbright frames, jumps, frozen steps, missed packets and the number of initially unaffected portraits with new faults. Test the **sum-of-counts** 100× criterion at full length, only when both counts are positive. With no control failures the ratio is undefined. With zero residual failures report the counts without an unbounded multiplier. Resample paired portraits, and show the number of involved portraits. Do not call a large ratio on an isolated defect a rendering or quality improvement.
* Keep secondary motion, eye, silent mouth and similarity summaries on the respective matched, bright time samples, including both landmark orientations and sparse versus dense timing. Assess central motion at 320 ms, 1.28 s and 2.56 s on the earlier displacement criteria. Show median paired change and resampling limits. Reject an unqualified recommendation for increased severe/near-black, frozen, jump, overbright or missed frames, movement outside 0.95–1.15, unresolved face damage, or insufficient evidence. A lack of failures on the same familiar portraits is finite evidence. Human preference and device playback remain separate.

## Run

Use the same setup as [the eight long controls](LONG_COMPARE.md). For each of the eight pairs, set JOB to `mixcNN` or `mixxNN` and GUARD to `plain` or `weak`, respectively. Run the three readers on the corresponding lower-case suffix (e.g. `c01`), with names `mixdriftc01`, `mixpostc01` and `mixmirrorc01`. Keep the hashed audio, random stream and exact opening. RGB can be released after trace validation and all readings.

```sh
CHERT_LIMIT=1800 bash phase45/run.sh gpu "$JOB" duration --mode fast --steps 4 --portrait "$IMAGE" --seed "$SEED" --cool .27 --seconds 900 --record-rng --mixture --guard "$GUARD"
CHERT_LIMIT=1200 bash phase45/run.sh cpu "mixdrift$SUFFIX" drift "$JOB"
CHERT_LIMIT=1200 bash phase45/run.sh cpu "mixpost$SUFFIX" posture "$JOB"
CHERT_LIMIT=1200 bash phase45/run.sh cpu "mixmirror$SUFFIX" mirror_long "$JOB"
python -m phase45.challenge "$CHERT_OUTPUT" "$OUT"
```
