# Phase 4.5 follow-up experiments

**What should we change in Phase 5?** First find out whether each failure starts in the model, the decoder, playback or the measurement itself.

Follow-up to `7a4adbb` · [Original protocol](DESIGN.md) · [Results](../evidence/phase45/results.md) · [Decisions](CHOICES.md)

**Follow-up record.** The checklist below preserves the plan and gates set before launch. See the [outcomes](FOLLOW_RESULTS.md), [additional controls](FOLLOW_EXTRA.md) and [replay instructions](FOLLOW_RUN.md). A checked experiment can have a negative result.

Use the **four-step, 512 × 384** split renderer. Each packet covers 16 ticks plus 7 ticks of audio lookahead. Keep the 25 Hz source, 24 FPS display cap, 48 kHz audio, prompt, weights and [allocator](RESTART.md) fixed. Use the four-step whole block as the visual reference. The [20-input speed comparison](../evidence/phase45/external_speed.csv) already matched the eager split renderer on all 1,648 blocks and end states at 2.33× its rendering speed. Repeating it is unnecessary unless the implementation changes.

| Order | Question | Proposed owner | H100 time limit |
| --- | --- | --- | ---: |
| A | Can a reply use an earlier playback slot? | Milo | CPU first |
| B | What causes idle mouth motion and sustained low eyelids? | Dun Li | 45 min |
| C | Where does the first color error appear? | Dun Li | 45 min |
| D | Does shortening decoder context reduce body motion? | Dun Li | 30 min |
| E | Which version looks natural to people? | Gary coordinates | Existing clips |
| F | Does a feasible switch improve a real-time replay? | Milo + Dun Li | 60 min, conditional |

First verify the private recordings, portraits, states and original hashes. Mark missing inputs explicitly. Start A and E alongside B. Run B, C, D and any eligible F sequentially on one H100.

The **proposed cap of two hours plus one conditional hour** includes model loads and GPU scoring. Engineering, CPU analysis and review take separate time. Keep scoring off the timing host during F. Record unfinished trials at the cap. Leave the weights, demo and rollback untouched.

## A. Reconstruct the earliest safe switch

The 24 `voiceslot` baseline replays took a median **3.42 s** from the recorded end marker to the first locally audible sample. In a separate 12-pair test, two starts moved earlier and ten tied. On the ties, shorter audio collection saved 252 ms on average, but extra waiting for a render slot and for delivery consumed 249 ms. The next question is when a listening frame becomes irrevocable. See the [recorded turns](../evidence/phase45/turns.csv) and [clock definitions](../phase2/timing.py).

- [x] Reuse the existing eight-stage breakdown from `voice01` and `voiceslot`. For new trials sum provider delay, audio collection, slot wait, render, other preparation, encoded hold, queue and leading silence **per turn**. Keep first sound, acknowledgement and first substantive word separate. Only the arithmetic trace has a substantive-word label. These recordings exclude microphone uplink and phone playback.
- [x] Replay three traces at all 32 arrival offsets, giving **96 paired normal starts** plus the existing delay and stall cases. Compare the existing [sender](../phase2/stream.py) against **one opportunity to switch eight ticks earlier at speech onset**. Keep 16-tick packets thereafter. Include the production cost of any additional checkpoint, cancellation, render, encode and delivery. The [current checkpoint](METHOD.md) supports 16 ticks. First check whether a real eight-tick state exists for the committed prefix. Without it, report only the number of theoretical opportunities. The proposed shift is eight 40 ms ticks, or 320 ms. Any usable saving is still unknown. A silent lead inside a fixed slot was [already tried](LEAD.md).
- [x] Count a switch only if the preceding visual state can be restored exactly, the outgoing idle suffix is still replaceable, audio has arrived, and both the first and following packets fit. Fall back otherwise. Assign every attempt a reason such as late audio, already committed, missing state, insufficient time, eligible or unknown. The policy may use only information available at that instant. Keep the existing [stress cases and 160 ms queued-speech limit](LEAD.md).

**Advance to F only if** the normal paired median saving is positive, the checkpoint path is verified and both normal and stress cases have zero slower starts, zero additional stalls and no new queue violations. If the state is missing, record how many opportunities depend on it and stop at simulation. That result motivates a Phase 5 architecture test. Never solve it by dropping committed pictures or playing voice first.

## B. Isolate motion during silence

In the saved [four-voice loop](MIXED_LONG.md), the central lip gap on 08 grew from 0.4% to 14.7% of mouth width between 80 and 400 ms. On 06 it stayed below 0.4%. The first [920 ms input](baseline.py) was entirely silent. The portraits had different seeds. Both wear glasses, so check eyelid tracking independently.

- [x] Use 02 and 07 only to verify the harness. Cross **4 portraits × 4 seeds × 2 histories × 2 futures = 64 continuations**. Use 08, 06, 05 and 10. Use seeds 130363, 493103, 761887 and 870983 directly for every portrait. This deliberately removes the portrait-dependent seed offset used in the [size study](SEEDS.md).
- [x] Start from a common boundary. Play 64 ticks of silence or 64 ticks ending in speech. Align the random stream at the fork. Supply 32 silent ticks followed by 64 ticks of silence or the same duration containing a word at onset. Run both futures through the normal input queue. Append identical silent lookahead at the end of each clip.
- [x] Verify that only 23 silent ticks reach the first request after the fork. Within each matched prefix, compare the first 16 RGB frames and digest the midpoint state, including retained attention and random state, before the second request. Both must be identical across futures. Later frames may legitimately see the word. Test an identical replay before attributing any mismatch to leakage.
- [x] Add 16 whole-block references for the silent-history, silent-future cells. Start both renderers from the same boundary and give them identical silence, including lookahead. This checks whether splitting contributes to idle motion. It does not require whole and split pixels to match.
- [x] Measure the absolute change in lip gap over 320 ms inside silence, closure time after speech, first-syllable articulation and bilateral eyelid opening. For eyelid normalization, use the same untreated reference cycle per portrait across all its conditions. Score the recorded low-lid events first, then inspect new events lasting at least 400 ms at full rate in original and reflected views. If no long events recur, leave that question open. Mark ordinary blinks, smiles and occlusions separately. Reuse the [face criteria](FACE_LONG.md) and [motion controls](MOTION.md).

**Decide.** A future-dependent prefix after a passing identical replay warrants an input isolation investigation first. Excess motion only after speaking points to testing retained sound and motion history separately. If motion also appears after a silent history, test the opening pose and seed next. For a motion hypothesis, require the same paired effect direction on at least three of four seeds for an affected portrait and agreement on the actual video. Reject changes that freeze the head, erase blinks or suppress the first word. If the detector disagrees with the video, fix measurement first. Treat these selected cases as diagnosis only.

## C. Separate blackout, discoloration and playback artifacts

The [split brightness failures](../evidence/phase45/long_arms.csv) occurred on 01, 03 and 06. On the split renderer, 04, 09 and 10 accounted for 1,808 of the 1,815 later [whole-image green flags](../evidence/phase45/chroma_areas.csv). The [screen](CHROMA.md) flags green coverage more than 0.5 percentage points above the maximum in the first 32 seconds. A green monitor can trigger the same measurement as a broken face.

- [x] Start with [04 around blocks 283–311](PATCH.md), 04 at 174–185 as a provisional healthy window, and 10 as a background control. Locate the earliest visible defect separately on skin, clothing and background. Track luminance and color separately in each region against the healthy window. Report brightness excursions and changes in skin color against the matching whole-block control, plus event counts and duration. Use full-rate samples to time an event. Sparse samples can only bound its onset. Compare raw and encoded pictures at identical source ticks. A new local encode can test the codec but cannot reconstruct past network delivery.
- [x] Verify a byte-exact plain replay from `gridtape04` where the [saved boundaries](boundary.py) are available. Decode the **same latent sequence** with regular and shortened decoder support. Preserve overlapping temporal context. Compare to the known dark-event [noise control](AXIS.md) separately.
- [x] If both decodes fail, swap only the previous block’s visual history with a verified healthy boundary from the same portrait and audio phase (a multiple of 25 blocks away). Confirm compatible states and identical audio first. Test the reverse transfer and a healthy-to-healthy swap to detect splice artifacts. Keep reference, audio, random draws and decoder fixed. Include an unchanged restart. Check the same mechanism on 09 if replayable. If the state is missing, retain 09 as visual evidence only.

**Decide.** Encoded-only damage directs work to media delivery. If the decoder controls a defect on the same latents, prioritize its temporal context. Shared damage alone cannot establish cache drift. Require a reproducible response to changing history before proposing a memory fix. Retain paired early and late frames, including negative cases.

## D. Complete the resolution comparison

At 32 display intervals the 640 × 480 configuration retained 86.7% of the shoulder displacement measured at 512 × 384 in the [four repeats](../evidence/phase45/size_effects.csv). Decoder context changed along with resolution. Check whether smaller displacement reflects reduced movement inside packets or fewer jumps at the seams.

- [x] Reuse regular 512 (`rnd1s` through `rnd4s`) and short-decoder 640 (`bigseed1` through `bigseed4`). Add **only short-decoder 512** using the [detail512 recipe](DETAIL.md) with the four [repeat assignments](SIZE_REPEAT.md). Preserve the original portrait offsets here. Four seeds × eight portraits × 24 blocks = **768 new blocks**. Check each outgoing state against regular 512. Pixels may differ.
- [x] Compare regular vs short at 512, then short vs short across resolutions on the same display grid. Include a simple 512 upscale as a display control. Report all 32 pairs, both landmark orientations, lip timing, aperture, image detail, and shoulder displacement at 320 ms, 1.28 s and 2.56 s. Aggregate within portrait first. Reuse the 20,000 portrait bootstrap draws. The cross-size comparison still changes the noise grid and implementation.

**Coverage.** The [completed comparison](FOLLOW_RESULTS.md#d--decoder-context-and-resolution) distinguishes exact 1.28 s at 25 Hz from 32 displayed intervals spanning 1.32–1.36 s. The surviving 640 records support motion, eyelid and aperture comparisons. Fresh 640 detail and calibrated lag comparisons require the original RGB and landmark series, which were unavailable. The 512 and resampling controls include both checks.

**Decide.** If the motion loss is already present at 512 with shorter context, prioritize the decoder. If it appears only at 640, examine the larger rendering path. Both may contribute. Retain 512 unless the [picture criteria](DETAIL.md) pass, including 95–115% median movement at each scale, at least 95% face tracking, a gain above one MUSIQ point at both sizes and no similarity, speech or eye regression. If the raw images or scoring budget are unavailable, report the available contrasts and keep 512. Even a pass only warrants a paced 640 follow-up. Its [6.5 ms minimum margin](../evidence/phase45/pack_clock.csv) leaves little room for live delivery.

## E. Check perceived quality without rendering again

- [x] The existing 11-pair review uses only 07. Instead, use the [long comparison exports](LONG_COMPARE.md#private-clips) for all eight transfer portraits. Crop the original panels without method labels. Pair whole four vs split four and split four vs split two, at both early and late windows (2.56 s each). Keep the same audio and clock. This gives **32 comparisons**.
- [ ] Randomize order and left/right assignment. Ask five independent authorized reviewers which looks more natural at real speed. Offer A, B, tie or neither, plus defect tags for eyes, mouth, head/shoulders and color. Keep all 160 judgments separate from automated scores. Report outcomes by portrait, comparison and time window. Short clips cannot establish uninterrupted 30-minute naturalness.

**Decide.** Inspect every case where at least four reviewers flag the same defect or prefer the same arm. Compare their notes with motion inside packets and jumps at packet boundaries. A quieter head can reflect fewer jumps. With no independent reviews, record preference as pending. Do not infer it from movement magnitude or five ratings of one face.

## F. Verify an eligible switch at real speed

Only run if A passes and the earlier state already exists or can be obtained within the measured budget. Use the unchanged four-step worker in isolation. Compare baseline and candidate on the three recordings at offsets 3, 5, 11, 13, 17, 19, 25 and 31. These are additional receiver offsets on familiar speech. Alternate which version runs first across pairs and use the same starting state. Add the [16 matched interruption cases](SINK_REPAIR.md). That is 24 start pairs and 16 cut pairs. Include fallbacks and failed attempts in the result.

Report local median and p95 first-audio delay for each arm, paired differences, meaningful-word timing where annotated, mute time and last stale picture. Report the lower and upper word-onset bounds separately. Check lip offset on decoded output with the [shifted-audio controls](WORD_CLOCK.md). Require a positive median gain on the annotated trace, no worse p95 there, no new gaps or missed deadlines, exact noncancelled samples, zero stale audio and no worse lip-sync or stop latency. Report individual offsets because eight observations give a weak tail estimate.

**Later device check.** A pass justifies a separate paired phone test. Record the caller’s final sound and first meaningful reply on one external clock. Pair identical questions across versions, including search and camera turns. Score greeting, acknowledgements, visible lip offset and interruption stop delay separately.

## Exit decision

Record each comparison as supported, rejected, inconclusive or blocked, with revisions, hashes, failures, GPU minutes and private evidence IDs. Reject timing runs with thermal counter increases. Keep earlier failures in the ledger. Summarize by portrait or recording before pooling. Frames and offsets do not add independent speakers.

Close the diagnostic work once A–D have decisions, E has ratings or an explicit pending status, and F has a result or a documented reason to skip. Prioritize Phase 5 by the mechanism that reproduced across controls. Require new portraits, fresh speech and a full 30-minute run before promoting a visual fix. Report device latency only after a measured phone test. No trial here establishes a leaderboard ranking.
