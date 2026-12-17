# ChertAvatar Phase 1 checklist

Can the two-step renderer follow the speaker’s mouth timing through pauses and interruptions while preserving articulation, body movement and compute cost?

[Baseline study](README.md) · [Timing intervention](replay/transfer.py) · [Measurement code](reduce.py) · [Recorded scores](evidence/transfer.csv)

## 0. Starting point

- [x] Freeze the reference at commit `d280bc3`. Retain the two-step joint renderer as the primary control and four-step as the visual reference.
- [x] Reproduce the 32 prompt and 48 attention outputs. Keep the development set separate from new evaluation data.
- [x] Record the failure modes. Choosing the preceding block using known restart times reduced median absolute opening error from 260 to 60 ms. Both clean openings landed on a block boundary. Two of eight replays lost more than 20% of first-word movement. Three possible motion discontinuities were flagged.

[Results and reproduction steps](PHASE1_RESULTS.md) · Steps 1–3 completed on 14 December. Checkmarks indicate experiments completed. The candidate failed the deployment criteria.

## 1. Test whether the mouth follows speech or the block boundary

- [x] Extend the paired replay harness to shift the recording against the renderer clock. Preserve the original relative audio, video and event timing. Adjust the output crop and reference labels together. Keep the same warm-up, random seed and history across methods at each offset.
- [x] Start with the one unflagged recording, two portraits, shifts of 0, 8, 16 and 24 ticks, and two methods. These 16 renders compare joint generation with the known-restart intervention. Verify zero-shift hashes before interpreting the other shifts.
- [x] Exercise all 32 block positions in 40 ms increments on the unflagged recording. Run the three flagged recordings separately as stress cases. Recompute the preceding block for every shifted event.
- [x] Plot recorded and generated opening times on the renderer clock, with block boundaries marked. Report timing error by position, how often openings cluster at boundaries and how far they move when the input moves. Record already-open windows and missed openings separately.
- [x] Check whether the opening stays on the same boundary as the recording moves. It did not. Retain whole-block control only as a comparison because of articulation losses.

## 2. Implement a control signal that works during a live call

- [x] Use only available audio within the current 32 ticks and seven permitted lookahead ticks. Reserve known restart labels for scoring and the diagnostic control.
- [x] Compare the frozen volume threshold, the existing past-only classifier and a simple rule based on the trailing quiet interval. Include pauses that share a block with active speech.
- [x] Apply a listening cue only to the quiet portion of the current block. Begin with the last eight-tick latent cell. Compare a gradual blend with an abrupt switch. Preserve reference tokens, committed history and the speaking portion.
- [x] Run paired controls for unchanged conditioning, a zero-strength update and intentionally mistimed cues. Check that disabled intervention reproduces the original frames.
- [x] Change unseen audio beyond the permitted cutoff and verify exact prefix equality. Include mid-word stops, immediate restarts, continued speech, quiet input and backchannels.

## 3. Preserve articulation and movement

- [x] Measure signed and absolute opening error against the recorded mouth, pause aperture error, false openings and closure after interruptions. Check the first 400 ms of resumed speech for lost movement and missed visible openings. Individual phonemes remain unverified.
- [x] Compare head, shoulders, eye movement, blinks and background stability. Inspect matched clips at the worst transitions. Motion magnitude alone cannot establish naturalness.
- [x] If mouth control alters head or torso movement, compare a face-local residual against the full-frame update. Test early, middle and late layer groups before choosing where to train.
- [x] Repeat the strongest candidates on additional seeds and unused portraits. Count independent recordings separately from portraits and timing shifts.

## 4. Check cost, drift and resolution

[Results and reproduction](SCALE_RESULTS.md) · Completed offline on 14 December 2026. The candidate failed the visual stability check.

- [x] Keep BF16, the two-step sampler, 25 Hz model clock and 24 FPS presentation cap. Measure full-block cost, the first synchronized batch after warm-up, peak allocation and missed compute deadlines. Phone playback remains unmeasured.
- [x] Compare the same 614.4-second replay at 512 × 384 with inserted silence. Check brightness, clothing, face crop similarity and motion. Identity and naturalness still need independent validation.
- [x] Check the experimental token geometry and memory, then compare 512 × 384, 640 × 480 and 768 × 576 on matched short replays. The higher resolutions are exploratory capacity tests because the original articulation criteria remain unmet. Serving settings are unchanged.

[History isolation follow-up](PULSE_RESULTS.md) · Six paired trajectories and eight restart checks completed. The lower-face cue failed pause control. Keep the demo unchanged.

[Selective history](SELECTIVE_HISTORY.md) · The two-pass diagnostic recovered one first-word loss. The 5% compute limit failed. No demo switch or training.

[Single-render follow-up](AUTO14.md) · Synthetic residual fitting, crossed RNG studies, long-run exposure tests and failure recovery. Keep the original demo. [Ledger](AUTO14.tsv) · [Replay instructions](AUTO14_REPLAY.md)

## 5. Decide whether to train

The following are proposed screening criteria. Lock them before reviewing the new runs.

- [ ] Target median absolute opening error at or below 100 ms on unflagged cases, improvement over joint rendering across block positions and no worse p95. Check that motion follows the shifted reference. A better pooled median alone is insufficient.
- [ ] Require no new missed openings, no new first-word excursion losses above 20% on unflagged cases, and no new visible jumps. Report stress cases separately.
- [ ] Require identical committed prefixes, no extra lookahead, no new deadline misses and p95 compute within 5% of the matched joint control.
- [ ] Save the configuration, input digests, per-case measurements, failures, timing plot and private comparison clips. Update the architecture figure with measured decisions and label untested components.
- [ ] If a simple rule passes, keep it as the baseline. If a localized cue works only with known timing, train a small predictor on approved new recordings. If even known timing fails, revisit the conditioning path before training.

## Parallel data collection

- [ ] Collect consented, synchronized agent-to-human sessions with separate audio tracks, upper-body video, visible listening, natural pauses, interruption timestamps and corrections. Include mixed speech and silence within 1.28-second blocks.
- [ ] Split by person and recording session before extracting clips. Reserve unseen speakers for confirmation and blind preference testing. The current four recordings support diagnosis only.

No new data collection is needed to begin the timing sweep. Leave the working demo unchanged throughout Phase 1.
