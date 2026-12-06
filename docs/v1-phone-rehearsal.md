# Phone rehearsal

Run this on a dedicated test window with the usual `chert login` / `chert dev`
connector. Keep a known-good release and private settings for rollback. Do not
replace a connector while its line is occupied.

## Capture

Record the receiving phone's screen and speaker together. First check that the
capture actually contains call audio; otherwise use a second device and measure
its own recording offset. Record phone/OS, connection type, source revision,
configuration and call ID. Keep caller identity and recordings private.

For repeatable audio/video markers, use the separate opt-in
[phone fixture](../facetime/probes/README.md). It does not use the GPU or establish
normal-answer latency. Native device clocks are specified in the
[handoff](facetime-native-timing-handoff.md).

## Conversation sequence

1. Connect and wait quietly, then ask a short question. Record setup time
   separately. Caller-first still depends on the managed silence-watchdog policy.
2. Ask at least ten fixed short questions, with repeat runs where practical.
   Mark the last caller phoneme and the first audible meaningful answer. A filler
   or checking phrase is a separate first-sound measurement.
3. Interrupt during speech, during retrieval and immediately before replacement
   speech. Measure caller-onset to the end of obsolete voice and inspect new words.
4. Pause within a question, say a quiet short phrase, and add a backchannel while
   the avatar speaks. Check false cuts and clipped onsets.
5. Ask a document question, a current web question and show an object to the
   camera. Follow up and correct a remembered fact. Verify the spoken answer.
6. Check two-line captions, status changes, cancellation clearing and fading.
   Model generation must not be reported as audible playback.
7. Run a full five-minute call, reconnect, then test a third caller waiting while
   both GPU slots are busy. Verify cleanup and next-caller character isolation.
8. Repeat the same inputs on a weaker connection; compare Fit framing, picture
   detail, audio continuity, stalls and recovery. Do not force an unsafe bitrate.

## Acceptance

Report every sample, median and empirical p95 with the sample count. Small runs
are exploratory. Target phone meaningful-reply median ≤3 s and p95 ≤5 s, with
≥20% paired median improvement and no tail regression. Target absolute marker
offset p95 ≤100 ms, no sustained offset >150 ms or increasing five-minute drift,
and obsolete-voice stopping p95 ≤500 ms after caller onset. Include capture
uncertainty and review articulation independently of markers.

Reject missing/duplicated words, growing queues, stale captions, false cuts,
wrong-call context or accumulating visual corruption. A successful server
receiver, unit suite or track publication cannot close a phone gate. Preserve
failures and summarize them in the [experiment log](avatar-experiment-log.md).
