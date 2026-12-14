# ChertAvatar research handoff

14 December 2026 · One H100 80 GB · Offline only

**Keep the working demo unchanged.** The primary hypothesis failed. A small predictor trained on rendered latent pairs could run within the compute limit, but it increased mean per-block reconstruction error by 8.5% on held-out portraits and did not recover the weak first word.

## Evening follow-up

[Saved-history recovery results](AUTO14_PROSPECT.md) cover the two archived failures and two additional long silences. Both known blackouts were prevented. The new detector also fired on five of six mild simulated lighting changes, so it remains offline.

## What is worth following up

1. **Handle severe fades separately from ordinary brightness drift.** The original model produced a black frame after prolonged silence with no network or display filter involved. On that replay, keeping the last generator history when a fade first appeared reduced very dark frames from 79 to zero. The same method still left 1,095 frames below brightness 64 on a second failure in a rejected variant. It is a diagnostic lead. A fresh seed stayed bright and never triggered the intervention.
2. **Test the smooth display adjustment in a private comparison.** On two Brick room runs the largest brightness shift fell from 19.20 to 10.72 and from 19.28 to 6.75 levels. The adjustment cost about 0.21 ms per frame at p95. The lamp and clothing could still change. The filter cannot reconstruct lost detail in black frames.
3. **Change how mouth timing is evaluated before training.** The same motion with a simulated exposure change and correction produced different landmark opening times in 5 of 56 clips. Score raw frames, separately review displayed clips and ask independent raters to timestamp real speech restarts.

## Next experiment

Test whether loss of local contrast or an increase in clipped shadows can distinguish a blackout from ordinary lighting changes. Use new unmodified failures, natural pauses and interruptions. Check clothing, identity, visible seams and first-word motion together.

## Reading the evidence

- [Full record](AUTO14.md) and [trial decisions](AUTO14.tsv)
- [Replay instructions](AUTO14_REPLAY.md)
- The [replay guide](AUTO14_REPLAY.md) explains how to regenerate the private figures and contact sheets.
- The 1,936 scored clip records reuse audio, timing shifts, seeds and displayed variants. Only one recorded restart was unflagged. Three additional sources were marked for stress testing. No phone, human preference or live response latency result is implied.
