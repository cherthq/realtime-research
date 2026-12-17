# Does missing sound cause the motion gap?

This follows the mixed-sequence result. In that study the shift in shoulder displacement remained even on spans entirely inside a single packet. Here we use predicted acoustic context only in a private rendering experiment. No extrapolated sample may be played. Two of the arms use future sound and are excluded from any streaming recommendation.

## Separate the kinds of missing information

The 16 + 7 renderer fills the last 16 of the 39 native audio positions with digital silence when denoising the front. The renderer also decides whether to use the speaking cue for each packet separately. Both could matter. Use a factorial comparison on the same existing four-speech sequence, noise draws, four-step solver and exact schedule.

| First packet's additional 16 positions | Usual per-packet cue | Offline whole-block cue |
| --- | --- | --- |
| Digital silence | plain | oracle |
| Actual later waveform | known | complete |

Re-use the oracle and plain arms of the cue test on transfer. Even *complete* still commits the first 16 latent ticks, decoder and attention at the split. Compare the four cells to the unmodified whole control. Require a waveform checksum, full cue equivalence for the joint oracle, equal RNG endings, and a separate hash-verified split identity control. Report the individual RGB and end-state matches to whole, motion in both packets, net motion, alignment proxies and boundary error at both clocks. A remaining discrepancy includes numerical differences in the two distinct execution layouts, cache reuse, decoder support and accumulated drift. It cannot uniquely identify a bad attention cache.

## Test only the following causal forecasts

Test both development subjects with the same seed as timedev and the same 24-block sequence. The predicted packet is never written to audio history. The core audio for the first 16 ticks and the next seven arrived ticks remain untouched. Compute the final 16 from that prefix alone. Use only the regular cue. Never pass an expected speech flag to a causal arm.

* echo uses the most recent 16 ticks, tapered in for 5 ms then attenuated by one half per eight ticks.
* reflect reverses the same recent waveform sample by sample with the same taper.
* room reverses with a 1/8 amplitude. It tests the effect of a weak nonzero tail.

Require at least −40 dB RMS over the last 80 ms of the permitted prefix. In silence return zeros. Check invariance to replacing all unarrived PCM. Frozen sampling policy and ordinary response. These are guesses for an **unused visual continuation**. Predicted words would be inappropriate for speech or transcription. No loss of real PCM, additional future reads, packet deferral or new trainable weights.

Require both development portraits to meet the [masked-read rules](VISIBILITY.md) for motion, closed-mouth and eye behavior, including a gain in strictly interior 320 ms displacement. Use the smallest improvement across the two portraits to rank passing causal arms. Do not extend failed forecasts. Repeat the factorial even if no forecast qualifies. At transfer require the [earlier envelope](CONFIRM.md), the same landmark checks, no added missed deadlines, and paired support beyond a single initial condition before considering a new rendering policy.
