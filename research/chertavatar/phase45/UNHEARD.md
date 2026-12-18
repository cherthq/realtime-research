# Is cancelled speech still present in the next listening frames?

A [local receiver check](CUTS.md) showed that silent listening can move the mouth as much as an old speech packet does. Measure the effect of one intervention using a synchronized control. A cut inside the second packet of a block leaves the visual history of that block committed. It also leaves raw PCM and encoded audio for words the listener never heard. Can we remove just the latter contribution before computing the next listening packet?

## Design fixed before the first render

Use four distinct 48 kHz fixtures, the two disjoint voiced sections per fixture chosen by [the earlier test](../phase4/cut_trial.py), and both development portraits. Repeat the same test on the other eight portraits even if the intervention fails in development. Keep the raw four-evaluation split, seven ticks of right context, fixed per-portrait seeds, and no brightness correction. A short pilot on one development recording checks instrumentation only. Report any input shortfall, thermal rejection or failed identity check.

Cut 120, 305 or 485 ms into the last 640 ms packet. At the end of that packet emit one more 640 ms listening packet in the next epoch. Capture the following alternatives.

* Full. Model history retains all 32 ticks of previous speech and its usual right support. The audible sink would mute at the cut. The old video continues to the end of the second packet.
* Silent. Both packets used digital silence from the beginning. Same portrait, model state before this block, noise and clocks. This controls for endogenous idle movement.
* Heard. Rerender the second packet using only sound up to the cut and silence thereafter. Keep the original front packet including its seven ticks of context, even when these reach beyond the cut. Only this diagnostic allows a changed second picture sequence. It estimates a possible visual target, not a live editing mechanism.
* PCM. Keep every original picture. Remove just the unheard tail from the rolling 32-tick waveform after the second packet. Leave the compressed acoustic history intact.
* Recode. Keep every original picture. Additionally encode the corrected audio, including the previous left context, and replace the **last 16 archived acoustic positions only**. Verify equality with the actual second-packet history in Heard and preserve the front acoustic positions. All three live alternatives share the same displayed pixels, previous video latent, prompt state, noise sequence and playback clock. No extra denoising is allowed during repair.

All models start from the same warm pose for each comparison. The two chosen sections maximize the lower of the energy in the first and last eight ticks of the speech packet. This intentionally stresses cuts with a substantial unheard suffix. Repeated clips for a portrait share a random stream. Save raw tensors privately with hashes, verify no unintended edits, and time the extra work through the first returned listening packet, inclusive of the history change. No bridge, client, encoding, network or phone time enters this check.

## Decision

Independently measure the central lip aperture divided by mouth width and face position on both the original output and its horizontal reflection. Score the first 400 ms of the new listening picture on the source clock. Require 95% paired tracking on every portrait for a positive finding. The primary outcome is mean absolute deviation of the aperture trajectory from Heard. Report changes in total time above 0.10 and absolute adjacent changes separately, along with the mouth jump and normalized head displacement at the join. Quantify stale ranges for Full, Heard and Silent on the same post-cut tick midpoints in the previous packet, before the first new frame is returned. A 0.04 excursion in three or more tracked frames is a diagnostic only.

Aggregate each condition equally within a portrait, then bootstrap whole portraits. A live candidate needs a reduction of at least 10% in median paired aperture error relative to Full with the upper 95% ratio below one on both orientations. Require no increase greater than 40 ms of open-mouth time, no increase above 15% in median shoulder-independent head displacement or mouth jump, no fresh late listening packet and successful state verification. The gate identifies a future replay candidate. Agreement with a model-based target does not establish perceived quality. No change can erase old pictures after publication.
