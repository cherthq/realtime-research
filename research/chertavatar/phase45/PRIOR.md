# Can a summary of recent sound replace the silence in future positions?

The [future-information experiment](SUPPORT.md) recovered much of the missing movement when the true later waveform and speaking decision were both known. Repeating the waveform and deleting audio keys failed. Try to estimate the low-frequency component of the **encoded conditioning**, while holding the occupancy, time coordinates, audio history, speaking cue and output audio fixed. The experiment has two separately falsifiable questions. Does the estimated conditioning get closer to the actual codes when they arrive? Does it also retain natural movement proxies at the same packet cost?

## Locked before the run

Use the [two development portraits](VISIBILITY.md), 24 blocks of four recorded utterances each, seed 907117 plus the usual portrait offset. Keep the exact untrimmed four-evaluation split. Check against the original timing run. The first packet still gets exactly 23 real sound ticks and the second gets its own 23. At the front, compute the mean of the last eight **committed-side** sound codes from this window. For provisional position j in 0…15, move the normally padded acoustic code towards that mean with weight a × 2^(−j/8). Change only the sound features seen by the four front evaluations. Do nothing unless RMS over the last 80 ms of available PCM is at least −40 dBFS. Apply no waveform transform and run no extra model evaluation. Do not keep the provisional codes in the audio history.

* Compare a = 0.5 and 1 with the plain path. The wrong-direction control has a = −0.5. A second control at 0.5 uses the first eight codes instead of the last eight. Log the actually available prefix, subsequent arrival and squared acoustic prediction errors at the second boundary. Do not expose the true suffix before the first packet has finished. Require the complete no-op trajectory to match all 48 original RGB and state hashes. Verify that audio codes retained after each second packet are the same across methods, including active interventions. Treat each of the 24 sound segments as one observation even though it appears on both portraits.
* Require both the aggregate relative squared error over active windows and the median active per-window ratio below 1 against the padded baseline. Check that each beats the corresponding earlier-window and opposite controls. Count non-improving windows. Define those comparisons only with positive finite denominators. Use the [previous movement, face and timing gate](VISIBILITY.md) and at least a 2% gain in interior displacement for each portrait, with zero late packets. Rank qualifying positive settings by the smallest interior gain, breaking ties by lower aggregate squared error.
* Only a candidate meeting both requirements may continue to the eight transfer portraits, the original 95–115% envelope, other seeds and cancellation tests. Do not train on the transfer examples or count this development screen as evidence of natural gestures. If the sound error goes down without a visual benefit, reject the change and record the dissociation. No release changes.

The front intervention runs only inside a private replay. The post-packet measurement and tensor hashing are outside the timer. Timing of the plain arm also includes the monitoring hook. The independent uninstrumented comparison remains the speed result.

## Reproduce

Prepare `timedev` and the usual private landmarks and masks first. Keep the same recording, image IDs and order as in the [timing controls](ALIGNMENT.md).

```bash
CHERT_LIMIT=921 bash phase45/run.sh gpu prior01 screen --kind prior --mixed --seed 907117 --blocks 24 --portraits call02,call07 --arms plain near fullmean earlier away --cool .36
CHERT_LIMIT=2000 bash phase45/run.sh cpu face_prior landmarks --mirror --processes 5 --arms rplain:prior01:plain rnear:prior01:near rfullmean:prior01:fullmean rearlier:prior01:earlier raway:prior01:away --portraits call02 call07
CHERT_LIMIT=2000 bash phase45/run.sh cpu motion_prior vectors --jobs 5 --arms rplain:prior01:plain rnear:prior01:near rfullmean:prior01:fullmean rearlier:prior01:earlier raway:prior01:away --portraits call02 call07
CHERT_LIMIT=400 bash phase45/run.sh cpu events_prior events face_prior
CHERT_LIMIT=400 bash phase45/run.sh cpu behavior_prior behavior face_prior
CHERT_LIMIT=400 bash phase45/run.sh cpu face_report_prior face_report face_prior --blocks 24
CHERT_LIMIT=400 bash phase45/run.sh cpu movement_prior movement motion_prior
CHERT_LIMIT=400 bash phase45/run.sh cpu rhythmprior rhythm face_prior/motion_prior
python -m phase45.prior_report "$CHERT_OUTPUT" "$OUT" prior01
```
