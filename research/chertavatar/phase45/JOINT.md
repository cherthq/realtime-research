# Does the 40 ms timing change survive the brightness correction?

The one-tick shift improved the lip-offset diagnostic in both sets of audio, but it added 886 dark ticks on 20 public cases. The original weak correction eliminated dark frames with a visible appearance cost. This final, exploratory interaction test asks if one timing effect survives under that same correction. It cannot establish that either component makes the avatar look more human. Do not adjust the timing per prompt, change any exposure threshold, substitute a different correction or drop a difficult subject.

1. Reuse the identical public inputs and the original split, one-tick shift, and mean correction. Generate the missing fourth arm with the same seed and causal sound budget. Compare RGB and state with the unguarded one-tick version before the first correction. Check identical sound, clock, cue and random state throughout.
2. Pair the predicted timing error and zero-shift distance against both unshifted controls on the common scheduled intervals across all four methods. Give preference to a median absolute-error reduction of at least 20 ms, upper endpoint at most zero, calibrated injected delays, no increase in median distance and no decrease in the number of scorable intervals. Compare the timing improvement with and without the brightness intervention.
3. Against weak correction, require no extra dark, black, frozen or late source frames, no loss of more than one point in median MUSIQ and no additional jump event. Against split require the 95–115% central movement envelope at the previous coverage threshold of 10 subjects per lag. Against both unshifted arms, check for increases over ten percentage points in any case's 95th percentile of the very bright face area on 80% common support. Cases without that support remain inconclusive. Show the full roster including previously difficult 066, 067, 074 and 079. Inspect for visible face or framing failures regardless of the numeric checks. Treat any failure as evidence against enabling the combination.
4. This is an interaction on a familiar development panel only. Keep it separate from the original comparisons. An eligible candidate would still need fresh portraits, private temporal checks, human judgments and playback traces. No change to the live worker.

## Reproduce

Keep the output folders for `sesplit`, `seguard`, `selagone`, their detector outputs and the full `public01` panel as in [the public test](EXTERNAL.md). Run the body reader before selecting stills. An earlier attempt to select stills while its input table was being written failed. The repeat used the same completed render. No frames were generated twice for that retry.

```bash
CHERT_LIMIT=3500 bash phase45/run.sh gpu sejoint external public01 guardlag --cool .30
CHERT_LIMIT=1400 bash phase45/run.sh cpu geomsejoint external_read sejoint geometry
CHERT_LIMIT=1600 bash phase45/run.sh iqa iqasejoint external_read sejoint iqa
CHERT_LIMIT=1800 bash phase45/run.sh cpu bodysejoint external_body sejoint
CHERT_LIMIT=600 bash phase45/run.sh cpu jointpictures public_frames sesplit seguard sejoint
CHERT_LIMIT=920 bash phase45/run.sh cpu jointcolors public_color sesplit seguard sejoint
CHERT_LIMIT=1400 bash phase45/run.sh cpu jointregions public_region sesplit seguard sejoint
CHERT_LIMIT=1440 bash phase45/run.sh cpu wordssejoint word_clock sejoint --workers 3
python -m phase45.region_report "$CHERT_OUTPUT" "$OUT" jointcolors jointregions --study joint
python -m phase45.joint "$CHERT_OUTPUT" "$OUT"
```
