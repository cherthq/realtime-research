# Can the picture fail while the average brightness looks fine?

In the second row of the matched 30-minute clips, portraits 04 and 09 showed green regions in the two-step arm. We saw these images before choosing a measurement. This is an exploratory check for a specific symptom. Neither the two identified cases nor the other six viewed cases constitute an independent test.

* Read the original saved RGB and verify every source hash before scoring. Use only visible positions on the regular 320 ms grid, two ticks after the beginning of each eight-tick interval. Discard the extra end samples when measuring rates. Check the central pixel of each 4 × 4 area at the same coordinates. Count a green or cyan pixel if green is at least 192 and exceeds red by at least 96 on a 0–255 RGB scale. As controls repeat with red over green and blue over red. Natural backgrounds and clothes can trigger all three. Count affected pixels over the whole image and separately in its middle half by width and height.
* Establish a local baseline separately on each arm using the maximum area for that color during the first 32 seconds. Flag a later sample if the covered area exceeds this maximum by **0.5 percentage points**. Repeat at 0.25 and 1 point. Record the fraction of visible samples flagged in the first and last five minutes after the reference period. Show the individual counts, opening maximum and peak, including zero results. Check the strongest green excess on **every** trajectory visually, with all three arms shown at the same source tick. The automated observation measures neither correctness of skin color nor duration between observations.
* Apply to the matched original 24 long trajectories first. Then use a fresh sound and seed under the two four-step settings in the [shorter challenge](MIXED_LONG.md). The challenge has no two-step arm, so it cannot confirm a two-step effect. No configuration selection.

```bash
CHERT_LIMIT=1800 bash phase45/run.sh cpu chromalong chroma --reference "$CHERT_OUTPUT"
CHERT_LIMIT=1500 bash phase45/run.sh cpu chromamix chroma --mixed
python -m phase45.chroma_report "$CHERT_OUTPUT" "$OUT"
```

## Recreate the private review page

After running both color studies and the [paired excerpts](LONG_COMPARE.md), keep the unmodified JPEG comparisons as `chromalong/callNN.jpg` and `chromamix/callNN.jpg` next to the private `motion.html`. The order of methods and rows is whole, split, two steps for the original run and plain, weak for the four-voice test. The highest measured area after the first 32 seconds selects each row's display time. Even a healthy clip has a peak. To add times to the viewer, run `python -m phase45.chroma_report "$CHERT_OUTPUT" "$OUT" --review "$PRIVATE"` after staging both sets of contact sheets below that directory. Keep the private directory out of version control.
