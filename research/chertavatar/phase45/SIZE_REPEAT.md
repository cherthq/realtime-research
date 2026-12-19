# Does the change in expression with resolution repeat?

The [first paired image study](DETAIL.md) found higher still-image scores for the 640 × 480 path but more open lips in silence and a lower point estimate for short shoulder displacement. We saw those scores before designing this check. Separate a resting gap from lip movement using only the same quiet spans and subintervals wholly inside them. Then repeat the primary movement and expression diagnostics using the four already-rendered [seed controls](SEEDS.md) at 512. A negative outcome still keeps 512 as the default.

* On the first panel, count 40 ms source ticks over four mouth-gap thresholds. For all ticks 40, 80 or 160 ms apart within a quiet interval, score mean and p95 absolute change in aperture. Use the same computation on continuous voice. Do not join across pauses. Use the two landmark orientations. Reproduce the main 0.08 threshold exactly. Inspect five uniformly spaced positions in the longest eligible silent portion for each image. This follow-up cannot change the first quality decision.
* Repeat at 640 × 480 with offsets 130363, 493103, 761887 and 870983, all eight transfer portraits and the original 24-block four-voice panel. Use the tested 640 renderer and its shorter decode at each seed. Compare with the existing 512 four-step split from each corresponding run using the regular decoder. The common seed label does not make the arrays of random noise identical. This compares **two renderer configurations**. The third decoder setting in the main test controls a possible source of bias for that test only.
* Reproduce the same single-pass Lanczos projection into the 512 comparison grid, verify every RGB digest in both grids, then reuse the same dual face and body tools as the original repeats. Primary outcomes are shoulder displacement on the display clock, opening in interior silence and time at sustained low aperture. Check the 200 ms aperture variation proxy as a separate readout. Reuse the original aperture and velocity scales, ± mirrored views and coverage rule. No new deadlines or unmeasured image comparisons. Report all four per-seed contrasts and pool within portrait, with the same 20,000 portrait bootstrap draws. Do not add the discovery run to these estimates.
* Treat an increase in idle opening or a loss of movement as particularly consistent only when the pooled interval excludes zero or one respectively and all four repeat estimates agree in sign. All 32 pairs must be covered, and all three motion scales must be within 0.95 to 1.15 to justify a further study. A mostly positive point estimate with a wide interval does not demonstrate visual damage. This test is conditional on familiar portraits and repeated speech.

## Reproduce

The pause check requires `detailmesh` and the same raw images used for [the image test](DETAIL.md). The repeated test uses the four isolated 512 controls `rnd1s` through `rnd4s`, including their original **numeric** landmark tracks. Each new width has different weights on spatial noise. The image grid changes how many random samples the model draws. Comparing the same integer seed only controls the initialization policy.

```bash
CHERT_LIMIT=370 bash phase45/run.sh cpu pausegrid pause_grid detailmesh
python -m phase45.pause_report "$CHERT_OUTPUT" "$OUT"
people="call01,call03,call04,call05,call06,call08,call09,call10"
i=0
for seed in 130363 493103 761887 870983; do
  i=$((i+1))
  CHERT_LIMIT=1420 bash phase45/run.sh gpu "bigseed$i" raster 640x480 \
       --modes fast --serial --defer --trim --portraits "$people" --blocks 24 \
       --mixed --cool .98 --seed "$seed" --open-rest 5 --preflight \
       --host-cues overlap1 --packed --warm-extents --stage-rgb --save
  CHERT_LIMIT=830 bash phase45/run.sh cpu "readseed$i" size_repeat "bigseed$i" "$i" \
       --reference "$CHERT_OUTPUT"
done
python -m phase45.size_check "$CHERT_OUTPUT" "$OUT"
```

Use the `--pilot` option on the report for seed 1 alone before continuing. The CPU analysis can run on the previous seed while another render starts. Keep it out of timing claims.

* The seed-study quiet rule requires 17 ticks at or below −65 dB. The separate `quiet0` and `quiet1` rows require 17 digital-zero ticks and exact tracking coverage. For this sound there are 61 such centers in two pauses and 53 pairs of centers 160 ms apart inside an uninterrupted pause. Time above a mouth gap of 0.08 is measured in ms. Motion is the absolute change in lip gap divided by mouth width, averaged across eligible within-pause pairs.
* Full mouth coverage is required for the stricter comparison. A missed face has no imputed score. Portrait resampling keeps the four initializations together. Visual examples come from five evenly spaced source ticks in the **same** longest digital pause of the first comparison.
