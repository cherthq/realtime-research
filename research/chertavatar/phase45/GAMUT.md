# Inspect the unpublished pixels before retrying a local update

The [latent probe](PATCH.md) failed. On the late 04 window even its most selective statistic fired on more than 1% of cells outside the green label. No latent detector advances. A separate candidate can inspect the *already decoded* packet before release, as in the [earlier brightness intervention](PREVIEW.md). This experiment costs at most one extra decode. It has no access to future waveform, the known event times, or previously labelled colors during generation.

## Reference and mechanism

1. From the final eight opening frames, compute the 99.95th percentile of all six signed differences of pairs of RGB channels at every fourth pixel. Subtract those six ceilings from the same six channels in each unpublished frame. Flag a pixel when one signed difference exceeds its ceiling by over 64 values of 255. Flag a 32 × 32 region when over 10% of its sampled pixels do this on any frame of a group of eight. No single color, face or position is singled out.
2. A 16-tick packet has two editable codes on a 12 × 16 grid. On flagged locations only, shrink channel combinations with **low opening variance**. For centered x and 128-channel reference covariance C use x − a x λ(C + λI)⁻¹, λ equal to 10% of mean diagonal variance. The mean and covariance are frozen from four opening codes. The selector consults no latent statistic. No earlier code or image is copied in. Test a = 0.6 and 1.0, and a negative control moving the mask eight columns before a = 1.0. A zero-edit repeat uses the existing double decoder.
3. Decode with the original random stream. Retain an edit only if the count of excessive pixels over 16 pictures falls at least 20%, the largest single-frame excess does not increase, there is no additional dark or bright failure or new jump, there is no frozen step, and mean absolute pixel change outside the selected patches and their immediate neighbors is under one unit. A rejection keeps the exact original pictures and history. Both outcomes include inspection and any retry in the timer. No extra diffusion operations.

## Freeze the decision

* Use matched states of the first color episode on portrait 04 (blocks 283–311) and two control windows (31–42 and 174–185) with the same input, cues and noise. The saved control must reproduce every original block and ending state. The unedited double decode must do the same. Each candidate continues from its own preceding frame state. The original branch supplies no correction.
* Score the observed green symptom at every fourth pixel and every source tick, including unseen positions in the eight-frame sampling interval. Also count the number of cells with any signed channel excess as defined above. Require at least 50% fewer green pixels and 25% less multicolor excess on the affected window, improvement over the wrong-location arm in both, no additional severely dark ticks or jumps, identical healthy RGB throughout, no frozen pictures, zero late packets and mean frame-to-frame movement between 85 and 115% of plain. Review paired stills for damage. Select the **weaker** passing strength. Evaluate on three late windows (760–789, 911–926 and 1028–1042) only if eligible on early windows. Stop if rejected at either stage.
* A late pass would only support a fresh free-running comparison on the existing two affected portraits plus a control. A new starting state may already be corrupted. A low count cannot by itself imply a natural expression or correct background. No deployment. The observations, tests and thresholds all belong to this development study.

## Replay

Prepare the identical [long trajectory and boundaries](PATCH.md). Its saved opening determines the color range. Each candidate resumes at the start of each listed window, then uses only its own outputs until the end of that window.

```bash
CHERT_LIMIT=1200 bash phase45/run.sh gpu palette04 rescue gridtape04 --save \
    --cool .29 --arms plain double offset100 local60 local100 \
    --slices 31:43 174:186 283:312
CHERT_LIMIT=465 bash phase45/run.sh cpu paletteimages gamut_read palette04
python -m phase45.gamut_report "$CHERT_OUTPUT" "$OUT"
```

The report checks controls and numerical requirements. Look at the same frames in the private contact sheets for unmeasured defects before proceeding. When no candidate passes, do not run the later comparison. The saved 32-tick step measurements include all source frames. The broad [color study](CHROMA.md) uses sparser samples on the display clock.
