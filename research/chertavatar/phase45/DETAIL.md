# Is the 640-pixel renderer worth its time cost?

The [clocked trials](METRONOME.md) ran both sizes with matched speech and different decoder support. The larger image used nearly the entire front budget. Does that change actually improve the appearance of a face? Measure the previously timed trajectories without pacing or any new deadline claims, plus a 512-wide control using the same decoder support as the larger model. This is a follow-up on familiar transfer images. It does not change the earlier acceptance criteria.

## Fixed comparisons

* Use the eight transfer portraits in the [mixed comparison](CONFIRM.md) in the same order, 24 successive blocks, four evaluations, the existing mixed waveform, step 16 and lookahead seven. Keep each seed and display hold. The small untrimmed source is the original fast half of `mixsplit`. Generate `detail512` with the smaller decoder support. Compare its ending state hashes block by block with the original. Generate `detail640` with the same decoder support, packed borders and staged readback. Verify every large-resolution RGB and state against the earlier `pacebank`. Verify exact small originals against `pace512`. Treat changed pixels or noise grids at a different resolution as different images. A shared seed does not make the noise tensors equivalent.
* Measure MUSIQ at **both** display sizes for all three sources, averaging the same two previously prescribed visible positions per block. Resize directly from the generated pictures with one antialiased Lanczos pass only when necessary. For matched appearance, movement, face tracking and lip timing, show every source on the same 512 × 384 raster including that one pass for the 640 source. Use the same pinned portrait crop encoder at eight visible positions per block. Check per-frame eye and mouth measures in both orientations, shoulder displacement on the display mask, full-trajectory and per-utterance timing on H.264 loopback with injected delays at ±120 ms. Report image, time and active-speaker evidence separately. Preserve full-size stills for private inspection.
* Primary comparison is 640 vs 512 with the shorter decoder support on both. Compare with the earlier research option (untrimmed 512) separately. The small decoder comparison diagnoses any apparent gain from changing decoder support alone. Estimate medians and 95% percentile intervals, resampling whole portraits. To justify another timing trial require an improvement exceeding one MUSIQ point at both display sizes with lower limits above zero, no median similarity loss, median movement in 0.95–1.15 at all three scales, at least 95% face coverage, no median increases in prolonged low lids or open-mouth silence on either view, and no median increase in absolute offset or unshifted speech distance. Require these over both small renders. Otherwise retain 512. Inspect severe outliers. Scores are proxies, and a pass would not imply a viewer preference.
* Compare quality only after the supplied hashes and synchronized clocks match. The timed results are the original paced tests. Extra cool-down, image transfer to storage and scoring are outside their scope. The paired devices and people study remains an open question. No live changes.

## Reproduction

Run after `pace512`, `pacebank` and `mixsplit`, retaining the raw outputs of `mixsplit`. This script requests saved frames under the same allocator and records only one matched path per process. Keep the cooldown between runs. The matched visual analysis needs the CPU tools, offline landmark assets, DINO, MUSIQ and SyncNet described in the reproduction guide. The `detaildown` clock follows the original frame positions. Its RGB hashes are for the resized observations alone.

```bash
CHERT_LIMIT=1420 bash phase45/run.sh gpu detail512 raster 512x384 --modes fast --defer --portraits call01,call03,call04,call05,call06,call08,call09,call10 --blocks 24 --mixed --cool .52 --seed 314591 --open-rest 5 --preflight --resident --trim --save
sleep 45
CHERT_LIMIT=1420 bash phase45/run.sh gpu detail640 raster 640x480 --modes fast --serial --defer --trim --portraits call01,call03,call04,call05,call06,call08,call09,call10 --blocks 24 --mixed --cool .98 --seed 314591 --open-rest 5 --preflight --host-cues overlap1 --packed --warm-extents --stage-rgb --save
CHERT_LIMIT=600 bash phase45/run.sh cpu detaildown detail display
CHERT_LIMIT=1300 bash phase45/run.sh iqa detailiqa detail musiq
CHERT_LIMIT=2100 bash phase45/run.sh cpu detailmesh landmarks --mirror --processes 4 --arms small:mixsplit:fast trim:detail512:fast large:detaildown:fast --portraits call01 call03 call04 call05 call06 call08 call09 call10
CHERT_LIMIT=2100 bash phase45/run.sh cpu detailvectors vectors --jobs 4 --arms small:mixsplit:fast trim:detail512:fast large:detaildown:fast --portraits call01 call03 call04 call05 call06 call08 call09 call10
CHERT_LIMIT=500 bash phase45/run.sh cpu detailface face_report detailmesh
CHERT_LIMIT=500 bash phase45/run.sh cpu detailmove movement detailvectors
CHERT_LIMIT=1700 bash phase45/run.sh cpu detailphoto quality appearance mixsplit:fast detail512:fast detaildown:fast --portraits call01,call03,call04,call05,call06,call08,call09,call10
CHERT_LIMIT=1700 bash phase45/run.sh cpu detailclock sync mixsplit:fast detail512:fast detaildown:fast --jobs 3 --portraits call01,call03,call04,call05,call06,call08,call09,call10
python -m phase45.detail_report "$CHERT_OUTPUT" "$OUT"
```
