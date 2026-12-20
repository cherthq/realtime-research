# Keeping the room consistent across a call

**Mixing the generated opening into recent background history reduced local change on all eight portraits.** On the 16 + 7 checkpoint path the average fell from 9.53 to 3.40 color levels. The 32-frame path saw a similar gain at 512 × 384 and a larger one at 640 × 480. This is an offline experiment. The playground and SDK keep their existing defaults.

**Baseline.** Both sides use the playground’s improved [Two steps](../playground/protocol.py) model. The [offline sampler](../replay/fixed.py) and [playground renderer](../playground/renderer.py) attach the same trained adapter and use the [two-step schedule](../replay/adapters.py). The four-step AvatarForever model is outside this comparison. All 40 pairs used `sampler.pt` with SHA-256 `0cf4a8b1b142350b18d0fe8b604fbca06982614ce7fc6ba9edd2a51d4000110f`.

![Paired local change by portrait, comparing Two steps with Two steps plus the opening mix at each resolution and packet size](portraits.png)

Each numbered row is one portrait. Read left to right across the three panels to compare 16-frame checkpoints at 512 × 384, whole 32-frame blocks at the same resolution, and whole blocks at 640 × 480. In each panel the orange circle marks Two steps, and the blue diamond adds the local mix. The size of the gap varies by scene.

## What changes in the renderer

1. Use the input portrait to mark 32 × 32 pixel tiles containing the person. Protect any tile with segmentation probability above 0.1, its eight neighbors, and every tile touching the face hull. Keep the mask fixed throughout the call.
2. Keep all four temporal planes in both history blocks. Starting with the third block, the transformer can read both the opening and the latest completed block. At each exterior tile, average the three generated planes of the opening. Exclude the single reference frame.
3. On a fresh history projection, replace each recent exterior feature with the midpoint between that feature and its opening average. Keep the opening, protected features, current queries and audio inputs intact. The [mix](mix.py) uses a temporary tensor. Later solver steps and the second 16-frame half reuse the existing cache. The decoder still sees contiguous generated history.

There is no change to weights, random draws, audio lookahead or output pixels after decoding. Attention still connects the room and the person, so even protected regions can move differently. Run this on a dedicated offline renderer with a fixed camera. The mask cannot anticipate a hand entering a previously empty area.

## Paired measurements

One H100 80 GB, two denoising steps, 25 fps, 1,529 frames per clip, including a 25-frame opening. All five comparisons use the same eight demo portraits. Each pair uses identical framing, audio, seed and speaking prompt. The 32-frame runs use one seed per portrait. The checkpoint bank fixes the seed to 12029. All use seven frames of audio lookahead.

| Audio | Size | Packet | Two steps → Two steps + mix | Reduction | Paired difference, 95% interval |
|---|---|---:|---:|---:|---:|
| Stress script | 512 × 384 | 16 | 9.53 → 3.40 | 64.3% | −6.13 [−9.53, −2.99] |
| Stress script | 512 × 384 | 32 | 7.74 → 2.89 | 62.6% | −4.85 [−7.59, −2.31] |
| Stress script | 640 × 480 | 32 | 10.22 → 2.77 | 72.9% | −7.45 [−12.90, −2.75] |
| Recorded speech A | 512 × 384 | 16 | 10.63 → 3.82 | 64.1% | −6.81 [−10.39, −3.34] |
| Recorded speech B | 512 × 384 | 16 | 8.56 → 3.07 | 64.1% | −5.49 [−8.98, −2.42] |

**Local change** measures spatial variation after removing the common color shift. Area-resize each frame to 128 × 96. Subtract the mean opening image, remove the mean difference in each channel over the exterior, and take the RMS over those locations and channels. Average over frames 25 through 1,528. Lower values mean the generated background stays closer to its own opening. This measure cannot tell if the opening matches the photograph or if the result looks natural. Intervals resample the eight paired portraits 4,000 times within each comparison. Repeated clips and frames share subjects.

**What to watch for**

- At 640 × 480 the mean of the eight session medians went from 784 to 786 ms per 32 frames. At 512 × 384 it went from 587 to 588 ms. On the 16-frame path the first half costs more than the second. The overall session medians mix those costs. Treat timing changes as descriptive. These measurements exclude audio collection, delivery and playback.
- On the 16-frame stress script, complete blinks fell from 58 to 48 under fixed baseline eyelid calibration. Six of the lost blinks came from one portrait. The p99 background step rose from 4.18 to 4.29 color levels. Both metrics varied across recordings.
- In a separate five-minute 16 + 7 run on the brick wall portrait, local change fell from 5.72 to 2.29. White writing still appeared around 1:48 in both versions. In a second five-minute test on the monitor scene, local change fell from 23.99 to 11.15 but still peaked at 41.58. A lower average can hide a conspicuous failure. Hours of stable operation and human preference remain unverified.

## Check the numbers on CPU

From `research/chertavatar`, run `python -m background.report` with NumPy and `python -m unittest -v test_background`. The figure can be regenerated with `python -m background.figure` and Matplotlib. The tests use the renderer and scoring environments for Torch and OpenCV respectively.

[paired.csv](paired.csv) contains one row per pair from the offline study on [c5a0cc4](https://github.com/cherthq/realtime-research/commit/c5a0cc4118d6817e1d6d4f2773d48a25694a38db). The replay below isolates the local mix from the larger study harness. The scorer recomputes the primary metric. Secondary columns are recorded diagnostics from that harness.

- `brightness` is mean absolute deviation of whole-frame luma from the first second. `p99_step` takes the largest absolute change in tile luma after removing the median exterior change, then its 99th percentile after frame 56.
- `blinks` counts brief bilateral closures reaching at most 35% of baseline open height and reopening. `ambiguous` is the fraction of frames with at least one eyelid between 35% and 80% for four or more frames. Gaze changes can trigger it.
- `median_ms` and `p95_ms` measure rendering with audio ready through CPU-ready RGB, excluding the first two dispatches. `misses` counts every dispatch exceeding its duration at 25 fps. `encoded_misses` includes serial H.264 encoding. The replay writes lossless video outside the timer.

The stress script (`drift1`) interleaves speech, stops and pauses. The natural passages use [Mckensie speaking English](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Mckensie_speaking_English.webm) by Bogreudell and [Daniel speaking English](https://commons.wikimedia.org/wiki/File:Daniel_speaking_English.webm) by Wikitongues, Inc., both [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They contain a quiet first second followed by excerpts starting at 4 s and 176 s respectively. Media and model weights remain outside this change.

## Render a new pair

Use the [offline study setup](../README.md#rerun-generation-and-scoring), the pinned sampler adapter and FFmpeg with libx264rgb. Run from the repository root. Set `MP` to a Python with MediaPipe 0.10.21 and OpenCV 4.11, `PY` to the AvatarForever interpreter, `CHERT_ASSETS` to the study assets and `AUDIO` to a 48 kHz mono 16-bit PCM WAV. The default 48 blocks need 61.44 seconds including lookahead. Use a fresh output directory for each run.

```bash
# Install once for 16-frame replay. Whole blocks need no LiveKit package.
"$PY" -m pip install livekit==1.2.0
export PYTHONPATH="$PWD:$PWD/research/chertavatar/replay"
export AVATAR_RESOLUTION=512x384 CHERT_JOB=room16
export CHERT_OUTPUT="$PWD/runs/background"
portrait="$PWD/realtime/demo-avatars/call01.png"
mkdir -p "$CHERT_OUTPUT"
mask="$CHERT_OUTPUT/$CHERT_JOB.npz"
"$MP" -m research.chertavatar.background.measure "$portrait" "$mask" --width 512
"$PY" -m research.chertavatar.background.render "$portrait" "$mask" "$AUDIO" --packet 16
"$MP" -m research.chertavatar.background.measure "$portrait" "$mask" --width 512 \
  --movies "$CHERT_OUTPUT/$CHERT_JOB"/{baseline,mixed}.mkv
```

For whole blocks use `--packet 32` and the seed in the paired table. To change resolution set `AVATAR_RESOLUTION=640x480` before starting Python and regenerate the mask with `--width 640`.

The 16-frame checkpoint bank imports LiveKit locally. No room or account is required. Each run checks the adapter before loading the renderer. The scoring command checks that all movies have the same decoded frame count before printing any comparison.

A new WAV tests the method on a different input. Exact replay of a recorded row requires the same local WAV.
