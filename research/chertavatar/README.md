# ChertAvatar streaming experiments

## Phase 4.5 • Four-step rendering on one H100

The [new matched tests](PHASE45.md) keep four denoising evaluations. The optimized split took **740 ms per 32 ticks**, down from **1,723 ms** for the eager split. Each half must arrive within 640 ms. Across 20 public development inputs, all **3,296** accelerated halves met that compute budget. All 1,648 output blocks and saved states matched the eager split exactly. A different comparison with whole-block generation found less shoulder motion with the split. No new conversation speed or live phone claim follows from the compute results.

[One-page findings](evidence/phase45/results.md) · [All comparisons](PHASE45.md) · [Run the public test](phase45/EXTERNAL.md#reproduce-the-public-input-timing-check) · [Reproduce and check](phase45/README.md) · [Run log](evidence/phase45/results.tsv)

The [follow-up experiments](phase45/FOLLOW_RESULTS.md) trace the delay from a recorded question to local playback and test where mouth, lighting and movement errors start. The earlier switch saved zero time at the median. Keep the four-step split at 512 × 384 for further tests. Independent viewer ratings and phone measurements are still pending.

## Earlier two-step and playback studies

**How much faster can a caller see and hear a reply?** In [24 matched replays](PHASE4.md) with an opening prepared in advance, the first packet of listening video reached the test receiver in **0.92 ms** instead of **414.30 ms** at the median. The first reply audio still took **3.26 seconds** after the question. These are local receiver measurements after setup. The live call path and its phone latency remain unverified.

[One-page results](evidence/phase4/results.md) · [Timing comparison](evidence/phase4/timing.svg) · [Reproduce the experiments](phase4/README.md) · [Numerical checks](evidence/phase4)

**Can the renderer support interruptions at the original GPU cost?** In the [Phase 4 comparison at 512 × 384](evidence/phase4/blocks.csv) on one H100, 32 ticks took **1,027 ms** with the original midpoint checkpoint, **498 ms** with exact reuse and **558 ms** in one uninterrupted block. All 32 paired starts with exact reuse matched the earlier checkpoint’s pixels. A separate [lighting and decoder change](PHASE3.md) reduced the median to **465 ms** in that run and reduced brightness steps on all 32 clips in an earlier test. Mouth motion remains a research problem. The demo settings are unchanged.

[Speed and quality checks](phase3/README.md) · [Architecture](phase3/renderer.svg) · [Measurements](evidence/phase3)

**Can we start the reply while the avatar is still listening?** The [interruptible renderer](PHASE2.md) saves a checkpoint halfway through a 32-frame block. If the next 16 listening frames are still on the server, it can replace them with speech. On one recorded arithmetic question at 32 start positions, the median delay to the first audible reply fell from **4.10 to 3.26 seconds** on the VM. The phone path was outside the experiment. Rendering the same duration cost more GPU time, and some interruptions still caused visible holds.

[Replay the measurements](phase2/README.md) · [Private playground](playground/README.md)

**When should the renderer start listening?** On one screened recording replayed with two portraits, the avatar's mouth opened 200 and 240 ms before the recorded mouth. Applying the listening prompt to the **preceding block** moved both openings to 40 ms after the recorded opening. Changing the restart block alone left the early movement intact.

This is an offline AvatarForever study. The restart times were supplied to the experiment. A live system would have to infer them. The demo still uses its existing renderer.

[Phase 1 checklist](PHASE1.md) · [Restart tests](PHASE1_RESULTS.md) · [Cached listening cue](FAST_CUE.md) · [Long replay and resolution](SCALE_RESULTS.md)

## Phase 1 review guide

| Question | Evidence | Decision |
| --- | --- | --- |
| Can we keep the first 16 frames fixed? | [Split history implementation](replay/history.py) and [motion checks](#attention-and-movement) | Yes for changes after the seven-tick lookahead in the tested cases. The offline renderer still joins both halves before returning. |
| Can a listening cue preserve articulation? | [Timing sweep](PHASE1_RESULTS.md), [history isolation](PULSE_RESULTS.md) and [selective correction](SELECTIVE_HISTORY.md) | Some settings reduce early opening. First-word loss or extra compute still disqualifies them. |
| Can we prevent a blackout without rendering twice? | [Saved history](AUTO14_PROSPECT.md) and [experiment summary](AUTO14_SUMMARY.md) | Both known failures stayed visible. Five of six mild synthetic lighting changes also triggered the detector. Keep it offline. |

The Phase 1 split uses a full render for the prefix and a restricted second pass. It consumes the cached prefix during that second pass. Phase 2 tests independent publication and rollback in the private playground. The public demo and model weights are unchanged.

## Reproduce the tables on a CPU

From the repository root, use Python 3.11 or later. No packages, API keys, model weights or network requests are required.

```bash
cd research/chertavatar
python report.py
python -m unittest -v test_report
```

[report.py](report.py) computes the tables from [paired scores](evidence/). Tests check the reported values, sample pairing and failure cases. This verifies the analysis from measured scores. [Rerunning generation and scoring](#rerun-generation-and-scoring) requires the original inputs.

## What changed at a restart

Four recordings were each rendered with two portraits. The first recording passed the screening checks. Two others had a moving mouth in the pause and one had a large head turn. These eight replays share four inputs. This is a small development set.

| Two-step prompt schedule | Median absolute opening error | Pairs improved | First-word movement warnings |
| --- | ---: | ---: | ---: |
| Original joint renderer | 260 ms | — | — |
| Listening in the preceding block | **60 ms** | 7/8 | 2/8 |
| Listening in the restart block | 260 ms | 0/8 | 1/8 |
| Listening in both blocks | 100 ms | 7/8 | 2/8 |
| Choose by volume over the whole block | 180 ms | 2/8 | 1/8 |

The preceding-block trial kept median compute at 546 ms per 1.28 seconds of video. Both clean crossings landed on the block boundary. Mouth excursion over the first 400 ms of resumed speech fell by more than 20% in two replays, and the motion check flagged three possible discontinuities. **Keep this intervention experimental.** The next test is to shift the input by 40 ms at a time and check whether the opening follows the recorded mouth or the block boundary.

The [transfer test](replay/transfer.py) changes the text profile while preserving audio, counter, initial state and seed. The volume rule selects the corresponding paired output if no 40 ms tick exceeds −46 dBFS in a block. It left six outputs unchanged because the pause shared a block with speech.

### Attention and movement

[History handling](replay/history.py) compares full-block rendering, strict history computed separately from the current input, and a temporary working copy retained across the split. The [motion test](replay/motion.py) perturbs audio after 16 ticks plus seven ticks of lookahead. All 24 checks preserved the first 16 frames exactly. This establishes prefix stability at that cutoff. Earlier movement remained visible.

| History | Block compute, median / p95 | Median shoulder movement | Already open at window start |
| --- | ---: | ---: | ---: |
| Joint | 539 / 546 ms | 0.0803 | 1/8 |
| Strict | 1,111 / 1,159 ms | 0.0341 | 4/8 |
| Temporary | 1,004 / 1,012 ms | 0.0766 | 1/8 |

Movement is background-corrected optical flow as a percentage of face width per native tick during the restart. A jump requires more than twice the local median and one pixel per tick above the matching joint control. More movement alone cannot establish naturalness.

### Long replay

One H100 80 GB rendered the same 6.4 s passage 96 times, with silence from 256 to 320 s. Each condition has 480 blocks at 512 × 384 in BF16. In the mixed runs, 86 blocks use a 16 + 16 split. [Weak anchoring](replay/drift.py) moves recent conditioning 6% toward the initial latent at those splits. The stored reference stays fixed.

| Renderer | Block compute, median / p95 | Worst luma shift | Worst shirt RGB shift | Open during silent interior |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 540 / 1,026 ms | 22.60 | 50.47 | 3/320 |
| Joint two-step | 541 / 562 ms | 12.57 | 55.79 | 10/320 |
| Joint four-step | 878 / 896 ms | 21.35 | 78.18 | 0/320 |
| Mixed with anchor | 541 / 1,017 ms | 20.78 | 56.81 | 0/320 |

The two-step sampler uses a trained adapter. It reduced median full-block compute by 38% versus four steps. The anchor failed the requirement to improve both drift measures. Frames can still darken or change appearance. These timings exclude audio arrival, transport and phone playback.

### First-second speech control

[Two small predictors](replay/cuepilot.py) trained for 200 updates on 15 one-second windows from three people. The 13 validation windows came from two other people. Unknown labels were masked. Balanced activity accuracy was 91.7% with current and past audio, 84.4% with seven additional ticks, and 89.3% for the training-set volume cutoff.

The [frozen adapter](replay/pilot.py) with the past-only signal reduced mean per-clip aperture error from 0.07678 to 0.07433. Reversing that signal gave 0.07458. Both the original and learned control incorrectly opened on 40 of 107 quiet, closed ticks. [Separating the components](replay/components.py) showed that every recorded example had triggered the existing speech-start profile. Switching fully quiet blocks to the listening profile reduced the count to 10/107 with either detector. All the gain came from three quiet clips. The rule missed most mixed-block pauses in the continuous test.

## Rerun generation and scoring

Use the [Ubuntu GPU setup](../../docs/recreate-demo.md#2-install-avatarforever-and-download-weights) through the model download. No demo host or provider accounts are needed for inference once the weights are present. The measured environment used Python 3.11, PyTorch 2.7.1+cu128, PyTorch attention, FFmpeg 6.1.1 and [these renderer pins](../../infra/requirements-avatarforever.txt). Use a separate CPU environment for MediaPipe.

From the repository root, set up fresh directories outside the checkout. The following short smoke test uses the four-step base and silent PCM. It checks the renderer without the private study inputs.

```bash
set -eu
R=research/chertavatar
GPU="$PWD/.venv-avatarforever/bin/python"
SMOKE=$(mktemp -d)
mkdir "$SMOKE/assets"
ln -s "$PWD/checkpoints/avatarforever" "$SMOKE/assets/checkpoints"
dd if=/dev/zero of="$SMOKE/assets/drift.pcm" bs=1920 count=320
"$GPU" "$R/run.py" four --assets "$SMOKE/assets" --output "$SMOKE/out" --blocks 4
```

### Original inputs

The approved recordings, adapters and full checkpoints are excluded from Git. For an exact rerun, point `ASSETS` at a private directory containing the following files or symlinks. Use the original directory structure of each approved collection.

| Relative location | Required by | Contents |
| --- | --- | --- |
| `checkpoints/` | All rendering | Weight root containing AvatarForever and Gemma |
| `sampler.pt` | Two-step rendering | Schedule-bound LoRA for the two-step sampler |
| `continuous/*/` | transfer, motion | Each folder contains recorded.pcm and reference.mp4. [Cases](replay/cases.json) match them by digest and pin the timing, portrait, seed, reference output and noise hashes. |
| `drift.pcm` | Long replay | First 307,200 samples, mono signed little-endian PCM16 at 48 kHz. The repeated and padded audio with inserted silence has SHA-256 `b8c6608302dadfeaf1c22dacfd555a0db2a26418726d738d25c48561105d1e64`. |
| `pilot/` | cue, pilot, parts, motion | Approved manifest.json, state_targets.json and the referenced 25 FPS clips. Keep subject and recording partitions intact. |
| `mouth/` | pilot, parts, motion | adapter.pt and summary.json for the fixed four-step speech adapter |

The [replay code](replay/fixed.py) pins the base model, sampler and upstream transformer by SHA-256. The worker in this repository is seeded by a research subclass. The original experiments used a private instrumented worker. The baseline frame and generator hashes in the case manifest check compatibility.

The runner uses GPU 0 and stops if another compute process occupies it. Jobs write private frames and measurements to new folders. Allow at least 30 GB for a full run beyond the model weights. Use a fresh output path to repeat a run. The short smoke directory is separate because full drift scoring requires 480 blocks.

```bash
ASSETS="$HOME/chert-study-inputs"
OUT=$(mktemp -d)
python3.11 -m venv "$OUT/cpu"
CPU="$OUT/cpu/bin/python"
"$CPU" -m pip install -r "$R/requirements-score.txt"

# For the main timing comparison alone, use just transfer.
for job in transfer cue pilot parts motion mixed two four anchor; do
  "$GPU" "$R/run.py" "$job" --assets "$ASSETS" --output "$OUT"
done
"$CPU" "$R/run.py" score --assets "$ASSETS" --output "$OUT"
"$CPU" "$R/reduce.py" "$OUT" "$OUT/tables"
python3.11 "$R/report.py" "$OUT/tables"
```

[run.py](run.py) isolates each job. [Scoring](replay/score.py) tracks face geometry and optical flow locally. [Reduction](reduce.py) discards media and per-frame tracks from the summary tables. Keep the raw output directory private. Replays check hashes before comparing variants. Different kernels can affect bitwise equality. Investigate any mismatch before interpreting scores.

## Phase 1 analysis checks

Run these commands from `research/chertavatar` with Python 3.11. They exercise the analysis and detector logic on CPU. No recordings or GPU are required.

```bash
python -m pip install numpy==1.26.4 pandas==2.2.3
python -m unittest -v
(cd replay && python -m unittest -v test_auto_watch test_auto_envelope)
```

The [replay instructions](AUTO14_REPLAY.md) cover the additional dependencies and private inputs needed to regenerate the experiments. The [trial ledger](AUTO14.tsv) records failed candidates as well as controls.

## Reading the evidence

- Each restart row represents one recording and portrait under one method. Pair indices follow the case list. Time is measured on a 25 Hz clock with the 24 FPS presentation selection. Lip gap is inner-lip separation divided by mouth width. Opening is the first gap above 0.08 in the window from nine ticks before the cut through 12 ticks after the annotated restart. Signed error is generated time minus recorded opening time. An already-open first sample bounds the crossing. The exact earlier start is unknown.
- The pilot checks two consecutive open ticks after the reference frame. Per-clip aperture error uses jointly tracked, labeled positions. The first-second and restart tests use different windows and should be interpreted separately.
- Each drift row covers five native blocks. Luma and shirt RGB shifts compare cycle medians with cycles 1–9, counting from zero. The late color check takes the median distance in (R−G, B−G) over the final nine cycles relative to the same early interval. The shirt region is fixed and sensitive to shadows and pose. Silence counts use the middle 51.2 seconds sampled at 6.25 Hz.
- Block times include both halves for split rendering. In the report, block_ms lists median followed by p95, and range_losses counts drops above 20% against the paired joint renderer. Percentiles use linear interpolation. Replays of the same recording are paired observations. No preference ratings or live-call latency measurements are inferred from these scores.
