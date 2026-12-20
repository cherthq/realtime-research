# Phase 4.5 experiment log

**Decision.** Keep four-step graph replay at 512 × 384. Use the split path when the caller can interrupt. Use the compact prompt bank only when memory is tight. Both changes are opt-in research code. The deployed worker, model weights and playback settings are unchanged.

[Full study][study] · [Original run ledger][ledger] · [Follow-up runs][follow] · [Repeat the public comparison][public]

## What earned a place in the renderer

The [paired timings][timings] cover 20 synthetic StreamEval development inputs on one H100, BF16, at 25 source ticks/s with a 24 FPS display cap. Each comparison held the sampler, prompt, input, initial state and random stream fixed. Timings include warm rendering and synchronized RGB readback. Each graph matched its own control on all 1,648 blocks, including pixels and saved state.

| Contribution | Control → result | What it buys |
| --- | --- | --- |
| Four-step graph, whole block | 890 → 434 ms per 32 ticks, **2.05×** | Fastest when the full audio window is ready. A separate prompt-cached worker took 866 ms. |
| Same graph optimizations, two replaceable halves | 1,723 → 740 ms per 32 ticks, **2.33×** | All 3,296 halves met 640 ms. The eager split missed all of them. Front and back p95 were 491 and 359 ms. |
| [Compact prompt bank][memory] on the split path | 13.50 → **4.69 GiB** of prompt storage | Frees 8.81 GiB after initialization. Median block time rose from 747 to 793 ms in a separate 20-block check. All 20 outputs and states matched. |

Times are pooled medians. Speedups are the median of per-input ratios. Whole and split see different amounts of future audio and can generate different pictures. The public split measurement used the compact bank. It checks 2,304 projections before releasing duplicates, so startup still needs space for all three profiles.

## What we left out and why

| Experiment | Observation | Decision |
| --- | --- | --- |
| [Reusing audio features between solver steps][reuse] | 451 → 379 ms, but RGB error accumulated over 24 blocks. | Keep fresh audio features. |
| [Two versus four steps][motion] | At 1.28 s, median paired shoulder displacement relative to whole four-step was 60% with the student and 96% with four-step split across eight portraits. | Keep four steps. Movement alone cannot establish naturalness. |
| [Shorter audio context and earlier playback][decisions] | Five of 24 starts improved, one acquired a gap. A subsequent early-switch simulation helped 11 of 96. Both median savings were zero. | Keep seven ticks of lookahead and existing playback. |
| [Local response timing][detail] | From the recorded end of a question to first local sound, median 3.42 s and p95 4.26 s across 24 starts from three recordings. | The provider and audio collection took 1,344 and 801 ms at the median. First meaningful words and phone playback need separate measurements. |
| [Capacity and delivery][results] | Two buffered whole streams matched 470 blocks. The local receiver met 6,574 data deadlines, with one 10.24 ms audio scheduling overrun. | Keep concurrent use experimental. Freezing warmed Python objects also increased late reads from one to three in continuous calls. |
| [Restart and allocation][allocator] | Changing the allocator changed all 25 test blocks. Restoring expandable segments recovered all 25 original outputs. | Pin the allocator. Exclude timings from mismatched images. |
| [Mouth and eyelids][detail] | All 32 silent prefixes matched across changed futures. Some mouth reopenings and low eyelids appeared even with whole blocks. | Keep investigating. Counting every blink as a failure would reward staring. |
| [Exposure and synchronization][results] | Weak correction reduced dark frames from 581 to 4 but raised bright frames from 49 to 86. A 40 ms timing change plus correction introduced 223 dark frames in one public case. | Exclude both interventions. |
| [Discoloration][detail] | Swapping spatial history transferred a green artifact on three cuts and moved the head by up to 28.95 px. | Useful diagnosis. Do not replace the entire history. |
| [Resolution][detail] | 640 × 480 gained 1.28 MUSIQ points on a common 512 grid but kept only 87.2% of the matched 512 shoulder displacement at 1.28 s in a four-seed repeat. | Stay at 512 × 384. Independent preference votes are pending. |

## Check a fresh checkout

Use an idle H100 with [the pinned renderer environment](README.md#rerun-generation-and-scoring), CUDA compiler and released AvatarForever weights. From `research/chertavatar`, set `CHERT_ASSETS` to a directory containing `checkpoints/AvatarForever/`. No student adapter, provider keys or private recordings are required.

```bash
set -eu
export CHERT_OUTPUT="$(mktemp -d)" HF_HUB_OFFLINE=1 AVATAR_RESOLUTION=512x384
unset PYTORCH_ALLOC_CONF
export PYTHONPATH="$PWD/../..:$PWD:$PWD/replay:$PWD/playground${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m unittest -q test_four_step
for mode in whole split compact; do
  CHERT_JOB="$mode" python -m phase45.verify "$mode"
done
```

[The check](phase45/verify.py) uses a bundled portrait and a synthetic tone between silent intervals. It runs six blocks per mode by default. Each path carries its own state. It checks pixels, history, reference, audio, cue, random state, graph usage and thermal counters before writing `$CHERT_OUTPUT/<mode>/complete.json`.

An initial full-bank split check exhausted the H100 when the eager decoder ran alongside the captured graphs. The checker now runs the reference first and retains only its fingerprints. This tests parity in a small sample. Use the [archived public protocol][public] for randomized timing comparisons.

[study]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/PHASE45.md
[ledger]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/results.tsv
[follow]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/follow/runs.csv
[public]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/EXTERNAL.md#reproduce-the-public-input-timing-check
[timings]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/external_speed.csv
[memory]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/service.csv
[reuse]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/reuse.csv
[motion]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/long_ratios.csv
[decisions]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/CHOICES.md
[detail]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/FOLLOW_RESULTS.md
[results]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/results.md
[allocator]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/RESTART.md
