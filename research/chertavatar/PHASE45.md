# Phase 4.5 experiment log

**Use the four-step CUDA graph when the model stays warm.** Whole blocks are suitable when all the audio is ready. The split path exposes a boundary after 16 frames for a scheduler to handle an interruption. Both benchmarks below use the full prompt cache. The [optional compact bank](phase45/PROMPT_BANK.md) saves memory at a small latency cost on cue changes. This code runs offline and leaves the deployed worker, weights and call settings unchanged.

[Full study][study] · [Original run ledger][ledger] · [Follow-up runs][follow] · [Public inputs][public]

## Isolate CUDA replay

Run eager and graph execution at the same width, BF16, 512 × 384, with four evaluations, the same 48 kHz audio, portrait, random stream and initial state. Compare each path to its own control. The whole and split renderers can see different future audio. The split timing covers both halves together.

Timing starts after restoring the block and synchronizing CUDA. It includes generation through synchronized RGB readback. Loading, graph capture, warm-up, hashes, cooling and playback are outside the interval. Use the output hashes to reject mismatched runs. This measures rendering only.

### Independent CUDA measurements

Two fresh processes per row on one H100 80 GB. Each process ran the same 24 inputs of 32 frames each through eager execution, then CUDA replay. Process order was whole, split, split, whole. Pool the 48 timings per row. The repeats test timing variability on one portrait and a synthetic cue sequence. They do not add independent identities.

| Path | Eager median / p95 (ms) | CUDA median / p95 (ms) | Median speedup | Exact blocks |
| --- | ---: | ---: | ---: | ---: |
| Whole | 889.4 / 936.1 | 437.8 / 444.7 | 2.03× | 48/48 |
| Split, both halves | 1710.6 / 1822.3 | 745.2 / 755.1 | 2.30× | 48/48 |

Both graph paths kept the full 13.50 GiB prompt bank. Eager execution ran first in each process, so this is a warm implementation comparison with fixed within-process order. No measured block changed its RGB output or saved state versus the matching eager run. No thermal counter increased. The separate [20-input study][timings] changed prompt storage in the split arm, so its split numbers are excluded here.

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
for job in whole-a split-a split-b whole-b; do
  CHERT_JOB="$job" python -m phase45.verify "${job%-*}" --blocks 24
done
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np
root = Path(os.environ["CHERT_OUTPUT"])
for path in ("whole", "split"):
    runs = [json.loads((root / f"{path}-{i}" / "complete.json").read_text()) for i in "ab"]
    for key in ("pcm_sha256", "trace_sha256", "prompt_bytes"):
        assert runs[0][key] == runs[1][key]
    for mode in ("eager", "graph"):
        ms = np.concatenate([r["block_ms"][mode] for r in runs])
        print(path, mode, len(ms), np.percentile(ms, [50, 95]))
PY
```

[The check](phase45/verify.py) uses a bundled portrait and a synthetic tone between silent intervals. Each process runs 24 blocks with four quiet and speech cycles. Use the six-block default for a smoke test. Each path carries its own state. It checks pixels, history, reference, audio, cue, random state, graph usage and thermal counters before writing `$CHERT_OUTPUT/<job>/complete.json`.

An initial full-bank split check exhausted the H100 when the eager decoder ran alongside the captured graphs. The checker now runs the reference first and retains only its fingerprints. This tests parity in a small sample. Use the [archived public protocol][public] for randomized timing comparisons.

[study]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/PHASE45.md
[ledger]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/results.tsv
[follow]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/follow/runs.csv
[public]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/EXTERNAL.md#reproduce-the-public-input-timing-check
[timings]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/external_speed.csv
[reuse]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/reuse.csv
[motion]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/long_ratios.csv
[decisions]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/CHOICES.md
[detail]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/FOLLOW_RESULTS.md
[results]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/evidence/phase45/results.md
[allocator]: https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/phase45/RESTART.md
