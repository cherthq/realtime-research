# Optional prompt storage for four-step CUDA replay

**Keep the full bank for lowest switch latency.** Choose compact storage only when the memory saving is worth extra work on each cue change.

The full renderer keeps projections for quiet, speech onset and speaking. [SingleBank](resident.py) holds one active set at fixed GPU addresses. A cue change regenerates that set from retained inputs. Startup still builds all three sets and checks each reconstructed projection before it frees redundant storage. A machine must fit this startup peak. The default stays full and this option only runs in the offline checker.

## Independent storage benchmark

Only prompt storage changes. Both arms use the four-step CUDA split renderer on one H100 80 GB, the same portrait, allocator, random stream, 48 kHz input and cue schedule. A block contains two 16-frame renders. Times include any prompt rebuild and synchronized RGB readback. Each run used its own process. The order was full, compact, compact, full. Each arm therefore repeats the same 24 inputs twice.

| Warm split renderer | Full | Compact |
| --- | ---: | ---: |
| Resident prompt memory | 13.50 GiB | 4.69 GiB |
| Warm peak allocation, all tensors | 58.12 GiB | 49.31 GiB |
| All 48 blocks, median / p95 | 742.0 / 750.1 ms | 765.3 / 796.3 ms |
| 24 blocks with a cue change, median / p95 | 746.2 / 753.8 ms | 793.1 / 839.8 ms |
| 24 blocks with no change, median / p95 | 738.0 / 740.9 ms | 737.5 / 740.8 ms |

Compact storage saved 8.81 GiB (65.3%) of prompt memory and added 23.3 ms (3.1%) to the median block in this workload. The difference in medians was +47.0 ms on switch blocks and -0.5 ms with no switch. Of the 24 switch blocks, 22 switched once and two switched twice. The two double-switch blocks had a median of 754.5 ms with full storage and 847.9 ms with compact storage. Both came from the same input position, so treat this as an example. In the [earlier 20-block test](https://github.com/cherthq/realtime-research/blob/aa8c6372b636c2aa121c0d8e0f89be0184ab9c11/research/chertavatar/PHASE45.md#keeping-one-projected-prompt-in-gpu-memory) the median rose by 46 ms.

The median over a mixture of changed and unchanged prompts depends on how often the cues change. Use the two subgroup rows to estimate that cost. Every block matched the eager RGB and saved state. Both compact runs verified all 2,304 projections. The input hash, trace hash and cue schedule matched across all four runs. Thermal counters stayed flat. These repeated synthetic inputs cannot estimate production traffic, call latency or capacity.

## Reproduce

Use the [CUDA setup](../PHASE45.md#check-a-fresh-checkout) through the unit test. From `research/chertavatar`, run the following in the same shell. A fresh output directory prevents collisions.

```bash
export CHERT_OUTPUT="$(mktemp -d)"
for job in split-a compact-a compact-b split-b; do
  CHERT_JOB="$job" python -m phase45.verify "${job%-*}" --blocks 24
done
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np
root = Path(os.environ['CHERT_OUTPUT'])
runs = [json.loads((root / tag / 'complete.json').read_text())
        for tag in ('split-a', 'split-b', 'compact-a', 'compact-b')]
for key in ('pcm_sha256', 'trace_sha256', 'switches_by_block'):
    assert all(r[key] == runs[0][key] for r in runs)
for bank in (runs[:2], runs[2:]):
    ms = np.concatenate([r['block_ms']['graph'] for r in bank])
    count = np.concatenate([r['switches_by_block'] for r in bank])
    print(bank[0]['mode'], bank[0]['prompt_bytes'] / 2**30, 'GiB')
    for group in (ms, ms[count > 0], ms[count == 0], ms[count == 2]):
        print(len(group), np.percentile(group, [50, 95]))
PY
```
