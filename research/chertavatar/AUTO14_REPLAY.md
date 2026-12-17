# Replaying the 14 December history experiments

This is an offline addendum to [Phase 1](PHASE1.md). All results and decisions are in [the log](AUTO14.md). The source uses the same two-step adapter and private recordings as [the selective intervention](SELECTIVE_HISTORY.md). Run in a separate scratch checkout on an idle H100 with those inputs already staged. It is not possible to regenerate the private recordings from the repository alone. The old output root must contain complete two, scale512, bounded, sweep and pulse references, including the sampled NumPy frames. The controls stop on a mismatch.

Use the existing renderer environment for GPU jobs. Use the [scoring dependencies](requirements-score.txt) for CPU jobs, and a Python environment with NumPy and pandas for reports. The 24 FPS paired checks also use OpenCV 4.11 in the renderer process. If OpenCV is only in a compatible separate environment, append its site-packages with the optional `--cv-path` argument to auto_rate.py or auto_check.py. No model download, deployment or live traffic is needed. Keep the original job names below for archive lookups. Allow about 110 GiB of private scratch space in addition to the prior archives. Reuse completed prerequisites. Never overwrite a previous run.

### Runner

Start in the repository root. Set OUT and ASSETS to absolute private paths and GPU and CPU to absolute Python executable paths. Use a dedicated GPU or coordinate the same lock as other work. This helper runs one job at a time and refuses existing output directories. The original experiments ran the scorers concurrently with generation. Run after generation for simplicity. Timing is sensitive to other processes.

```bash
set -eu
umask 077
export CHERT_ASSETS="$ASSETS" CHERT_OUTPUT="$OUT"
export AVATAR_RESOLUTION=512x384 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd research/chertavatar
export PYTHONPATH="$PWD/../..:$PWD:$PWD/replay"
study() (
    name=$1 py=$2 dev=$3 file=$4
    shift 4
    mkdir "$OUT/$name"
    export CHERT_JOB="$name" CUDA_VISIBLE_DEVICES="$dev"
    if [ -n "$dev" ]; then
        exec 9>"$HOME/.chertavatar-gpu0.lock"
        flock -n 9
        test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    fi
    sha256sum replay/*.py ./*.py > "$OUT/$name/hashes.txt"
    timeout -k 8s 2100s "$py" -u "$file" "$@" > "$OUT/$name/run.log" 2>&1
)
gpu() { name=$1; shift; study "$name" "$GPU" 0 "$@"; }
cpu() { name=$1; shift; study "$name" "$CPU" "" "$@"; }
clips() { cpu "$1-sc" replay/phase1_score.py "$1"; }
long_scores() (
    name=$1
    shift
    for arm in "$@"; do
        cpu "$name-$arm" replay/auto_long_score.py "$name" "$arm"
    done
    cpu "$name-color" replay/auto_color.py "$name"
)
```

### Fixed experiments

```bash
gpu a14pairs replay/auto_pairs.py --blocks 24
gpu a14fit replay/auto_fit.py --steps 2000
gpu a14repair replay/auto_trial.py
gpu a14stage replay/auto_cue.py
for name in a14repair a14stage; do
    clips "$name"
    cpu "$name-reg" select_regions.py "$OUT/$name"
done
gpu a14env replay/auto_cue.py --panels grid --arms joint bounded release hold ramp overlap
gpu a14cross replay/auto_cue.py --panels cross --arms joint bounded
gpu a14noise replay/auto_noise.py
gpu a14sink replay/auto_sink.py
for name in a14env a14cross a14noise a14sink; do clips "$name"; done
python auto_report.py "$OUT" a14repair a14stage a14env a14cross a14sink
python auto_effects.py "$OUT" a14noise
```

### Long sessions and presentation

```bash
gpu a14drift replay/auto_long.py --seed 170910 --arms bounded global tile token
gpu a14repeat replay/auto_long.py --seed 170911 --arms joint bounded global
gpu a14outer replay/auto_long.py --seed 170910 --arms bounded outer soft still
gpu a14guard replay/auto_long.py --seed 170911 --arms bounded outer active
long_scores a14drift bounded global tile token
long_scores a14repeat joint bounded global
long_scores a14outer bounded outer soft still
long_scores a14guard bounded outer active
for name in a14drift a14repeat a14outer a14guard; do
    python auto_stability.py "$OUT" "$name"
    cpu "$name-sheet" replay/auto_sheet.py "$name" 2 43 47 89 95
done
cpu a14display replay/auto_screen.py
gpu a14rate replay/auto_rate.py
gpu a14check replay/auto_check.py
clips a14check
python auto_screen_report.py "$OUT/a14display"
python auto_screen_report.py "$OUT/a14rate"
python auto_pairs_report.py "$OUT/a14check"
```

For the original private contact sheets use cycles 2,44,61,86,95 for drift, 2,39,43,89,95 for repeat, 2,42,61,89,95 for outer and 2,43,47,89,95 for guard. Timing is measured on completed compute, with no network, audio playout or phone. The 6.25 Hz samples of the long replay are unsuitable for evaluating lip-sync. The full-rate tests apply the existing 24 FPS selection rule.


### Failure recovery and figures

Use the same runner with complete rate and guard archives. The second arm is an intentional replay of a rejected method. The recovery job uses one pass per generated block. It forks at block 200, then checks the joint and failed control streams against their archives.

```bash
gpu a14fade replay/auto_fade.py
cpu a14fade-sc replay/auto_fade_score.py a14fade
python auto_fade_report.py "$OUT/a14fade"
python auto_plot.py "$OUT" --recovery
```

### Small checks

```bash
python -m unittest discover
(cd replay && "$GPU" -m unittest test_auto_net test_auto_envelope test_auto_anchor)
(cd replay && "$CPU" -m unittest test_auto_display)
```

The local analysis tests need pandas. The plot also needs matplotlib. The private paired sheets and videos are evidence for inspecting failures and must stay out of the public repository.


### Additional diagnostic controls

```bash
cpu a14dim replay/auto_dimming.py a14check
python auto_dim_report.py "$OUT/a14dim"
python auto_threshold.py "$OUT"
gpu a14fresh replay/auto_fresh.py
python auto_fresh_report.py "$OUT/a14fresh"
```

The threshold script uses only saved measurements. The prospective replay uses a new seed with the original renderer. It renders one common prefix, then forks if a silent block meets the earlier trigger. With no trigger, no second trajectory is generated. A quiet replay without a failure cannot establish that the intervention works.
