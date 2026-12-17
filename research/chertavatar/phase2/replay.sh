#!/usr/bin/env bash
# Run one offline job. No service startup, API account or new training data.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
p="$PWD"
repo="$(cd ../.. && pwd)"
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
if [[ $# != 1 ]]; then echo "Usage: bash phase2/replay.sh [--dry-run] JOB" >&2; exit 2; fi
job="$1"
gpu=1
cases=(0 1 2 3 4 5 6 7)
starts=(16 8 24 4 20 12 28 2 18 10 26 6 22 14 30 1 17 9 25 5)
cuts=(--phases 16 0 24 8 20 4 28 12 18 2 26 10 22 6 30 14
      --cut-ms 347 35 185 500 635 760 950 1180 515 255 80 420 555 735 1015 1265)
pace=(phase2.pace --root "${CHERT_RUNS:-$repo/runs}" --movie)
case "$job" in
  pulse) args=(phase2.pace --traces pulse --methods two stream7 --phases 16 --movie);;
  control) args=(phase2.bench --methods joint temporary);;
  window) args=(phase2.bench --methods 16+7 16+3 16+0 8+7 8+3 8+0);;
  matched) args=(phase2.bench --cases "${cases[@]}" --methods two temporary 16+7);;
  cue32) args=(phase2.bench --cases "${cases[@]}" --methods cue7);;
  control-sc|window-sc|matched-sc|cue32-sc)
    gpu=0
    args=(phase1_score "${job%-sc}");;
  proof) args=(phase2.proof);;
  cache1) args=(phase2.cache_bench);;
  prefill1) args=(phase2.prefill);;
  math32) args=("${pace[@]}" --traces math --methods two stream7 queue7
                --phases "${starts[@]}" 21 13 29 3 19 11 27 7 23 15 31 0);;
  joined8) args=("${pace[@]}" --traces math --methods two temporary queue7 stream7
                 --phases 16 0 8 24 4 20 12 28);;
  recovery) args=(phase2.recovery);;
  restarts) gpu=0; args=(phase2.restarts);;
  codec) gpu=0; args=(phase2.codec_probe);;
  clock) gpu=0; args=(phase2.clock_probe);;
  answer20) args=("${pace[@]}" --traces answer --methods two stream7 inset7
                  --phases "${starts[@]}");;
  mixed4) args=("${pace[@]}" --traces search a b --methods two stream7 inset7 cue7
                --phases 16 0 8 24);;
  cuts16) args=("${pace[@]}" --traces answer --methods two noabort7 stream7 "${cuts[@]}");;
  standby16) args=("${pace[@]}" --traces answer --methods stream7 standby7 "${cuts[@]}");;
  # Repeat every pair without movie work, to check cut timing independently.
  confirm16) args=(phase2.pace --root "${CHERT_RUNS:-$repo/runs}" --traces answer
                   --methods stream7 standby7 guarded7 "${cuts[@]}");;
  guard4) args=(phase2.pace --root "${CHERT_RUNS:-$repo/runs}" --traces answer pulse
                --methods stream7 guarded7 --phases 16 8 0 24);;
  paired4) args=("${pace[@]}" --traces math answer --methods stream7 paired7 --phases 16 8 0 24);;
  splice8) args=("${pace[@]}" --traces answer --methods stream7 paired7 --phases 16 0 24 8 20 26 30 14
                 --cut-ms 347 35 185 500 635 80 1015 1265);;
  paired-sc) gpu=0; args=(phase2.score_movies paired4 splice8);;
  uncut4) args=("${pace[@]}" --traces answer pulse --methods stream7 standby7 --phases 16 8 0 24);;
  movies) gpu=0; args=(phase2.score_movies math32 answer20 mixed4 cuts16 standby16 uncut4 joined8);;
  *) echo "Unknown job $job" >&2; exit 2;;
esac

if ((dry)); then printf '%q ' "${args[@]}"; echo; exit; fi
resolution=512x384
source "$p/replay/offline.sh"
