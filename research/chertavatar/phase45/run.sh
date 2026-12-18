#!/usr/bin/env bash
# Run with CHERT_OUTPUT and CHERT_ASSETS set to private absolute paths.
set -euo pipefail
d=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$d/../.." && pwd)
cd "$d"
kind=$1
job=$2
shift 2
: "${CHERT_OUTPUT:?}" "${CHERT_ASSETS:?}"
[[ $job =~ ^[a-z0-9_-]+$ && $CHERT_OUTPUT = /* && $CHERT_ASSETS = /* ]]
export CHERT_JOB=$job PYTHONPATH="$repo:$d:$d/replay:$d/playground" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 AVATAR_RESOLUTION=${AVATAR_RESOLUTION:-512x384}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
umask 077
case "$kind" in
gpu)
  py=${CHERT_GPU_PY:?}
  export CUDA_VISIBLE_DEVICES=0
  # A different allocator changed the VAE output and its clock on H100.
  # Never inherit an undocumented override from another research job.
  unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
  case "${CHERT_ALLOCATION:-expandable}" in
    expandable) export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ;;
    default) ;;
    *) echo 'Expected CHERT_ALLOCATION=expandable or default' >&2; exit 64 ;;
  esac
  exec 9>"$HOME/.chertavatar-gpu0.lock"
  flock -n 9 || exit 75
  jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  [[ -z $jobs ]] || { echo 'GPU in use' >&2;exit 75; }
  ;;
cpu) py=${CHERT_CPU_PY:?};export CUDA_VISIBLE_DEVICES=''; unset CHERT_EXTRA_PACKAGES ;;
iqa) py=${CHERT_IQA_PY:?};export CUDA_VISIBLE_DEVICES='';unset CHERT_EXTRA_PACKAGES ;;
torch) py=${CHERT_GPU_PY:?};export CUDA_VISIBLE_DEVICES='' ;;
*) exit 64 ;;
esac
mkdir -p "$CHERT_OUTPUT"
mkdir "$CHERT_OUTPUT/$job"
if [[ $kind == gpu ]]; then
  printf '%s\n' "${CHERT_ALLOCATION:-expandable}" >"$CHERT_OUTPUT/$job/allocator.txt"
fi
trap 'echo $? > "$CHERT_OUTPUT/$job.exit"' EXIT
timeout -k 10s "${CHERT_LIMIT:-600}" "$py" -c '
import os, runpy, sys
if os.environ.get("CHERT_EXTRA_PACKAGES"):
    sys.path.append(os.environ["CHERT_EXTRA_PACKAGES"])
sys.argv.pop(0)
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
' "phase45.$@" </dev/null
test -s "$CHERT_OUTPUT/$job/complete.json"
