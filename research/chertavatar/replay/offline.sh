# Shared by the offline research allowlists. Source after resolving a job.
: "${CHERT_ASSETS:?Set CHERT_ASSETS to the absolute path of the prepared assets}"
: "${CHERT_OUTPUT:?Set CHERT_OUTPUT to a private absolute output directory}"
[[ "$CHERT_ASSETS" == /* && "$CHERT_OUTPUT" == /* && -d "$CHERT_ASSETS" ]]
export CHERT_JOB=$job PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo:$p:$p/replay:$p/playground"
export HF_HUB_OFFLINE=1 AVATAR_RESOLUTION="$resolution" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if ((gpu)); then
  if [[ "$job" == cutmid || "$job" == cutnew ]]; then
    export PYTHONPATH="$PYTHONPATH${CHERT_OPENCV_SITE:+:$CHERT_OPENCV_SITE}"
  fi
  py="${CHERT_GPU_PY:-$repo/.venv-avatarforever/bin/python}"
  export CUDA_VISIBLE_DEVICES=0
  exec 9>"$HOME/.chertavatar-gpu0.lock"
  flock -n 9 || { echo 'Another study owns GPU 0' >&2; exit 1; }
  jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  [[ -z "$jobs" ]] || { echo 'GPU 0 is busy' >&2; exit 1; }
elif [[ "$job" == clock || "$job" == context ]]; then
  py="${CHERT_GPU_PY:-$repo/.venv-avatarforever/bin/python}"
  export CUDA_VISIBLE_DEVICES=''
elif [[ "$job" == codec || "$job" == delivery || "$job" == cutcodec || "$job" == pathwire || "$job" == planarwire || "$job" == panelcodec || "$job" == headcodec || "$job" == texturecodec || "$job" == cadence ]]; then
  # Match the replay encoder but do not initialize a model or CUDA.
  py="${CHERT_CODEC_PY:-${CHERT_GPU_PY:-$repo/.venv-avatarforever/bin/python}}"
  export CUDA_VISIBLE_DEVICES=''
  [[ "$job" != codec ]] || test -f "$CHERT_OUTPUT/matched/complete.json"
else
  py="${CHERT_CPU_PY:?Set CHERT_CPU_PY to the MediaPipe python executable}"
  export CUDA_VISIBLE_DEVICES=''
  unset CHERT_EXTRA_PACKAGES
  if [[ "$job" == paired-sc ]]; then
    test -f "$CHERT_OUTPUT/paired4/complete.json"
    test -f "$CHERT_OUTPUT/splice8/complete.json"
  elif [[ "$job" == *-sc ]]; then
    test -f "$CHERT_OUTPUT/${job%-sc}/complete.json"
  fi
fi
[[ -x "$py" ]] || { echo "Missing Python $py" >&2; exit 1; }
mkdir -p "$CHERT_OUTPUT"
mkdir "$CHERT_OUTPUT/$job"
trap 'echo $? > "$CHERT_OUTPUT/$job.exit"' EXIT
# Keep the GPU environment first when reusing the call stack's Python packages.
limit=1600s
case "$job" in
  shoulderpath|switches|switches2|switches-sc|switches2-sc|guardseed|guardseed-*|rollgate|rollgate-*|cuefresh|cuelast|striplight|harmonic|bodyfill|bodykeys|bodytext|bodyband|bodydose) limit=3300s;;
  speakturn|cueread|completepcm|portraitgate|portraitshift|stageturn|scanturn|safeturn|idleturn|idleother|propagate|factor|mouthmap|releasecue|warmturn|retry|confirm768) limit=2400s;;
  lifetime|registered|slabs) limit=2700s;;
esac
timeout --kill-after=10s "$limit" "$py" -c '
import os, runpy, sys
if os.environ.get("CHERT_EXTRA_PACKAGES"):
    sys.path.append(os.environ["CHERT_EXTRA_PACKAGES"])
sys.argv.pop(0)
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
' "${args[@]}" </dev/null
test -s "$CHERT_OUTPUT/$job/complete.json"
