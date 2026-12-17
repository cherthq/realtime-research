# Reproduce the interaction study

[Findings and decision criteria](../PHASE4.md) · [Numeric evidence](../evidence/phase4) · [Renderer setup](../phase3/README.md)

All commands start in `research/chertavatar`. Nothing in this directory starts a live call, modifies a model file, or releases a candidate to the demo.

## Check the numbers on a CPU

Use Python 3.11, NumPy 1.26.4 and pandas 2.2.3 as in CI. No model, sound or private inputs are required to check the published tables.

```sh
python -m unittest test_phase3 test_phase4
python -m phase3.evidence
python -m phase4.evidence
python -m phase4.brief
python -m phase4.figure
```

`phase4.brief` prints the [one-page comparison](../evidence/phase4/results.md). Use `--write` to regenerate it. CI rebuilds the report and checks it against the tracked copy after the full audit. A thermal stop with an incomplete timing series cannot earn a pass.

The number of skipped tests depends on the optional packages. Use the separate playback environment in [CI](../../../.github/workflows/chertavatar.yml) for the queue tests and a PyTorch environment for tensor checks. The audits check the supplied measurements and reject incomplete cohorts. They do not rerun the H100 or judge how a call sounds.

## Rebuild the inputs

The complete experiment needs the [phase 3 private workspace](../phase3/README.md#replay-the-evidence). Keep the earlier results, including raw RGB, states, codec traces and reference recordings, in place. The tables in Git alone cannot regenerate those files. Use the same private `CHERT_OUTPUT` and `CHERT_RUNS`. Use new output trees for independent repetitions. Never merge data from a stopped run.

1. Set `CHERT_GPU_PY`, `CHERT_CPU_PY`, `CHERT_ASSETS` and the offline feature and phonetic model paths as in phase 3. Keep the CPU interpreter with MediaPipe separate from `CHERT_IQA_PY`, the [image quality environment](../phase3/README.md#image-quality-on-a-cpu). Leave `CHERT_MUSIQ` set to its checked weights. The speaker alignment and feature jobs also use the CPU environments from phase 3.
2. Set `CHERT_PREVIEW_WAV` to the absolute path of the same private preview recording used in the earlier eight-portrait cycle, with `CHERT_PREVIEW_PORTRAIT=call07`. A different WAV is useful for a new test. It will change the comparison.
3. Inspect any configuration without a GPU, for example `bash phase4/replay.sh --dry-run short`. The [shared launcher](../replay/offline.sh) fails on a busy GPU, an existing job directory or a missing completion record. The renderer needs the original frozen model and the same H100 environment. Do not run the list below on a serving GPU. Individual studies are bounded but the complete grid takes hours and stores private video and activation files.
4. Run only the groups needed for an investigation. The following order also describes the dependencies for a complete replay. Scoring starts after its own producer. For the aggregate export, finish the earlier phase 3 tables first.

```bash
set -eu
study() {
  for job in "$@"; do bash phase4/replay.sh "$job"; done
}
screen() {
  study "$1" "$1-sc" "$1-shape" "$1-seams" "ph-$1" "iq-$1" "${1}pair"
}

# Worker controls, voice availability and checkpoints
study paired512 context receipts pathcheck opening paged
study lookup lifetime registered slabs bounce
for job in stageturn stagecut scanturn scancut safeturn safecut lookupturn lookupcut heapcold heapwarm heapsweep heapcut idleturn idleother idlecut admit admitcut reserve reserve2 reservecut warmturn warmcut pageturn pagecut tailturn tailcut stacked stackedcut retry retrycut; do
  study "$job" "$job-sc"
done
study speakturn speakturn-sc speakturn-view speakcut speakcut-sc
study dissect
study cutprobe cutclean cutjump cutjump-sc cutcodec cutcodec-sc cutmotion cutmotion-sc cutlocal cutlocal-sc cutpath cutpath-sc cutlate cutlate-sc
study pathflow localpose pathwire pathwire-sc planar planarwire planarwire-sc
# The GPU Python for these two confirmations also needs OpenCV 4.11.
# Install it there or export CHERT_OPENCV_SITE with just the cv2 directory inside.
study cutcode cutcode-sc cutsteady cutsteady-sc cutreturn cutreturn-sc cutbrake cutbrake-sc
study cutnew cutnew-sc cutmid cutmid-sc
study clockguard clockturn clockturn-sc clockturn-view clockother clockother-sc clockother-view clockcut clockcut-sc videostart
study carryturn carryturn-sc carryturn-view carryother carryother-sc carryother-view carrycut carrycut-sc
study backupcut backupcut-sc reserveturn reserveturn-sc reserveturn-view

# Attention, activation reuse, precision, transfer and decoder
study kernel512 kernel768 sdp512 sdp768 proj512 proj768 prof512 prof768
study transfer download packed768 react sensitivity eofit border leaseguard lease overwrite layout768 tile768
study tile768-shape ph-tile768 iq-tile768 widepair
for job in confirm768 confirm512 confirm640; do
  study "$job" "$job-sc" "$job-shape" "ph-$job" "iq-$job"
done
study service768 capture768
study gridsample
study lift512
study spatial640 spatial640-coverage iq-spatial640
for job in lift640 lift768 band640 body640; do
  study "$job" "$job-sc" "$job-shape" "ph-$job" "iq-$job"
done
study band640-coverage body640-coverage
study bearing firsteyes
for job in precision mixed short offsets energy phaseangle exclude tile512; do screen "$job"; done
screen regional
screen completepcm
study ref1 ref1-sc ref1-shape ref1-seams ph-ref1 iq-ref1
study mouthmap mouthmap-sc mouthmap-shape mouthmap-seams ph-mouthmap mouthpair
screen factor
screen closing
study sparse8 rowcheck sparse32
screen holdword
screen tailgain
screen cueread
screen cuelast
screen cuefresh
for job in origin4 origin2 cuethin; do
  study "$job" "$job-sc" "$job-shape" "$job-seams" "ph-$job" "iq-$job"
done
study span
screen striplight
study striplightspan
screen harmonic
study harmonicspan
screen bodyfill
study bodyfillspan
screen bodykeys
study bodykeysspan
screen bodytext
study bodytextspan
screen bodyband
study bodybandspan
screen bodydose
study bodydosespan
for job in raster4 raster2 rastersplit; do
  study "$job" "$job-sc" "ph-$job" "iq-$job"
done
study rasterspan rasterview
study paced512 paced640 paced768
for job in portraitgate portraitshift; do
  study "$job" "$job-sc" "ph-$job" "iq-$job" "$job-torso"
done
screen solvergates
study releasecue releasecue-sc releasecue-shape releasecue-seams ph-releasecue
study aimrest aimrest-sc aimrest-appearance aimrest2 aimrest2-sc aimrest2-appearance
study aimview pulseidle pulseidle-sc pulseidle2 pulseidle2-sc pulseview

# Long-run appearance, coding and post-decode detail
study bands spectrum spectrum-sc spectrum-appearance iq-spectrum bands-spectrum
study fresh fresh-sc mouthpixels upper upper-sc tinttest tinttest-sc tintmore tintmore-sc
study facetrace facespan
study newtint newtint-sc newtint-trace newtint-span
study voiceclock stable16 stable16-sc stable1 stable1-sc
for job in transfer10 quiet10 restseed rollgate guardseed lineage4 lineage2; do
  study "$job" "$job-sc" "$job-appearance" "$job-view" "iq-$job" "$job-mirror"
done
study open4 open2 open16
for job in crossa4 crossa2 crossasplit crossb4 crossb2 crossbsplit \
           gridalate gridaearly gridabare gridblate gridbearly gridbbare; do
  study "$job" "$job-sc" "ph-$job" "iq-$job" "$job-torso"
done
study crossview gridview shoulderpath
study switches switches-sc switches2 switches2-sc
study decimate qguard
for job in qstale qreach qdouble qgroup qmiddle qfirst qfurther qright; do
  study "$job" "$job-sc" "$job-shape" "$job-seams" "ph-$job" "iq-$job"
done
study qspan qview qduration qbudget durationview budgetview
study qswitch qagain qagain-sc qagain-shape qagain-seams ph-qagain iq-qagain qagainspan againview
study rollgate-sync guardseed-sync lineage4-sync lineage2-sync lineup
study flowmain flowagain
study palette alignment colorwatch facewatch facegrid faceparts propagate shifts brightness reset resettest receiver reconstruct lattice fingerprint
study rgb640 lattice8
# After propagate supplies verified .bin inputs
study features personal unseen unseen-sc intratick crossvoice facescale
study mouthaxis mouthsign mouthsign-sc mouthslots mouthslots-sc
screen gapcode
study pausepixels # after tailgainpair
```

The reference tests need the `react` inputs. Only `ref1` met the error threshold across all selected locations. The comparison excludes `ref0` and `ref2` from rendering. A dry run does not establish that an architecture was selected or timed. Do not add an unmeasured arm to the evidence.

## Replay the scheduling simulations

Run these commands in the playback environment with the repository root and `playground` on `PYTHONPATH`. The simulator uses a virtual clock, without the GPU or an API. The first three sweeps use development settings. The fourth changes the timings, packet sizes and disturbances.

```bash
export PYTHONPATH="$PWD:$PWD/../..:$PWD/playground"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m phase4.simulate "$CHERT_OUTPUT/admit1.csv" --methods joint7 bound7 meet7 spare7
python -m phase4.simulate "$CHERT_OUTPUT/admit2.csv" --methods joint7 floor7 floorb7 floorc7
python -m phase4.simulate "$CHERT_OUTPUT/admit3.csv" --methods joint7 paced7 pacedb7 pacedc7
python -m phase4.simulate "$CHERT_OUTPUT/admit4.csv" --methods joint7 paced7 pacedb7 pacedc7 --confirm
for k in 1 2; do
  extra=()
  if [[ $k == 2 ]];then extra+=(--confirm);fi
  python -m phase4.simulate "$CHERT_OUTPUT/veto$k.csv" --methods joint7 paced7 guard20 guard40 guard80 "${extra[@]}"
  python -m phase4.simulate "$CHERT_OUTPUT/choose$k.csv" --methods joint7 choose20 choose40 "${extra[@]}"
done
python -c 'from phase4 import frontier; from pathlib import Path; import os; p=Path(os.environ["CHERT_OUTPUT"]); frontier.export(p)["availability"].to_csv(p/"times.csv",index=False)'
AVATAR_RESOLUTION=512x384 python -m phase4.idle_sim "$CHERT_OUTPUT/idlegrid.csv" "$CHERT_OUTPUT/times.csv"
AVATAR_RESOLUTION=512x384 python -m phase4.opening_sim "$CHERT_OUTPUT/firstlook.csv" "$CHERT_OUTPUT/times.csv"
AVATAR_RESOLUTION=512x384 python -m phase4.opening_sim "$CHERT_OUTPUT/firstsafe.csv" "$CHERT_OUTPUT/times.csv" --protect
python -m phase4.shadow "$CHERT_OUTPUT/tape1.csv" "$CHERT_OUTPUT/times.csv"
for prefix in clock safeshift; do
  arms=(joint7 shiftA shiftB shiftC)
  if [[ $prefix == safeshift ]];then arms=(joint7 shiftD shiftE shiftF);fi
  python -m phase4.shadow "$CHERT_OUTPUT/${prefix}0.csv" "$CHERT_OUTPUT/times.csv" --all-phases --methods "${arms[@]}"
  python -m phase4.simulate "$CHERT_OUTPUT/${prefix}1.csv" --methods "${arms[@]}"
  python -m phase4.simulate "$CHERT_OUTPUT/${prefix}2.csv" --methods "${arms[@]}" --confirm
done
python -m phase4.simulate "$CHERT_OUTPUT/safeshift3.csv" --methods joint7 shiftD --stress
```

## Export and review

Use the CPU audit environment again. Point `--dest` at a new folder alongside a matching `phase3` folder for a fresh export.

```sh
python -m phase4.evidence --private "$CHERT_OUTPUT" --dest evidence/phase4
python -m phase4.brief --write
python -m phase4.figure --root evidence/phase4
python -m phase4.review "$CHERT_OUTPUT"
```

Open `review4/index.html` under the private output directory. `--partial` shows only completed comparisons while work is in progress. To open a specific study, append the fragment in the first column to the file URL. The last number selects a clip, starting at 1.

| Fragment | What to look for |
| --- | --- |
| `#lineup/1` | Watch the shoulders and the end of the last word across the longer recordings. |
| `#papergrid/1` | Compare all three renderers at 768 × 512. This is the 3:2 research view. The application remains 4:3. |
| `#bodydose/1` | Check the change in pose and mouth opening as the renderer receives additional speech. |
| `#quartercheck/20` | Compare 16-frame and 8-frame commits on recording 3, offset 30. Step through 0.64 and 0.68 s to see where the short version closes earlier. |

Use a single-version button to enlarge the same moment. The movies play at a common rate. Rendering and queue delays are in the timing tables. A call's first non-silent sample and its first meaningful word can be far apart, especially during retrieval.

Keep the review tree, enrollment assets, transcripts, weights, raw audio, model state and codec payloads private.
