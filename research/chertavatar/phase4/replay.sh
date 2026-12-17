#!/usr/bin/env bash
# Private, single-GPU replay. Each job needs a fresh destination.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
p="$PWD"
repo="$(cd ../.. && pwd)"
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
if [[ $# != 1 ]]; then echo "Usage: bash phase4/replay.sh [--dry-run] JOB" >&2; exit 2; fi
job=$1
gpu=1
resolution=512x384
shared=(--fused-rms --rotate --shared --group-rows --cue-cache --normalized-text)
fast=("${shared[@]}" --workspace --affine --pixels --reuse-history single --av-rows)
pace=(phase4.pace --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --methods joint7 paced7 pacedb7 --movie)
shadow=(phase4.pace --shadow --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --methods joint7 choose40 --movie)
clock_core=(phase4.clock_trial --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --movie --keep-video)
clock=("${clock_core[@]}" --methods joint7 shiftD)
reserve=("${clock_core[@]}" --carry --reserve --methods joint7 shiftD reserveD)
stacked=(phase4.stacked --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --methods joint7 lean7 --movie)
retry=(phase4.rewind_pace --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --methods source7 exact7 after7 defer7 --movie)
lane=(phase4.lane --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
      --cache-schedule --prepared-audio graph --methods carry7 chunks7 stitch7 split7 --movie)
opening=(phase4.prefix_pace --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
         --cache-schedule --prepared-audio graph --methods joint7 hot7 paced7 early7 pacedb7 earlyb7 --movie)
case "$job" in
  lineage2-mirror|lineage4-mirror|guardseed-mirror|rollgate-mirror|transfer10-mirror|quiet10-mirror|restseed-mirror) gpu=0;args=(phase4.rhythm_view "${job%-mirror}");;
  decimate) gpu=0;args=(phase4.decimate);;
  pausepixels) gpu=0;args=(phase4.pause_pixels);;
  pulseview) gpu=0;args=(phase4.pulse_view pulseidle);;
  aimview) gpu=0;args=(phase4.pulse_view aimrest);;
  mouthpixels) gpu=0;args=(phase4.mouth_pixels fresh);;
  mouthaxis) gpu=0;args=(phase4.direction --fit);;
  mouthsign|mouthslots)
    slot=()
    if [[ $job == mouthslots ]]; then slot=(--slots); fi
    args=(phase4.direction --draw "${slot[@]}" "${shared[@]}" --workspace --affine --pixels --reuse-history plain --swap-cues --prepared-audio cached);;
  mouthsign-sc) gpu=0;args=(phase4.direction --measure);;
  mouthslots-sc) gpu=0;args=(phase4.direction --measure --slots);;
  facescale) gpu=0;args=(phase4.intratick --scale);;
  crossvoice) gpu=0;args=(phase4.intratick --rotate);;
  intratick) gpu=0;args=(phase4.intratick);;
  personal) gpu=0;args=(phase4.personal);;
  features) gpu=0;args=(phase4.features);;
  firsteyes) gpu=0;args=(phase4.bearing_trial --warm);;
  bearing) gpu=0;args=(phase4.bearing_trial);;
  overwrite) args=(phase4.deferred_trial --guards --overwrite "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  leaseguard) args=(phase4.deferred_trial --guards "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  lease) args=(phase4.deferred_trial --fused-rms --rotate --shared --group-rows --normalized-text
           --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
           --cache-schedule --prepared-audio graph);;
  border) args=(phase4.border_trial);;
  eofit) args=(phase4.edge_trial);;
  transfer) args=(phase4.transfer);;
  raster4|raster2|rastersplit|paced512|paced640|paced768)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    module=phase4.published_grid
    if [[ $job == paced* ]];then module=phase4.sustain; fi
    args=("$module" "$job" --fused-rms --rotate --shared --group-rows --normalized-text
          --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
          --cache-schedule --prepared-audio graph);;
  raster4-sc|raster2-sc|rastersplit-sc) gpu=0;args=(phase1_score "${job%-sc}" --paper-grid);;
  capture768|service768|body640|band640|spatial640|layout768|tile768|tile512|confirm768|confirm512|confirm640|lift512|lift640|lift768)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    w=768
    if [[ $job == tile512 ]];then w=512;fi
    if [[ $job == body640 ]];then w=640;fi
    if [[ $job == confirm* ]];then w=${job#confirm};fi
    if [[ $job == lift* ]];then w=${job#lift};fi
    if [[ $job == spatial640 || $job == band640 ]];then w=640;fi
    args=(phase4.combined --width "$w" --fused-rms --rotate --shared --group-rows --normalized-text
          --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
          --cache-schedule --prepared-audio graph)
    if [[ $job == confirm* ]];then args+=(--confirm);fi
    if [[ $job == lift* ]];then args+=(--confirm --couple);fi
    if [[ $job == spatial640 || $job == band640 ]];then args+=(--confirm --couple --spatial);fi
    if [[ $job == body640 ]]; then args+=(--confirm --couple --body);fi
    if [[ $job == band640 ]]; then args+=(--band);fi
    if [[ $job == capture768 ]]; then args+=(--confirm --capture-decoder); fi
    if [[ $job == service768 ]]; then args+=(--confirm --service); fi
    if [[ $job == tile768 ]];then args+=(--dense);fi;;
  download) args=(phase4.download --fused-rms --rotate --shared --group-rows --normalized-text
           --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
           --cache-schedule --prepared-audio graph);;
  sensitivity)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.sensitivity --fused-rms --rotate --shared --group-rows --normalized-text
        --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
        --cache-schedule --prepared-audio graph);;
  gapcodepair|tailgainpair|solvergatespair|holdwordpair|closingpair|factorpair|excludepair|phaseanglepair|tile512pair|precisionpair|mixedpair|regionalpair|completepcmpair|cuereadpair|cuelastpair|cuefreshpair|striplightpair|harmonicpair|bodyfillpair|bodykeyspair|bodytextpair|bodybandpair|bodydosepair|shortpair|offsetspair|energypair|mouthpair)
    gpu=0
    case "$job" in
      solvergatespair) args=(phase3.score_review solvergates --methods joint secondLip --stress);;
      gapcodepair) args=(phase3.score_review gapcode --methods joint gapDown --stress);;
      tailgainpair) args=(phase3.score_review tailgain --methods joint tailRamp --stress);;
      holdwordpair) args=(phase3.score_review holdword --methods joint holdStart --stress);;
      closingpair) args=(phase3.score_review closing --methods joint edgeQuarter --stress);;
      factorpair) args=(phase3.score_review factor --methods joint guided --stress);;
      excludepair) args=(phase3.score_review exclude --methods joint avoidLip --stress);;
      phaseanglepair) args=(phase3.score_review phaseangle --methods joint coarse --stress);;
      tile512pair) args=(phase3.score_review tile512 --methods joint tile --stress);;
      precisionpair) args=(phase3.score_review precision --methods joint fast --stress);;
      mixedpair) args=(phase3.score_review mixed --methods joint protected --stress);;
      offsetspair) args=(phase3.score_review offsets --methods joint retime5 --stress);;
      regionalpair) args=(phase3.score_review regional --methods joint lagBody --stress);;
      completepcmpair) args=(phase3.score_review completepcm --methods joint omit5 --stress);;
      cuereadpair) args=(phase3.score_review cueread --methods joint middle8 --stress);;
      cuelastpair) args=(phase3.score_review cuelast --methods joint hold28 --stress);;
      cuefreshpair) args=(phase3.score_review cuefresh --methods joint hold28 --stress);;
      striplightpair) args=(phase3.score_review striplight --methods joint noOutput --stress);;
      harmonicpair) args=(phase3.score_review harmonic --methods joint lastPair --stress);;
      bodyfillpair) args=(phase3.score_review bodyfill --methods joint pastTail --stress);;
      bodykeyspair) args=(phase3.score_review bodykeys --methods joint bodyRead --stress);;
      bodytextpair) args=(phase3.score_review bodytext --methods joint talkBody --stress);;
      bodybandpair) args=(phase3.score_review bodyband --methods joint bandBody --stress);;
      bodydosepair) args=(phase3.score_review bodydose --methods joint fourMore --stress);;
      shortpair) args=(phase3.score_review short --methods joint retime3 --stress);;
      energypair) args=(phase3.score_review energy --methods joint energy --stress);;
      mouthpair) args=(phase3.score_review mouthmap --methods joint0 jointCue --stress);;
    esac;;
  proj512|proj768) args=(phase4.matrix_probe --project --width "${job#proj}");;
  sdp512|sdp768) args=(phase4.attention_probe --width "${job#sdp}");;
  prof512|prof768)
    m=phase3.profile_gpu
    if [[ $job == prof768 ]];then
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      m=phase4.profile_packed
    fi
    args=("$m" --calibrate "${fast[@]}" --swap-cues --prepared-audio graph --cache-schedule);;
  rgb640)
    resolution=640x480
    args=(phase3.preview "${fast[@]}" --swap-cues --prepared-audio graph --cache-schedule --cycle --save-wide);;
  unseen) args=(phase4.other_speech "${shared[@]}" --workspace --affine --pixels --reuse-history plain --swap-cues --prepared-audio cached);;
  unseen-sc) gpu=0;args=(phase4.other_speech --score);;
  propagate) args=(phase4.propagate "${shared[@]}" --workspace --affine --pixels --reuse-history plain --swap-cues --prepared-audio cached);;
  stable16|stable1|newtint|upper|fresh|tinttest|tintmore) args=(phase4.face_trial "$job" "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  newtint-span) gpu=0;args=(phase4.cadence --source newtint --playback);;
  newtint-trace) gpu=0;args=(phase4.cadence --source newtint);;
  facespan) gpu=0;args=(phase4.cadence --playback);;
  facetrace) gpu=0;args=(phase4.cadence);;
  stable16-sc|stable1-sc|newtint-sc|upper-sc|fresh-sc|tinttest-sc|tintmore-sc) gpu=0;args=(phase4.face_score "${job%-sc}");;
  faceparts) gpu=0;args=(phase4.color_watch --ablate);;
  facegrid) gpu=0;args=(phase4.color_watch --grid);;
  facewatch) gpu=0;args=(phase4.color_watch --face);;
  colorwatch) gpu=0;args=(phase4.color_watch);;
  shifts) gpu=0;args=(phase4.color_watch --captured);;
  palette|alignment) gpu=0; if ((!dry)); then export CHERT_CPU_PY="${CHERT_GPU_PY:?Set the GPU interpreter for PyTorch on CPU}";fi;args=("phase4.$job");;
  context) gpu=0;args=(phase4.context_probe);;
  receipts) gpu=0;args=(phase4.receipts);;
  spectrum) export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;args=(phase4.portrait_trial "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  bands-spectrum) gpu=0;args=(phase4.bands --check spectrum);;
  spectrum-sc) gpu=0;args=(phase3.score_rollout spectrum);;
  spectrum-appearance) gpu=0;args=(phase3.score_features spectrum);;
  iq-spectrum|receiver|reconstruct|lattice|lattice8|fingerprint)
    gpu=0;args=(phase3.score_iqa spectrum)
    if [[ $job == receiver || $job == reconstruct || $job == lattice || $job == fingerprint ]]; then args=("phase4.$job"); fi
    if [[ $job == lattice8 ]]; then args=(phase4.lattice --confirm); fi
    if ((!dry));then
      export CHERT_CPU_PY=${CHERT_IQA_PY:?Set the private CPU IQA interpreter}
      export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
      : "${CHERT_MUSIQ:?Set the approved MUSIQ path}"
    fi;;
  bands) gpu=0;args=(phase4.bands);;
  reset|resettest)
    gpu=0;args=(phase4.keyframe)
    if [[ $job == resettest ]]; then args+=(--confirm); fi
    if ((!dry)); then
        export CHERT_CPU_PY=${CHERT_IQA_PY:?Set the CPU IQA interpreter}
        export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
    fi;;
  brightness)
    gpu=0;args=(phase4.light_probe)
    if ((!dry)); then export CHERT_CPU_PY=${CHERT_IQA_PY:?Set the CPU IQA interpreter}; fi;;
  kernel512|kernel640|kernel768)
    if [[ $job == kernel640 ]];then resolution=640x480;fi
    args=(phase4.matrix_probe --width "${job#kernel}");;
  rowcheck) args=(phase4.row_check);;
  sparse8|sparse32)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.route "${fast[@]}")
    if [[ $job == sparse8 ]]; then args+=(--pilot); fi;;
  solvergates) args=(phase4.natural_phase --solver "${fast[@]}");;
  gapcode) args=(phase4.display_code "${fast[@]}");;
  gridalate|gridaearly|gridabare|gridblate|gridbearly|gridbbare|crossa4|crossa2|crossasplit|crossb4|crossb2|crossbsplit) args=(phase4.crossed "$job" "${fast[@]}");;
  portraitgate|portraitshift) args=(phase4.generalization "$job" "${fast[@]}");;
  origin2|origin4)
    args=(phase3.bench --methods native adaptive --native-steps "${job#origin}" --cases 0 1 2 3 4 5 6 7
          --shifts 4 13 20 29 --seed 12879 --seed-offset 86203 --rest-ms 500 --period-ms 1280);;
  cuefresh|cuethin) args=(phase4.natural_phase --fresh "$job" "${fast[@]}");;
  bodydose) args=(phase4.natural_phase --dose "${fast[@]}");;
  bodydosespan) gpu=0;args=(phase4.span --dose);;
  bodyband) args=(phase4.natural_phase --band "${fast[@]}");;
  rasterspan) gpu=0;args=(phase4.span --raster);;
  bodybandspan) gpu=0;args=(phase4.span --band);;
  bodytext) args=(phase4.natural_phase --pose "${fast[@]}");;
  bodytextspan) gpu=0;args=(phase4.span --pose);;
  bodykeys) args=(phase4.natural_phase --observed "${fast[@]}");;
  bodykeysspan) gpu=0;args=(phase4.span --observed);;
  bodyfill) args=(phase4.natural_phase --forecast "${fast[@]}");;
  bodyfillspan) gpu=0;args=(phase4.span --forecast);;
  harmonic) args=(phase4.natural_phase --harmonic "${fast[@]}");;
  harmonicspan) gpu=0;args=(phase4.span --harmonic);;
  qguard|qswitch) args=(phase3.guards --quarters --predict-rest --fused-rms --rotate --shared --group-rows --freeze-text --normalized-text
                --workspace --affine --pixels --reuse-history single --av-rows)
    if [[ $job == qswitch ]];then args+=(--variable-right);fi;;
  gridview) gpu=0;args=(phase4.provisional_view --crossed --extra gridview);;
  durationview|budgetview|againview|rasterview) gpu=0;args=(phase4.provisional_view --extra "$job");;
  crossview) gpu=0;args=(phase4.provisional_view --crossed);;
  qview) gpu=0;args=(phase4.provisional_view);;
  qspan) gpu=0;args=(phase4.span --quarters);;
  qagainspan) gpu=0;args=(phase4.span --repeat);;
  qbudget) gpu=0;args=(phase4.span --budget);;
  qduration) gpu=0;args=(phase4.span --duration);;
  qagain|qmiddle|qfirst|qfurther|qright|qdouble|qgroup|qstale|qreach) args=(phase4.provisional "$job" "${fast[@]}" --cache-schedule --prepared-audio graph);;
  striplight) args=(phase4.natural_phase --isolate "${fast[@]}");;
  cuelast) args=(phase4.natural_phase --late "${fast[@]}");;
  cueread) args=(phase4.natural_phase --depth "${fast[@]}");;
  tailgain) args=(phase4.natural_phase --tailgain "${fast[@]}");;
  holdword) args=(phase4.natural_phase --holdword "${fast[@]}");;
  closing) args=(phase4.natural_phase --closing "${fast[@]}");;
  factor) args=(phase4.natural_phase "${fast[@]}");;
  exclude|phaseangle|energy|precision|completepcm|short|offsets|mixed|regional|ref[012])
    study=$job
    if [[ $job == precision || $job == mixed ]];then export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;fi
    case "$study" in ref0) study=fixed;;ref1) study=one;;ref2) study=two;; esac
    args=(phase4.panel "$study" --fused-rms --rotate --shared --group-rows --normalized-text
          --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
          --cache-schedule --prepared-audio graph);;
  gapcode-sc|gridalate-sc|gridaearly-sc|gridabare-sc|gridblate-sc|gridbearly-sc|gridbbare-sc|crossa4-sc|crossa2-sc|crossasplit-sc|crossb4-sc|crossb2-sc|crossbsplit-sc|portraitgate-sc|portraitshift-sc|tailgain-sc|solvergates-sc|holdword-sc|closing-sc|factor-sc|exclude-sc|phaseangle-sc|tile512-sc|energy-sc|precision-sc|mixed-sc|regional-sc|completepcm-sc|cueread-sc|cuelast-sc|cuefresh-sc|cuethin-sc|origin2-sc|origin4-sc|qagain-sc|qmiddle-sc|qfirst-sc|qfurther-sc|qright-sc|qdouble-sc|qgroup-sc|qstale-sc|qreach-sc|striplight-sc|harmonic-sc|bodyfill-sc|bodykeys-sc|bodytext-sc|bodyband-sc|bodydose-sc|short-sc|offsets-sc|ref[012]-sc) gpu=0;args=(phase1_score "${job%-sc}");;
  gridsample) gpu=0;args=(phase4.wide_pair --confirm);;
  widepair) gpu=0;args=(phase4.wide_pair);;
  spatial640-coverage|body640-coverage|band640-coverage) gpu=0;args=(phase4.coverage "${job%-coverage}");;
  body640-sc|band640-sc|spatial640-sc|lift640-sc|lift768-sc|confirm512-sc|confirm640-sc|confirm768-sc) gpu=0;args=(phase1_score "${job%-sc}" --common-grid);;
  body640-shape|band640-shape|spatial640-shape|gapcode-shape|lift640-shape|lift768-shape|confirm512-shape|confirm640-shape|confirm768-shape|tile768-shape|tailgain-shape|solvergates-shape|holdword-shape|closing-shape|factor-shape|exclude-shape|phaseangle-shape|tile512-shape|energy-shape|precision-shape|mixed-shape|regional-shape|completepcm-shape|cueread-shape|cuelast-shape|cuefresh-shape|cuethin-shape|origin2-shape|origin4-shape|qagain-shape|qmiddle-shape|qfirst-shape|qfurther-shape|qright-shape|qdouble-shape|qgroup-shape|qstale-shape|qreach-shape|striplight-shape|harmonic-shape|bodyfill-shape|bodykeys-shape|bodytext-shape|bodyband-shape|bodydose-shape|short-shape|offsets-shape|ref[012]-shape) gpu=0;args=(phase3.score_shape "${job%-shape}");;
  gapcode-seams|tailgain-seams|solvergates-seams|holdword-seams|closing-seams|factor-seams|exclude-seams|phaseangle-seams|tile512-seams|energy-seams|precision-seams|mixed-seams|regional-seams|completepcm-seams|cueread-seams|cuelast-seams|cuefresh-seams|cuethin-seams|origin2-seams|origin4-seams|qagain-seams|qmiddle-seams|qfirst-seams|qfurther-seams|qright-seams|qdouble-seams|qgroup-seams|qstale-seams|qreach-seams|striplight-seams|harmonic-seams|bodyfill-seams|bodykeys-seams|bodytext-seams|bodyband-seams|bodydose-seams|short-seams|offsets-seams|ref[012]-seams) gpu=0;args=(phase3.score_seams "${job%-seams}");;
  ph-body640|ph-band640|ph-spatial640|ph-gapcode|ph-lift640|ph-lift768|ph-confirm512|ph-confirm640|ph-confirm768|ph-tile768|ph-gridalate|ph-gridaearly|ph-gridabare|ph-gridblate|ph-gridbearly|ph-gridbbare|ph-crossa4|ph-crossa2|ph-crossasplit|ph-crossb4|ph-crossb2|ph-crossbsplit|ph-portraitgate|ph-portraitshift|ph-tailgain|ph-solvergates|ph-holdword|ph-closing|ph-factor|ph-exclude|ph-phaseangle|ph-tile512|ph-energy|ph-precision|ph-mixed|ph-regional|ph-completepcm|ph-cueread|ph-cuelast|ph-cuefresh|ph-cuethin|ph-origin2|ph-origin4|ph-qagain|ph-qmiddle|ph-qfirst|ph-qfurther|ph-qright|ph-qdouble|ph-qgroup|ph-qstale|ph-qreach|ph-striplight|ph-harmonic|ph-bodyfill|ph-bodykeys|ph-bodytext|ph-bodyband|ph-raster4|ph-raster2|ph-rastersplit|ph-bodydose|ph-short|ph-offsets|ph-ref[012]) gpu=0;args=(phase4.studies timing "${job#ph-}");;
  iq-body640|iq-band640|iq-spatial640|iq-gapcode|iq-lift640|iq-lift768|iq-confirm512|iq-confirm640|iq-confirm768|iq-tile768|iq-gridalate|iq-gridaearly|iq-gridabare|iq-gridblate|iq-gridbearly|iq-gridbbare|iq-crossa4|iq-crossa2|iq-crossasplit|iq-crossb4|iq-crossb2|iq-crossbsplit|iq-portraitgate|iq-portraitshift|iq-tailgain|iq-solvergates|iq-holdword|iq-closing|iq-factor|iq-exclude|iq-phaseangle|iq-tile512|iq-energy|iq-precision|iq-mixed|iq-regional|iq-completepcm|iq-cueread|iq-cuelast|iq-cuefresh|iq-cuethin|iq-origin2|iq-origin4|iq-qagain|iq-qmiddle|iq-qfirst|iq-qfurther|iq-qright|iq-qdouble|iq-qgroup|iq-qstale|iq-qreach|iq-striplight|iq-harmonic|iq-bodyfill|iq-bodykeys|iq-bodytext|iq-bodyband|iq-raster4|iq-raster2|iq-rastersplit|iq-bodydose|iq-short|iq-offsets|iq-ref[012])
    gpu=0;args=(phase4.studies image "${job#iq-}")
    if ((!dry));then
      export CHERT_CPU_PY=${CHERT_IQA_PY:?Set the private CPU IQA interpreter}
      export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
      : "${CHERT_MUSIQ:?Set the approved MUSIQ path}"
    fi;;
  cutreturn|cutbrake|cutcode|cutsteady|cutprobe|cutclean|cutjump|cutmotion|cutlocal|cutpath|cutlate|cutnew|cutmid)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.cut_trial "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph)
    if [[ $job == cutreturn || $job == cutbrake ]];then
      args+=(--motion --spatial --code-anchor --solve-joins --trajectory)
      if [[ $job == cutreturn ]]; then args+=(onset);else args+=(sustained);fi
    fi
    if [[ $job == cutcode || $job == cutsteady ]]; then
      args+=(--motion --spatial --code-anchor --trajectory)
      if [[ $job == cutcode ]];then args+=(onset);else args+=(sustained);fi
    fi
    if [[ $job == cutmotion ]]; then args+=(--motion); fi
    if [[ $job == cutlocal ]]; then args+=(--motion --spatial); fi
    if [[ $job == cutnew || $job == cutmid ]]; then
      args+=(--confirm-motion --motion --spatial --trajectory)
      if [[ $job == cutnew ]];then args+=(onset);else args+=(sustained);fi
    fi
    if [[ $job == cutpath ]]; then args+=(--motion --spatial --trajectory onset); fi
    if [[ $job == cutlate ]]; then args+=(--motion --spatial --trajectory sustained); fi
    if [[ $job == cutprobe ]]; then args+=(--smoke); fi
    if [[ $job == cutclean ]]; then args+=(--plain); fi;;
  cutcodec) gpu=0; args=(phase4.cut_codec);;
  cutcodec-sc) gpu=0; args=(phase4.cut_score cutcodec);;
  cutreturn-sc|cutbrake-sc|cutcode-sc|cutsteady-sc|cutmotion-sc|cutlocal-sc|cutpath-sc|cutlate-sc|cutnew-sc|cutmid-sc) gpu=0; args=(phase4.cut_score "${job%-sc}");;
  planar|localpose) gpu=0; args=(phase4.path_trial render);;
  planarwire|pathwire) gpu=0; args=(phase4.path_trial encode);;
  planarwire-sc|pathwire-sc) gpu=0; args=(phase4.path_trial score);;
  pathflow) gpu=0; args=(phase4.axis_score);;
  cutjump-sc) gpu=0; args=(phase4.cut_score cutjump);;
  reserveturn-view|carryturn-view|carryother-view|clockturn-view|clockother-view) gpu=0; args=(phase4.clock_score "${job%-view}");;
  videostart) gpu=0; args=(phase4.video_check clockturn clockother);;
  clockguard)
    args=(phase4.clock_guard "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  reserveturn)
    args=("${reserve[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  backupcut)
    args=("${reserve[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  clockturn|carryturn)
    if [[ $job == carry* ]]; then clock+=(--carry); fi
    args=("${clock[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  clockother|carryother)
    if [[ $job == carry* ]]; then clock+=(--carry); fi
    args=("${clock[@]}" --traces math answer search --phases 18 2 10 26 6 14 22 30 --compare-pcm gridlow);;
  clockcut|carrycut)
    if [[ $job == carry* ]]; then clock+=(--carry); fi
    args=("${clock[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  stacked) args=("${stacked[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  stackedcut) args=("${stacked[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  retry) args=("${retry[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  retrycut) args=("${retry[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  reserveturn-sc|backupcut-sc|carryturn-sc|carryother-sc|carrycut-sc|clockturn-sc|clockother-sc|clockcut-sc|stacked-sc|stackedcut-sc|retry-sc|retrycut-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  tailturn)
    args=("${lane[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  tailcut)
    args=("${lane[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  tailturn-sc|tailcut-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  react)
    args=(phase4.reuse_probe --fused-rms --rotate --shared --group-rows --normalized-text
          --workspace --affine --pixels --reuse-history single --av-rows --freeze-text
          --cache-schedule --prepared-audio graph);;
  packed768)
    args=(phase3.ceiling --methods native balance trimmed --cases 0 1 --shifts 0 8 16 24 --seed 911
          --fused-rms --rotate --shared --group-rows --normalized-text --workspace --affine --pixels
          --reuse-history single --av-rows --freeze-text --cache-schedule --prepared-audio graph --rest-ms 1500 --period-ms 1280);;
  heapsweep|heapcut|heapcold|heapwarm)
    policy=stress
    labels=(joint7 heap7)
    if [[ $job == heapcold ]];then policy=fresh;labels=(joint7);fi
    if [[ $job == heapwarm ]];then policy=resident;labels=(heap7);fi
    args=(phase4.heap_trial --policy "$policy" --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues
          --cache-schedule --prepared-audio graph --methods "${labels[@]}" --movie)
    if [[ $job == heapcut ]];then
      args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265)
    else
      args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow)
    fi;;
  heapsweep-sc|heapcut-sc|heapcold-sc|heapwarm-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  voiceclock) gpu=0;args=(phase3.voice_clock);;
  flowmain|flowagain)
    source_job=quiet10
    if [[ $job == flowagain ]];then source_job=restseed;fi
    args=(phase4.trajectory "$source_job" --isolate "${fast[@]}" --cache-schedule --prepared-audio graph);;
  lineup) gpu=0;args=(phase4.lineup);;
  lineage2-sync|lineage4-sync|guardseed-sync|rollgate-sync) gpu=0;args=(phase4.long_sync "${job%-sync}");;
  open2|open4|open16) args=(phase4.boot "$job" "${fast[@]}" --cache-schedule --prepared-audio graph);;
  lineage2|lineage4) args=(phase4.lineage "$job");;
  switches|switches2)
    source_job=rollgate
    if [[ $job == switches2 ]]; then source_job=guardseed; fi
    args=(phase4.trajectory "$source_job" --switches "${fast[@]}" --cache-schedule --prepared-audio graph);;
  switches-sc|switches2-sc) gpu=0;args=(phase4.switch_read "${job%-sc}");;
  guardseed|rollgate|quiet10|restseed) args=(phase4.trajectory "$job" "${fast[@]}" --cache-schedule --prepared-audio graph);;
  transfer10) args=(phase4.trajectory "$job" "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  lineage2-sc|lineage4-sc|guardseed-sc|rollgate-sc|quiet10-sc|restseed-sc|transfer10-sc) gpu=0;args=(phase3.score_rollout "${job%-sc}");;
  lineage2-appearance|lineage4-appearance|guardseed-appearance|rollgate-appearance|quiet10-appearance|restseed-appearance|transfer10-appearance) gpu=0;args=(phase3.score_features "${job%-appearance}");;
  lineage2-view|lineage4-view|guardseed-view|rollgate-view|quiet10-view|restseed-view|transfer10-view) gpu=0;args=(phase4.trajectory_score review "${job%-view}");;
  iq-lineage2|iq-lineage4|iq-guardseed|iq-rollgate|iq-quiet10|iq-restseed|iq-transfer10)
    gpu=0;args=(phase4.trajectory_score score "${job#iq-}")
    if ((!dry));then
      export CHERT_CPU_PY=${CHERT_IQA_PY:?Set the private CPU IQA interpreter}
      export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
      : "${CHERT_MUSIQ:?Set the approved MUSIQ path}"
    fi;;
  dissect) args=("${stacked[@]}" --dissect --traces math --phases 0 4 8 12 --compare-pcm gridlow);;
  lifetime|registered|slabs|bounce)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    if [[ $job != lifetime ]]; then
      PYTORCH_CUDA_ALLOC_CONF+=,pinned_use_cuda_host_register:True,pinned_num_register_threads:8
    fi
    module=phase4.lifetime
    if [[ $job == slabs ]]; then module=phase4.slabs; fi
    if [[ $job == bounce ]]; then module=phase4.bounce_trial; fi
    args=("$module" "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  lookup)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.lookup_trial "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph);;
  speakturn|speakcut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.play_cue --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --cache-schedule
          --prepared-audio graph --methods joint7 exit7 upper7 --movie --keep-video)
    if [[ $job == speakturn ]];then
      args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow)
    else
      args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265)
    fi;;
  striplightspan) gpu=0; args=(phase4.span --isolate);;
  span) gpu=0; args=(phase4.span);;
  shoulderpath) gpu=0; args=(phase4.shoulder_path);;
  gridalate-torso|gridaearly-torso|gridabare-torso|gridblate-torso|gridbearly-torso|gridbbare-torso|crossa4-torso|crossa2-torso|crossasplit-torso|crossb4-torso|crossb2-torso|crossbsplit-torso|portraitgate-torso|portraitshift-torso) gpu=0; args=(phase4.torso "${job%-torso}");;
  speakturn-view) gpu=0; args=(phase4.play_cue_score);;
  scanturn|scancut|safeturn|safecut|stageturn|stagecut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.stage_pace --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues --cache-schedule
          --prepared-audio graph --methods joint7 pinned7 bounded7 --movie)
    if [[ $job == scan* ]];then args+=(--collection regular);fi
    if [[ $job == safe* ]];then args+=(--collection frozen);fi
    if [[ $job == *turn ]];then
      args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow)
    else
      args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265)
    fi;;
  lookupturn|lookupcut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.overlap_pages --lookup --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues --cache-schedule
          --prepared-audio graph --methods joint7 ahead7 sealed7 --movie)
    if [[ $job == lookupturn ]];then
      args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow)
    else
      args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265)
    fi;;
  speakturn-sc|speakcut-sc|scanturn-sc|scancut-sc|safeturn-sc|safecut-sc|stageturn-sc|stagecut-sc|lookupturn-sc|lookupcut-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  pageturn|pagecut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.overlap_pages --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues --cache-schedule
          --prepared-audio graph --methods joint7 demand7 ahead7 --movie)
    if [[ $job == pageturn ]];then
      args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow)
    else
      args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265)
    fi;;
  warmturn)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=("${opening[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  warmcut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=("${opening[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  reserve)
    args=("${shadow[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  reserve2)
    args=("${shadow[@]}" --traces math answer search --phases 18 2 10 26 6 14 22 30 --compare-pcm gridlow);;
  reservecut)
    args=("${shadow[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  idleturn|idleother|idlecut)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    args=(phase4.idle_clock --root "${CHERT_RUNS:-$repo/runs}" "${fast[@]}" --swap-cues --cache-schedule --prepared-audio graph --methods joint7 even7 calm7 --movie)
    case "$job" in
      idleturn) args+=(--traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
      idleother) args+=(--traces math answer search --phases 18 2 10 26 6 14 22 30 --compare-pcm gridlow);;
      idlecut) args+=(--traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
    esac;;
  admit)
    args=("${pace[@]}" --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  admitcut)
    args=("${pace[@]}" --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  mouthmap|releasecue)
    arms=(aboveCue outerCue halfCue)
    if [[ $job == releasecue ]]; then arms=(softMouth firmMouth easeLead easeRest);fi
    args=(phase3.bench --methods joint0 jointCue mouthCue "${arms[@]}"
          --cases 0 1 2 3 4 5 6 7 --shifts 4 13 20 29 --seed 12879 --seed-offset 86203
          "${fast[@]}" --natural-cues --rest-ms 425 --period-ms 1280 --keep-full);;
  pulseidle|pulseidle2)
    src=longface
    if [[ $job == pulseidle2 ]]; then src=marathon; fi
    args=(phase4.feedback --from-run "$src" "${shared[@]}" --arms balance nearRest pulse dwell taper period);;
  aimrest|aimrest2)
    src=longface
    if [[ $job == aimrest2 ]]; then src=marathon; fi
    args=(phase3.quiet_trial --from-run "$src" "${shared[@]}" --arms balance attendMiddle nearRest aboveRest faceRest outerRest);;
  paired512) args=(phase3.bench --methods native checkpoint exact joint --cases 0 1 2 3 4 5 6 7
    --shifts 0 8 16 24 --seed 20191 --seed-offset 30001 --fused-rms --rotate --shared
    --freeze-text --normalized-text --group-rows --workspace --affine --pixels --reuse-history single --av-rows --rest-ms 500
    --period-ms 1280 --cache-schedule --prepared-audio graph);;
  paged) args=(phase4.midpoints "${fast[@]}" --cache-schedule --prepared-audio graph --swap-cues);;
  opening) args=(phase4.first_call "${fast[@]}" --cache-schedule --prepared-audio graph --swap-cues);;
  pathcheck) gpu=0; args=(phase4.seams);;
  reserve-sc|reserve2-sc|reservecut-sc|idleturn-sc|idleother-sc|idlecut-sc|admit-sc|admitcut-sc|warmturn-sc|warmcut-sc|pageturn-sc|pagecut-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  mouthmap-sc|releasecue-sc) gpu=0; args=(phase1_score "${job%-sc}");;
  mouthmap-shape|releasecue-shape) gpu=0; args=(phase3.score_shape "${job%-shape}");;
  mouthmap-seams|releasecue-seams) gpu=0; args=(phase3.score_seams "${job%-seams}");;
  ph-mouthmap|ph-releasecue) gpu=0; args=(phase3.score_phonetic "${job#ph-}");;
  pulseidle-sc|pulseidle2-sc|aimrest-sc|aimrest2-sc) gpu=0; args=(phase3.score_rollout "${job%-sc}");;
  aimrest-appearance|aimrest2-appearance) gpu=0; args=(phase3.score_features "${job%-appearance}");;
  *) echo "Unknown job $job" >&2; exit 2;;
esac
if ((dry)); then printf '%q ' "${args[@]}"; echo; exit; fi
source "$p/replay/offline.sh"
