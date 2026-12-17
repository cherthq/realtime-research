#!/usr/bin/env bash
# Bounded, offline studies. One job per invocation, one new private directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
p="$PWD"
repo="$(cd ../.. && pwd)"
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
if [[ $# != 1 ]]; then echo "Usage: bash phase3/replay.sh [--dry-run] JOB" >&2; exit 2; fi
job="$1"
gpu=1
resolution=512x384
grid=(--cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24)
fast=(--fused-rms --rotate --freeze-text --normalized-text)
full=("${fast[@]}" --shared)
dynamic=(--fused-rms --rotate --shared)
long=(phase3.rollout --seed 5417 --blocks 36 --portraits call07 call02)
pace=(phase3.pace --root "${CHERT_RUNS:-$repo/runs}" --movie)
case "$job" in
  quarterproof) args=(phase3.guards --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters);;
  quarter) args=(phase3.bench --methods checkpoint exact graph match balance --cases 0 1 --shifts 0 8 16 24 --seed 911 --period-ms 1280 --rest-ms 1200 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters);;
  calibrate) args=(phase3.oracle --calibration);;
  calibrate2) args=(phase3.oracle --calibration --confirm);;
  polish-flow|field-flow|face-flow|track-flow) gpu=0; args=(phase3.score_flow "${job%-flow}");;
  bias) gpu=0; args=(phase3.score_registration --bias);;
  field) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance field subpixel --use-cues --rest-ms 1250 --retain-pairs --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  lightmap) gpu=0; args=(phase3.score_light field);;
  rest) args=(phase3.quiet_trial --from-run longface --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows);;
  lipsroi) gpu=0; args=(phase3.score_regions --lips);;
  lips) args=(phase3.bench --methods lip0 lipSoft lipFull lipPast lipAbove --cases 0 1 --shifts 0 8 16 24 --seed 8212 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 400 --period-ms 1280);;
  highcast-appearance|readv-appearance|view-appearance|steady-appearance|steady2-appearance|listener-appearance|listener2-appearance|polish-appearance|prior-appearance|feedback-appearance|linked-appearance|watch-appearance|watch2-appearance|depth-appearance|depth2-appearance|reprior-appearance|reprior2-appearance|tied-appearance|tied[2-5]-appearance|anchor-appearance|face-appearance|longface-appearance|marathon-appearance|track-appearance|rest-appearance|field-appearance) gpu=0; args=(phase3.score_features "${job%-appearance}");;
  frontend) args=(phase3.front_end);;
  selfcal) args=(phase3.oracle --startup);;
  selfcal2) args=(phase3.oracle --startup --confirm);;
  checkhold) args=(phase3.bench --methods hold0 hold4 --cases 0 1 2 3 4 5 6 7 --shifts 2 11 18 27 --seed 4207 --seed-offset 30001 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 400 --period-ms 1280);;
  voicehold) args=(phase3.bench --methods hold0 hold4 --cases 0 1 2 3 4 5 6 7 --shifts 2 11 18 27 --seed 4207 --seed-offset 30001 --fused-rms --rotate --cue-cache --natural-cues --normalized-text --shared --group-rows --rest-ms 400 --period-ms 1280);;
  color) gpu=0; args=(phase3.score_color);;
  readv) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance staticV pairV smoothV --use-cues --rest-ms 1750 --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  color2) gpu=0; args=(phase3.score_color --guarded);;
  highcast) args=(phase3.rollout --seed 170911 --blocks 240 --portraits call02 --arms balance cast5 --use-cues --rest-ms 1250 --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --retain-pairs --affine --workspace);;
  guardcast) gpu=0; args=(phase3.score_cast face);;
  castpair) gpu=0; args=(phase3.score_cast highcast);;
  view) args=(phase3.quiet_trial --from-run longface --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance project settle above);;
  wide5) resolution=640x480; args=(phase3.bench --methods native match trimmed balance trimtrack --cases 0 1 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --rest-ms 1100 --period-ms 1280 --group-rows --affine --workspace --pixels);;
  gridlow) args=("${pace[@]}" --fused-rms --rotate --shared --cue-cache --normalized-text --methods carry7 --traces math answer search --phases 16 0 8 24 4 12 20 28 --save-pcm --affine --workspace --group-rows);;
  gridhigh) resolution=640x480; args=("${pace[@]}" --fused-rms --rotate --shared --cue-cache --normalized-text --methods carry7 --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow --affine --workspace --group-rows);;
  overlap) args=(phase3.oracle --overlap);;
  overlap2) args=(phase3.oracle --overlap --confirm);;
  joint) gpu=0; args=(phase3.score_color --joint);;
  guide) gpu=0; args=(phase3.score_color --guided);;
  stack) args=(phase3.bench --methods native exact balance tracked joint --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 650 --period-ms 1280 --affine --workspace --pixels --keep-full);;
  checkplain) args=(phase3.guards --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels);;
  steady) args=(phase3.steady --portrait call02 --seed 791333 --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  steady2) args=(phase3.steady --portrait call07 --seed 791334 --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  packguard) args=(phase3.guards --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  steadypair) gpu=0; args=(phase3.score_steady);;
  pack) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached --methods stream7 carry7 joint7 tracked7 --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  packcut) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached --methods stream7 carry7 joint7 tracked7 --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  axis) args=(phase3.axis_probe);;
  quarterfast) args=(phase3.bench --methods exact match balance --cases 0 1 --shifts 0 8 16 24 --seed 911 --period-ms 1280 --rest-ms 1200 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters --pixels --reuse-history plain);;
  qproof) args=(phase3.guards --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters --pixels --reuse-history plain);;
  joined) args=(phase3.rapid --methods plain single --repeats 4 --pace);;
  listener) args=(phase3.quiet_trial --from-run longface --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance fixed gentle follow trigger);;
  listener2) args=(phase3.quiet_trial --from-run marathon --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance fixed gentle follow trigger);;
  layout) gpu=0; args=(phase3.score_regions --trajectory);;
  sinkpair) args=(phase3.sink_trial);;
  iq-filter|iq-check|iq-light|iq-sizes|iq-time|iq-scale|iq-motion|iq-long|iq-idle|iq-output) gpu=0; args=(phase3.score_iqa "${job#iq-}");;
  surface) gpu=0; args=(phase3.surface_probe);;
  surfaceval) gpu=0; args=(phase3.surface_validation);;
  refclock) gpu=0; args=(phase3.media_clock);;
  lipcue) args=(phase3.bench --methods lip0 lipSoft lipPast --cases 0 1 2 3 4 5 6 7 --shifts 2 11 18 27 --seed 4207 --seed-offset 30001 --fused-rms --rotate --cue-cache --natural-cues --normalized-text --shared --group-rows --rest-ms 400 --period-ms 1280);;
  draw) gpu=0; args=(phase3.surface_validation --preserve portrait);;
  drawval) gpu=0; args=(phase3.surface_validation --preserve video);;
  polish) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance fp32 shrink --use-cues --rest-ms 1250 --retain-pairs --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  polishpair) gpu=0; args=(phase3.score_light polish);;
  voicepair) gpu=0; args=(phase3.score_review voicehold --methods hold0 hold4);;
  dialog) args=(phase3.bench --methods cue0 cueSoft cueFull cueBefore --cases 0 1 2 3 4 5 6 7 --shifts 2 11 18 27 --seed 4207 --seed-offset 30001 --fused-rms --rotate --cue-cache --natural-cues --normalized-text --shared --group-rows --rest-ms 400 --period-ms 1280);;
  ph-reference|ph-final|ph-voicehold|ph-offset|ph-wide6|ph-ceiling|ph-stack|ph-lipcue|ph-dialog|ph-recheck|ph-sinkpair) gpu=0; args=(phase3.score_phonetic "${job#ph-}");;
  profilep) args=(phase3.profile_gpu --calibrate --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  avtest) args=(phase3.rapid --methods affine avrows --repeats 4 --pace);;
  prior) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance repeatZ meanZ --use-cues --rest-ms 650 --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  cachets) args=(phase3.rapid --methods affine schedule --repeats 4 --pace);;
  wide6) resolution=640x480; args=(phase3.bench --methods native balance joint --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --rest-ms 950 --period-ms 1280 --group-rows --affine --workspace --pixels);;
  ceiling) args=(phase3.ceiling --methods native balance trimmed --cases 0 1 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --rest-ms 1500 --period-ms 1280 --group-rows --affine --workspace --pixels);;
  steer) gpu=0; args=(phase3.score_direction);;
  steerclean) gpu=0; args=(phase3.score_direction --clean);;
  steercheck) gpu=0; args=(phase3.score_direction --clean --unseen);;
  texture) args=(phase3.bench --methods balance cubic5 mixed5 tempo5 strength5 --cases 0 1 --shifts 0 8 16 24 --keep-full --seed 2716 --seed-offset 50001 --fused-rms --rotate --freeze-text --normalized-text --shared --rest-ms 400 --period-ms 1280 --group-rows);;
  texturecodec) gpu=0; args=(phase3.display_codec texture);;
  seqprobe) gpu=0; args=(phase3.sequence_probe);;
  chan) args=(phase3.rapid --methods affine channel --repeats 4 --pace);;
  feedback) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance encoded predicted reverse --use-cues --rest-ms 1150 --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  stitch) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached --methods stream7 carry7 stitch7 --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  stitchcut) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached --methods stream7 carry7 stitch7 --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  dual) args=(phase3.oracle --conditional);;
  dual2) args=(phase3.oracle --conditional --confirm);;
  rate) gpu=0; args=(phase3.score_wire);;
  wire) gpu=0; args=(phase3.score_wire --test);;
  profilebase) args=(phase3.profile_gpu --calibrate --fused-rms --rotate --shared --cue-cache --normalized-text);;
  repeat) args=(phase3.bench --methods native checkpoint exact balance joint --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 23831 --seed-offset 30001 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 425 --period-ms 1280 --affine --workspace --pixels --keep-full);;
  stackpair) gpu=0; args=(phase3.score_review stack --methods exact joint);;
  preview) args=(phase3.preview --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels);;
  depth) args=(phase3.quiet_trial --from-run longface --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance attendMiddle midLower midUpper midEarly midLate);;
  depth2) args=(phase3.quiet_trial --from-run marathon --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance attendMiddle midLower midUpper midEarly midLate);;
  watch) args=(phase3.quiet_trial --from-run longface --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance attendAll attendFirst attendMiddle attendLast);;
  watch2) args=(phase3.quiet_trial --from-run marathon --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --arms balance attendAll attendFirst attendMiddle attendLast);;
  cycle) args=(phase3.preview --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels --cycle);;
  tied|tied[2-5]) args=(phase3.axis_rollout --combine "$job" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  tied-color|tied[2-5]-color) gpu=0; args=(phase3.score_color --response "${job%-color}");;
  reprior) args=(phase3.axis_rollout --from-run longface --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  reprior2) args=(phase3.axis_rollout --from-run marathon --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --reuse-history plain --affine --pixels --swap-cues --prepared-audio cached);;
  reprior-color) gpu=0; args=(phase3.score_color --response reprior);;
  reprior2-color) gpu=0; args=(phase3.score_color --response reprior2);;
  qdproof) args=(phase3.guards --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters --pixels --reuse-history plain --draft);;
  qfill) args=(phase3.bench --methods balance qLast qMix qDraft --cases 0 1 --shifts 0 8 16 24 --seed 911 --period-ms 1280 --rest-ms 1200 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --affine --workspace --quarters --pixels --reuse-history plain);;
  cyclewide) resolution=640x480; args=(phase3.preview --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels --cycle);;
  bare) args=(phase3.bench --methods joint --cases 0 1 2 3 4 5 6 7 --shifts 4 13 20 29 --seed 12879 --seed-offset 86203 --fused-rms --rotate --cue-cache --natural-cues --normalized-text --shared --group-rows --affine --workspace --pixels --rest-ms 425 --period-ms 1280);;
  recheck) args=(phase3.bench --methods joint0 jointCue --cases 0 1 2 3 4 5 6 7 --shifts 4 13 20 29 --seed 12879 --seed-offset 86203 --fused-rms --rotate --cue-cache --natural-cues --normalized-text --shared --group-rows --affine --workspace --pixels --rest-ms 425 --period-ms 1280 --av-rows --reuse-history single --keep-full);;
  gallery-sync) gpu=0; args=(phase3.score_gallery sync);;
  gallery-detail) gpu=0; args=(phase3.score_gallery detail);;
  lastguard) args=(phase3.guards --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels --swap-cues --reuse-history single --av-rows --cache-schedule --prepared-audio graph);;
  packed512) args=(phase3.bench --methods native exact joint --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 650 --period-ms 1280 --affine --workspace --pixels --reuse-history single --av-rows --cache-schedule --prepared-audio graph);;
  packed640) resolution=640x480; args=(phase3.bench --methods native checkpoint exact joint --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --rest-ms 950 --period-ms 1600 --group-rows --affine --workspace --pixels --reuse-history single --av-rows --cache-schedule --prepared-audio graph);;
  isolate) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels --swap-cues --reuse-history single --av-rows --cache-schedule --prepared-audio graph --methods stream7 source7 exact7 joint7 --traces math answer search --phases 16 0 8 24 4 12 20 28 --compare-pcm gridlow);;
  isolatecut) args=("${pace[@]}" --fused-rms --rotate --shared --group-rows --cue-cache --normalized-text --workspace --affine --pixels --swap-cues --reuse-history single --av-rows --cache-schedule --prepared-audio graph --methods stream7 source7 exact7 joint7 --traces answer --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  outputrate) gpu=0; args=(phase3.score_output);;
  adjusted) gpu=0; args=(phase3.score_output --study adjust);;
  photocheck) gpu=0; args=(phase3.score_output --study portraits);;
  inactive) args=(phase3.rapid --methods affine inactive --repeats 4 --pace);;
  linked) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10 --arms balance encoded predicted reverse --use-cues --rest-ms 1150 --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine --share-reference);;
  bounded) args=(phase3.bench --methods native joint bounded5 --cases 0 1 2 3 4 5 6 7 --shifts 0 8 16 24 --seed 911 --fused-rms --rotate --freeze-text --normalized-text --shared --group-rows --rest-ms 650 --period-ms 1280 --affine --workspace --pixels --reuse-history single --av-rows --cache-schedule --prepared-audio graph);;
  outputverify) gpu=0; args=(phase3.score_output --study gpu);;
  reference) args=(phase3.oracle);;
  reference2) args=(phase3.oracle --confirm);;
  edges) args=(phase3.oracle --edges);;
  edges2) args=(phase3.oracle --edges --confirm);;
  swap) args=(phase3.rapid --methods staged swap --pace --group-rows);;
  track) args=(phase3.rollout --seed 448712 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10
                --arms balance tracked --use-cues --rest-ms 1250 --retain-pairs
                --fused-rms --rotate --shared --cue-cache --normalized-text --group-rows --affine);;
  trackpair) gpu=0; args=(phase3.score_light track);;
  select) args=(phase3.rapid --methods groups plain mixed --pace);;
  hold) args=(phase3.bench --methods hold0 hold2 hold4 hold6 --cases 0 1
             --shifts 0 2 4 7 16 18 20 23 --seed 5831 "${full[@]}" --group-rows
             --rest-ms 400 --period-ms 1280);;
  offset) args=(phase3.bench --methods align0 plus2 plus4 --cases 0 1 2 3 4 5 6 7
               --shifts 2 11 18 27 --seed 4207 --seed-offset 30001
               "${full[@]}" --group-rows --rest-ms 400 --period-ms 1280);;
  calm) args=(phase3.bench --restart-only --methods listen7 calmAll calmEarly calmMid calmLate
             --shifts 2 16 24 30 --cases 0 1 "${dynamic[@]}" --group-rows --cue-cache --normalized-text
             --rest-ms 400 --period-ms 1280);;
  sinkprobe) args=(phase3.sinkprobe);;
  probe) args=(phase3.probe);;
  first) args=(phase3.bench);;
  graph) args=(phase3.bench --methods native checkpoint trim graph --shifts 0);;
  curve) args=(phase3.bench --methods graph weak match quick long);;
  focus) args=(phase3.bench --methods neutral middle late wide);;
  local) args=(phase3.bench --fused-rms --freeze-text --cases 0 1 --shifts 0 4 8 12 16 20 24 28 --methods local0 local past localfull);;
  matrix) args=(phase3.bench --methods native checkpoint graph match long "${grid[@]}");;
  sweep) args=(phase3.sweep --fused-rms "${grid[@]}");;
  rapid) args=(phase3.rapid --methods graph text fuse together);;
  rapid2) args=(phase3.rapid --methods together fold rotary all);;
  rapid3) args=(phase3.rapid --methods all shared);;
  rapid4) args=(phase3.rapid --methods shared groups --pace);;
  pixels) args=(phase3.rapid --methods groups pixels --pace);;
  affine) args=(phase3.rapid --methods groups affine --pace);;
  scratch) args=(phase3.rapid --methods groups scratch --pace);;
  checkscratch) args=(phase3.guards "${dynamic[@]}" --group-rows --cue-cache --normalized-text --workspace);;
  intra) args=(phase3.rapid --methods groups within --pace);;
  switch) args=(phase3.rapid --methods dynamic staged --pace);;
  checkcue) args=(phase3.guards "${dynamic[@]}" --cue-cache --normalized-text);;
  align) args=(phase3.bench --methods align0 plus2 minus2 plus4 minus4 --cases 0 1 --shifts 0 8 16 24
              --seed 8212 "${full[@]}" --group-rows --rest-ms 400 --period-ms 1280);;
  panel) args=(phase3.bench --methods native match balance cubic5 mixed5 --cases 0 1 --shifts 0 8 16 24
              --keep-full --seed 2172 "${full[@]}" --rest-ms 400 --period-ms 1280 --group-rows);;
  refine) args=(phase3.bench --methods balance cubic5 mixed5 tempo5 --cases 0 1 --shifts 0 8 16 24
              --keep-full --seed 2173 --seed-offset 30001 "${full[@]}" --rest-ms 400 --period-ms 1280 --group-rows);;
  normproof) args=(phase3.rms);;
  profilex) args=(phase3.profile_gpu "${fast[@]}");;
  guardx) args=(phase3.guards "${fast[@]}");;
  checkfinal) args=(phase3.guards "${full[@]}");;
  halo) args=(phase3.decode_lab --halo);;
  decode2) args=(phase3.decode_lab);;
  rollscreen) args=("${long[@]}" --arms match soft firm --fused-rms);;
  cue) args=("${long[@]}" --arms match guarded cue --fused-rms);;
  tone) args=("${long[@]}" --arms match center strong balance "${fast[@]}");;
  confirm) args=(phase3.rollout --seed 6421 --blocks 36 --portraits call08 call10 call07 call02
                  --arms cue balance strong still --use-cues --rest-ms 1600 --retain-pairs "${dynamic[@]}");;
  regions) gpu=0; args=(phase3.score_regions);;
  face) args=(phase3.rollout --seed 12821 --blocks 24 --portraits call06 call03 call09 call04 call07 call02 call08 call10
              --arms cue balance portrait --use-cues --rest-ms 1250 --retain-pairs
              "${dynamic[@]}" --cue-cache --normalized-text --group-rows);;
  anchor) args=(phase3.rollout --seed 15472 --blocks 24 --portraits call08 call10
                --arms balance near away --use-cues --rest-ms 1250
                "${dynamic[@]}" --cue-cache --normalized-text --group-rows);;
  facepair) gpu=0; args=(phase3.score_light face);;
  register) gpu=0; args=(phase3.score_registration);;
  marathon|longface)
      who=call07; seed=170910
      if [[ $job == longface ]]; then who=call02; seed=170911; fi
      args=(phase3.rollout --seed "$seed" --blocks 240 --portraits "$who"
            --arms cue balance portrait --use-cues --rest-ms 1250
            "${dynamic[@]}" --cue-cache --normalized-text --group-rows);;
  wide4) resolution=640x480
         args=(phase3.bench --methods native match trimmed --cases 0 1 --shifts 0 8 16 24
               --seed 911 "${full[@]}" --rest-ms 1100 --period-ms 1280 --group-rows);;
  wide3) resolution=640x480
         args=(phase3.bench --methods native match --cases 0 1 --shifts 0 8 16 24
               --seed 911 "${full[@]}" --rest-ms 1100 --period-ms 1280);;
  lead) args=(phase3.bench --restart-only --methods listen7 listen4 listen2 listen0
              --shifts 30 0 2 4 14 16 18 20 8 24 --cases 0 1 "${dynamic[@]}" --rest-ms 300 --period-ms 1280);;
  final) args=(phase3.bench --methods native checkpoint exact match band balance
               "${grid[@]}" --keep-full --seed 911 "${full[@]}" --rest-ms 200 --period-ms 1280);;
  play4) args=("${pace[@]}" "${full[@]}" --methods stream7 smooth7 paired7 smoothpair7
               --traces math answer --phases 16 0 8 24 4 12 20 28);;
  playcut) args=("${pace[@]}" "${full[@]}" --methods stream7 smooth7 --traces answer
                 --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  wideplay) resolution=640x480
            args=("${pace[@]}" "${dynamic[@]}" --cue-cache --normalized-text
                  --methods carry7 --traces math answer search --phases 16 0 8 24);;
  talk) args=("${pace[@]}" "${dynamic[@]}" --cue-cache --normalized-text
              --methods stream7 cue7 natural7 balance7 carry7 --traces math answer search --phases 16 0 8 24);;
  recent) args=("${pace[@]}" "${dynamic[@]}" --cue-cache --normalized-text
                --methods stream7 carry7 recent7 --traces math answer search --phases 12 20 4 28);;
  recentcut) args=("${pace[@]}" "${dynamic[@]}" --cue-cache --normalized-text
                   --methods stream7 carry7 recent7 --traces answer --phases 16 0 24 8 20 26 30 14
                   --cut-ms 347 35 185 500 635 80 1015 1265);;
  talkcut) args=("${pace[@]}" "${dynamic[@]}" --cue-cache --normalized-text
                 --methods stream7 balance7 carry7 --traces answer
                 --phases 16 0 24 8 20 26 30 14 --cut-ms 347 35 185 500 635 80 1015 1265);;
  fitcheck) gpu=0; args=(phase3.score_detail wide3);;
  fitverify) gpu=0; args=(phase3.score_detail wide3 --confirm);;
  fittime) gpu=0; args=(phase3.score_detail wide3 --confirm --temporal);;
  fittime2) gpu=0; args=(phase3.score_detail wide3 --confirm --temporal --followup);;
  fitnoise) gpu=0; args=(phase3.score_detail wide3 --confirm --stability);;
  cadence) gpu=0; args=(phase3.cadence final);;
  panelcodec) gpu=0; args=(phase3.display_codec panel);;
  headcodec) gpu=0; args=(phase3.display_codec refine);;
  panelpair) gpu=0; args=(phase3.score_review refine --methods cubic5 tempo5);;
  delivery) gpu=0; args=(phase3.delivery final);;
  checkhold-shape|voicehold-shape|stack-shape|quarterfast-shape|sinkpair-shape|lipcue-shape|dialog-shape|repeat-shape|qfill-shape|recheck-shape|lips-shape|quarter-shape|wide6-shape|ceiling-shape|wide5-shape|wide4-shape|bounded-shape|texture-shape|refine-shape|final-shape|align-shape|offset-shape|hold-shape|calm-shape) gpu=0; args=(phase3.score_shape "${job%-shape}");;
  checkhold-sc|voicehold-sc|stack-sc|quarterfast-sc|sinkpair-sc|lipcue-sc|dialog-sc|repeat-sc|qfill-sc|recheck-sc|lips-sc|quarter-sc|hold-sc|offset-sc|calm-sc|align-sc|curve-sc|focus-sc|local-sc|matrix-sc|sweep-sc|lead-sc|final-sc)
      gpu=0; args=(phase1_score "${job%-sc}");;
  checkhold-seams|voicehold-seams|stack-seams|quarterfast-seams|sinkpair-seams|lipcue-seams|dialog-seams|repeat-seams|qfill-seams|recheck-seams|lips-seams|quarter-seams|hold-seams|offset-seams|calm-seams|align-seams|curve-seams|focus-seams|local-seams|matrix-seams|sweep-seams|lead-seams|final-seams)
      gpu=0; args=(phase3.score_seams "${job%-seams}");;
  highcast-sc|readv-sc|view-sc|steady-sc|steady2-sc|listener-sc|listener2-sc|polish-sc|prior-sc|feedback-sc|linked-sc|watch-sc|watch2-sc|depth-sc|depth2-sc|reprior-sc|reprior2-sc|tied-sc|tied[2-5]-sc|field-sc|rest-sc|track-sc|anchor-sc|cue-sc|rollscreen-sc|tone-sc|confirm-sc|face-sc|marathon-sc|longface-sc) gpu=0; args=(phase3.score_rollout "${job%-sc}");;
  isolate-sc|isolatecut-sc|pack-sc|packcut-sc|stitch-sc|stitchcut-sc|gridlow-sc|gridhigh-sc|wideplay-sc|recent-sc|recentcut-sc|play4-sc|playcut-sc|talk-sc|talkcut-sc) gpu=0; args=(phase2.score_movies "${job%-sc}");;
  diff1) gpu=0; args=(phase3.score_diff first);;
  lightpair) gpu=0; args=(phase3.score_light confirm);;
  finalpair) gpu=0; args=(phase3.score_review final --methods checkpoint balance);;
  compare) gpu=0; args=(phase3.score_review matrix);;
  detailpair) gpu=0; args=(phase3.score_scale matrix wide3);;
  *) echo "Unknown job $job" >&2; exit 2;;
esac
if ((dry)); then printf '%q ' "${args[@]}"; echo; exit; fi
source "$p/replay/offline.sh"
