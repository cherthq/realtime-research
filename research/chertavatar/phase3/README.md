# Reproduce the renderer study

The [decision record](../PHASE3.md) covers the quality trade-offs and the limits of the timings. This directory runs offline with the existing sampler. It never launches the demo, trains a new checkpoint, calls a voice API or downloads media.

## Inspect the results on a CPU

Start in `research/chertavatar` in the [analysis environment](../phase2/README.md#1-check-the-numbers-without-recordings-or-a-gpu). Only NumPy and pandas are required for the numeric tables. Torch-specific unit tests are skipped when PyTorch is absent.

```sh
python -m phase3.evidence
python -m phase3.report
python -m unittest test_phase3
```

The numeric release omits portraits, raw activations, embeddings, waveforms, video, transcripts and private paths. Recalculating the tables cannot independently verify the input files. To score raw video again, use the private run below.

## Render a WAV without the research recordings

For a local A/B, use the [host setup below](#run-one-study). The only assets needed under `CHERT_ASSETS` are the pinned model files and sampler. Supply your own short WAV. This path never contacts a voice service. It requires FFmpeg, ffprobe and the CPU environment for the initial portrait coordinates.

```sh
export CHERT_PREVIEW_WAV=/absolute/path/to/voice.wav
export CHERT_PREVIEW_PORTRAIT=call07
bash phase3/replay.sh regions
bash phase3/replay.sh preview
```

Use mono, 16-bit PCM at 48 kHz, 0.25 to 16 seconds long. Choose one of `call02`, `call03`, `call04`, `call06`, `call07`, `call08`, `call09` or `call10`. Skip the regions job if it has already run for these assets in the same output directory. The model starts with silent warm-up, then renders the complete utterance between at least 640 ms of quiet on each side. The [preview](preview.py) runs the previous checkpoint, full accelerated decoder and combined lighting path with automatic cues. It compares the first two before compression and checks the shared terminal state in all three.

Open `preview/comparison.mp4` for the previous and combined versions side by side, or `preview/combined.mp4` for the single 4:3 output. Both files include your audio. Keep this directory private. Treat this as a rendering check. It does not exercise voice generation, a playback queue or a phone.

### Check all eight portraits

With the same environment and the same WAV, run

```sh
bash phase3/replay.sh cycle
bash phase3/replay.sh cyclewide
python -m phase3.review "$CHERT_OUTPUT" --gallery
```

Open `gallery/index.html`. Choose a portrait and either 512 × 384 or 640 × 480. Both sides of each comparison share a video track, which keeps them together during scrubbing. Compare the two sides **at the same resolution**. Changing the grid changes the noise geometry and sometimes the pose.

For each size, one graph visits all eight portraits and returns to the first. Each session starts with a fresh warm-up and lighting estimate. Every accelerated full decode must equal its checkpoint. The first and last sessions must reproduce each other byte for byte. The 512 run also retains private RGB arrays in `cycle` for the output-layer checks. Keep them with the movies until `photocheck` finishes. Each raw stream uses about 15 MB per second. A mismatch stops the test. Inspect `cycle/complete.json` and `cyclewide/complete.json` for brightness steps, spatial gradients and per-window times. These are short, ordered checks. Use the randomized benchmarks below for performance claims.

Two optional CPU checks use the encoded movies and verify their presentation timestamps.

* With the SyncNet environment below, run `bash phase3/replay.sh gallery-sync`. It holds the last visible picture on absent ticks, checks all audio tracks agree, and measures lip offsets with ±120 ms controls. Use a few seconds of continuous speech to get enough voiced windows.
* With the MUSIQ environment, run `bash phase3/replay.sh gallery-detail`. It scores eight time points per avatar and method at both display sizes.

Each command writes `decoded.jsonl` under its job directory. The files produced with your own WAV stay outside the fixed numerical release.

## Reproduce one comparison

Use the commands below from `research/chertavatar`. You can skip the full sweep if you only want the paired 512 × 384 renderer comparison. In the prepared environment, start with a private, empty `CHERT_OUTPUT` and the paths in the next section. The shell jobs refuse to overwrite results.

```sh
set -e
for job in final final-sc final-seams finalpair; do
    bash phase3/replay.sh "$job"
done
python -m phase3.review "$CHERT_OUTPUT"
```

The final command writes `review/index.html` under the output directory. The left side shows the prior interruptible checkpoint. The right uses the corrected decoder and the same motion latents. The review shows eight matched excerpts. The numeric run tests all 32 clip positions. Keep `finalpair` next to `review` when copying the page between private devices. None of these commands changes the live worker.

For the combined renderer, run `stack`, `stack-sc`, `stack-seams`, `stack-shape` and `stackpair`, then `python -m phase3.review "$CHERT_OUTPUT" --combined`. Its control is the accelerated full decoder. Check its exact RGB matches to `final` before comparing the two review pages. Use `repeat` and its three scorers to repeat the test with different diffusion noise and the unmodified checkpoint in the same run.

### Check the cumulative optimizations

Run `lastguard` followed by `packed512` and `packed640` to test the final combination of history, modulation, audio, schedule and decoder shortcuts. These commands enable options in the private test process only. The first command exercises branch replacement and prompt changes. `packed512` compares to `final` and `stack`, `packed640` to the checkpoint in the same run and `wide6`. To measure timings without input conversations, use `preview` with a local WAV as above. Its timed loop is a smoke test with a smaller set of optimizations.

For the recorded-call test, run `isolate` and `isolatecut` after `gridlow`. Run `isolate-sc` and `isolatecut-sc` for the movie timings. In [runtime.py](runtime.py), `source7` builds the original checkpoint, `exact7` keeps the full decoder with acceleration, and `joint7` also changes the decoder and lighting. These three use the same cue switches and H.264 encoder. `stream7` is the earlier fixed speaking prompt for comparison with previous studies. Dropping the driver discards all process-local optimizations. The production worker does not load this package.

## Run one study

Use the [Phase 2 host and asset layout](../phase2/README.md#2-run-on-an-idle-research-h100). The GPU experiment uses an idle H100 80 GB, Python 3.11, PyTorch 2.7.1+cu128, a matching CUDA compiler, BF16, the pinned upstream checkout and the exact private two-step `sampler.pt`. The loader in [fixed.py](../replay/fixed.py) verifies the checkpoints. The CUDA code builds in a private temporary directory. It requires SM90. Running the playback jobs also requires the voice-agent imports, FFmpeg and ffprobe. Use the same PyAV version as the encoder for `delivery`.

```sh
export CHERT_ASSETS=/absolute/path/to/assets
export CHERT_RUNS=/absolute/path/to/saved/runs
export CHERT_GPU_PY=/absolute/path/to/avatar-env/bin/python
export CHERT_CPU_PY=/absolute/path/to/scoring-env/bin/python
export CHERT_OUTPUT="$(mktemp -d)"
bash phase3/replay.sh --dry-run final
bash phase3/replay.sh normproof
```

Optionally set `CHERT_EXTRA_PACKAGES` to the Python 3.11 site-packages directory for the call stack. The launcher places the renderer environment first. Set `CHERT_CODEC_PY` only if the codec environment is separate.

Every job needs an unused name under `CHERT_OUTPUT`. The runner refuses a busy GPU and uses a single-worker lock. It limits each job to 1,600 seconds. A zero exit and a completion record are required. A partial JSONL file is never a completed study. Keep this directory private and allow room for raw frame arrays in addition to the checkpoints.

The speed panels including `final`, `wide3`, `wide4`, `wide5`, `stack`, `repeat`, `panel`, `refine`, `texture` and `lead` run both halves of each 32-frame pair back-to-back. A minimum interval of 1.28 seconds separates the *starts* of consecutive pairs to model one stream. The explicit rests occur outside every timed render. Inspect `thermal_us` for software and hardware slowdown deltas. A nonzero delta fails these panels even if the instantaneous sample was cool. This protocol tests per-window deadlines at the requested cadence, without estimating the number of concurrent calls.

## Replay the evidence

The appearance scores use the [DINOv2-S/14 model](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). Stage its two files in a private directory once before the offline run. The scorer verifies both hashes, loads safetensors locally, and uses PyTorch 2.7.1 and Transformers 4.57.1 on CPU. No clip or embedding is sent to the model host.

```sh
export CHERT_DINO=/absolute/path/to/dinov2-small
mkdir -p "$CHERT_DINO"
revision=ed25f3a31f01632728cabb09d1542f84ab7b0056
for file in config.json model.safetensors; do
  curl -fL "https://huggingface.co/facebook/dinov2-small/resolve/$revision/$file" -o "$CHERT_DINO/$file"
done
```

`refclock` requires ffmpeg and ffprobe on the CPU host. It checks the reference frame timestamps against the measured PCM clock. Regenerate all shape files if starting from an older frame-index run. The restart panels need the four original audio and reference-video pairs. `rollscreen`, `cue`, `tone` and `confirm` need the pinned `drift.pcm`. The VM jobs need the saved provider captures and receipt logs. An arbitrary recording changes the experiment. The first two extra portraits are `call08` and `call10`. The check on new identities adds `call03`, `call04`, `call06` and `call09` from the demo directory. Run `regions` before the local lighting jobs. Run `sinkprobe` before `anchor`. A zero selected band count means that no phase intervention qualifies. `rest` repeats the first 124 blocks of `longface` and checks samples against the original before measuring the quiet intervention. `field` repeats the control trajectory of `track`. No new training data is used.

```sh
set -eu
run() { bash phase3/replay.sh "$1"; }
run regions
for job in profilebase profilep refclock probe sinkprobe lipsroi frontend first diff1 guardx checkfinal checkcue rapid rapid2 rapid3 rapid4 switch intra affine pixels select joined avtest cachets chan inactive swap checkscratch scratch checkplain packguard lastguard quarterproof qproof qdproof decode2 halo axis; do
  run "$job"
done
run bare
run packed512
run packed640
run bounded
run bounded-shape
for job in focus local matrix sweep lead final align offset hold checkhold voicehold calm lips lipcue dialog recheck quarter quarterfast qfill stack repeat sinkpair; do
  run "$job"
  run "$job-sc"
  run "$job-seams"
done
for job in rollscreen cue tone confirm face marathon longface anchor track rest view listener listener2 watch watch2 depth depth2 field polish readv prior feedback linked highcast reprior reprior2 tied tied2 tied3 tied4 tied5 steady steady2; do
  run "$job"
  run "$job-sc"
done
for job in reprior-color reprior2-color tied-color tied2-color tied3-color tied4-color tied5-color layout steer steerclean steercheck reference reference2 edges edges2 calibrate calibrate2 selfcal selfcal2 overlap overlap2 dual dual2 wide3 wide4 wide5 wide6 ceiling finalpair stackpair voicepair detailpair lightpair facepair trackpair lightmap polishpair face-flow track-flow field-flow polish-flow register bias color color2 joint guide guardcast castpair steadypair delivery cadence \
           fitcheck fitverify fitnoise fittime fittime2 panel panelcodec refine headcodec panelpair texture texturecodec; do
  run "$job"
done
for job in align offset hold checkhold voicehold calm lips lipcue dialog recheck quarter quarterfast qfill sinkpair final stack repeat wide4 wide5 wide6 ceiling refine texture; do
  run "$job-shape"
done
for job in anchor face longface marathon track rest view listener listener2 watch watch2 depth depth2 field polish readv prior feedback linked highcast reprior reprior2 tied tied2 tied3 tied4 tied5 steady steady2; do
  run "$job-appearance"
done
for job in play4 playcut talk talkcut recent recentcut gridlow gridhigh pack packcut stitch stitchcut isolate isolatecut; do
  run "$job"
  run "$job-sc"
done
```

`steer`, `steerclean` and `steercheck` are the CPU comparisons of orientation-adaptive 5:4 display filters against the single-filter control. It needs OpenCV, Pillow, NumPy and PyTorch, with no access to a GPU. Point `CHERT_TORCH_PACKAGES` at the CPU-compatible PyTorch installation if it lives outside the scoring environment.

`wide6` repeats the native 640 × 480 comparison on all eight portrait/audio pairs. `ceiling` changes the grid **only** in an isolated offline interpreter, as in Phase 1. It uses 768 × 576 internally and rescales to the common scoring dimensions. Do not add it to the service allowlist. `prior` is a paired test of whether a decoder output becomes more consistent when the diffusion sampler shares part of the quiet warm-up noise. The original control must reproduce all 192 blocks of `track`.

`dialog` requires the original `voicehold` check for its paired control. It alternates the cached visual text cue at 320 ms positions within the 640 ms packet. `voicepair` uses the `voicehold` results and measured timestamps. The audio track is unchanged.

`bare` is the independent `joint` control with automatic prompt changes. `recheck` combines single-allocation history reuse, cross-modal gate reuse and an optional 320 ms visual cue. Both use the same four new offsets and a seed increment of 86,203. The zero-gain branch must reproduce `bare`, including all RGB pixels. Use `ph-recheck` for the separate speech offset test.

`tied` tests the same two trajectories as the original `reprior` control and local correction. It reuses the tint field already computed for the image. `tied2` through `tied5` use different noise on the four portraits held back from the color fit. Keep the original `axis`, `regions`, `longface` and `reprior` outputs. Each job writes a private `comparison.mp4` showing the last 12.8 seconds, with the standard combined lighting on the left and the same output treatment plus history feedback on the right. The soundtrack repeats the private drift test audio.

The `inactive` trial first checks the loaded projection and gate for nonzero parameters. `feedback` is a negative control with unchanged outputs on this checkpoint. `linked` applies the same reference adjustments through the learned noisy-video projection instead. `bounded` tests the combined 512 sampler and optional 640-wide output. It needs the original portrait stills and the `regions` result. The original native 640 model is run separately.

The `sinkpair` diagnostic compares freezing the first 32-tick reference per session against rebuilding it in every first solver pass. It uses a single fixed speaking cue, a separate bank for each input, a shared working bank and paired measurements with the same audio. The two branches use the complete silent warm-up or the isolated reference. Each must preserve the input state and pass the identical-silence check before using the ordinary restarts.

After `field` finishes, run the offline still-image calibration on a CPU using the renderer packages. It loads only the video encoder and decoder. Its third target is a nine-tick excerpt from the unchanged trajectory. `surfaceval` uses the same four private video fixtures, reserving only their first frame for calibration. `draw` and `drawval` repeat the matching reconstructions with an edge constraint. `polish` measures performance during generation. The control uses the stock RGB conversion, `fp32` changes only the conversion precision and `shrink` also applies the fitted layer. The resulting per-portrait maps and features are never exported.

```sh
CHERT_CPU_PY="$CHERT_GPU_PY" bash phase3/replay.sh surface
CHERT_CPU_PY="$CHERT_GPU_PY" bash phase3/replay.sh surfaceval
CHERT_CPU_PY="$CHERT_GPU_PY" bash phase3/replay.sh seqprobe
CHERT_CPU_PY="$CHERT_GPU_PY" bash phase3/replay.sh draw
CHERT_CPU_PY="$CHERT_GPU_PY" bash phase3/replay.sh drawval
```

The `listener` and `listener2` jobs start a local CPU landmark helper from `CHERT_CPU_PY`. Use an absolute path and export it before running the GPU job. The helper sees one quiet frame over a private pipe after six consecutive 16-tick windows. The observed point is discarded as soon as audio arrives. No new recording is required.

The `steady` and `steady2` sessions require PyAV with libx264 on the GPU host. Each emits a 600.32-second mixed stress replay. `steadypair` consumes both runs. The `axis` test calibrates three directions with just the first four warm-ups and saves a private projection matrix, without updating any weights. `reprior` and `reprior2` require all 40 calibration checks to pass. They inject the corresponding bounded fields into the motion history. The decoder overlap must still read the exact latents used for the preceding pictures. The control reproduces each of the 240 saved samples from `longface` or `marathon`.

Keep `gridlow`, `gridhigh`, `pack` and `stitch` on the same host, in order. `gridlow` saves the first converter output in private `rounding-*.npz` files. `gridhigh` uses these only after checking each arriving source block and fresh conversion. Its geometry changes at process startup. The earlier `wideplay` smoke test used a separate conversion bank and is excluded from matched comparisons.

If starting from a new directory, run `normproof` first. For the audio and lip check, set `CHERT_SYNCNET` to a private folder containing [SyncNetModel.py and syncnet_v2.model](https://github.com/joonson/syncnet_python) (hashes in [score_phonetic.py](score_phonetic.py)). Use a CPU environment with MediaPipe, SciPy, PyTorch and `python_speech_features` 0.6. If necessary, `CHERT_TORCH_PACKAGES` and `CHERT_MFCC_PACKAGES` can point to compatible Python package directories. First run `ph-reference`, then `ph-final ph-offset ph-voicehold ph-stack ph-wide6 ph-ceiling ph-sinkpair ph-lipcue ph-dialog ph-recheck` after their respective source jobs. Window scores use known PCM and model ticks. The injected ±120 ms check must pass before interpretation. No model, raw feature or third-party source is distributed here.

Optional diagnostics are `graph`, `curve`, `curve-sc`, and `curve-seams`. A full numeric release includes kernel totals. Run **both** `profilebase` and `profilep` with access to the CUDA profiling interface. This diagnostic compares the same windows before and after the combined projection, workspace, audio and decoder optimizations. The separate ablations below isolate individual changes. Keep profiler durations separate from the timing panels.

## Image quality on a CPU

Use [MUSIQ](https://arxiv.org/abs/2108.05997) with the KonIQ checkpoint from the [IQA-PyTorch archive](https://huggingface.co/chaofengc/IQA-PyTorch-Weights). Set up once outside the checkout. Only the MUSIQ inference path is used. Run the ten CPU quality jobs after all their source runs finish. They require the private RGB arrays and digest manifests. Inference runs offline with no visible GPU.

```sh
(
  set -eu
  code=$PWD
  mkdir -p "$CHERT_OUTPUT/iqa-tools"
  cd "$CHERT_OUTPUT/iqa-tools"
  P="$PWD/iqa/bin/python"
  uv venv iqa --python 3.11
  curl --fail -sSL --max-time 90 'https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/musiq_koniq_ckpt-e95806b9.pth' -o vision.pth
  echo 'e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa  vision.pth'|sha256sum -c -
  uv pip install --python "$P" --no-deps pyiqa==0.1.17 av==15.1.0
  uv pip install --python "$P" --index https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu numpy==2.2.6 Pillow==11.3.0
  uv pip install --python "$P" scipy==1.16.2 opencv-python-headless==4.12.0.88 addict==2.4.0 tqdm==4.67.1 requests==2.32.5 einops==0.8.1 pandas==2.3.3 huggingface-hub==0.36.0 pyyaml==6.0.3
  export CHERT_MUSIQ="$PWD/vision.pth" CHERT_CPU_PY="$P" TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
  cd "$code"
  for g in check light output time scale sizes motion long idle filter; do
    bash phase3/replay.sh "iq-$g" || exit
  done
  bash phase3/replay.sh rate && bash phase3/replay.sh wire && bash phase3/replay.sh outputrate
  bash phase3/replay.sh adjusted && bash phase3/replay.sh photocheck
  bash phase3/replay.sh outputverify
)
```

`outputrate` uses the stored `joint` frames in `stack` and `wide6`, the original stills, and the same CPU environment as `wire`. It selects three separate CRF settings on the first recording before evaluating the other three. `adjusted` tests two conservative variants at fixed CRF 22. `photocheck` tests them again on `cycle` with the local WAV. `outputverify` checks the integrated H100 readout against the CPU filter on all 32 starts, then measures the actual encoded H100 output on the same 24 evaluation starts. Keep the two still comparisons private. No generator is loaded for these CPU checks.

Each row of [technical.csv](../evidence/phase3/technical.csv) reports the mean, minimum and population standard deviation of 8 or 16 whole-frame scores from the same trajectory. Join on `job`, `key`, `shift`, `panel` and `width` before comparing methods. The 512 and 640 views of one clip share the same source frames. These are not additional independent replicates.

## Rebuild the tables

The two virtual scheduler trials run on a CPU with the playground dependencies. The script creates each file once. Set `CALL_PY` to that environment's Python executable and use the same output directory.

```sh
export PYTHONPATH="$PWD/../..:$PWD:$PWD/playground"
"$CALL_PY" -m phase3.schedule "$CHERT_OUTPUT/first-clock.csv"
"$CALL_PY" -m phase3.schedule "$CHERT_OUTPUT/test-clock.csv" --confirm
```

Run the final reduction in the CPU analysis environment with FFmpeg on the path. It checks paired start positions, noise consumption, complete packet intervals, media timestamps, and saved provider PCM before exporting. Use a separate destination to preserve the checked-in results.

```sh
tables="$(mktemp -d)"
python -m phase3.evidence --private "$CHERT_OUTPUT" --dest "$tables"
python -m phase3.report --dest "$tables"
python -m phase3.figure --dest "$tables"
python -m phase3.call_view "$CHERT_OUTPUT"
python -m phase3.review "$CHERT_OUTPUT" --all
```

Open `$CHERT_OUTPUT/review/index.html` locally. The `call_view` step writes `callpair` once. The playback comparison requires identical decoded audio, timestamps and frame counts at the saved phase. Keep the adjacent `stackpair`, `callpair`, `finalpair`, `voicepair`, `voicehold-sc`, `detailpair`, `panelpair`, `lightpair`, `facepair`, `lightmap`, `trackpair`, `castpair` and `steadypair` folders. The review pages use local assets only. Each comparison has one audio track and a single video containing both conditions with a shared presentation clock.

`rate` chooses one compression setting using only total bytes on the first recording. `wire` checks that fixed setting on the other three using the same PyAV 15.1.0 build. The encoder resets at the beginning of each scored excerpt. It uses up to 64 ticks per keyframe group. See [the packet replay](score_wire.py).

The `face-flow`, `field-flow` and `track-flow` checks need PyAV in the CPU environment. Use the same build as playback. The feature, `register` and `bias` evaluations need CPU PyTorch alongside MediaPipe. If only the renderer environment has these packages, set `CHERT_TORCH_PACKAGES` to its matching Python 3.11 site-packages directory. This evaluation leaves CUDA disabled. It applies [local motion estimation](photometry.py) to the already saved global-correction pixels and scores the result against the initial frame.

The `regions` job uses MediaPipe once per supplied 4:3 reference portrait. It writes a private file binding a rough eye location and width to the exact image digest. The optional [local exposure correction](portrait.py) reads that geometry during setup. Each frame is processed independently. If the region is missing, calibrate again or use the regular `balance` arm. Per-frame MediaPipe measurements belong to the CPU evaluation only.

## Implementation boundaries

* [runtime.py](runtime.py) binds an experimental renderer to one primed backend. [pace.py](pace.py) uses the existing session, scheduler and encoder with recorded arrivals. The unmodified baseline follows the original factory. Switching out the factory before a new session restores the Phase 2 behavior.
* [graphs.py](graphs.py) captures four transformer paths for the two solver evaluations on the front and back halves. The captured graph owns scratch space. Each exposed checkpoint gets independent storage. Holding a tensor view into the next graph replay would invalidate rollback.
* Variable prompts use the dynamic graph. An explicitly frozen speaking prompt can use the cached text K/V only for its original context and schedule. A changed profile falls back to eager evaluation. Replace the engine if weights, sampler, device or geometry change. In-place prompt or weight edits and simultaneous calls on one engine are unsupported.
* [cues.py](cues.py) provides a second cache for the three immutable worker cues. On a cue transition it copies only the selected profile into the buffers that the graphs read. An unrecognized context bypasses this cache. [exchange.py](exchange.py) tests swapping whole banks in place, with pre-checked GPU addresses, instead of keeping a separate working copy. The extra copies take device bandwidth and the cached profiles require additional memory.
* [detail.py](detail.py) implements a 5:4 subpixel output layer. It fits a bounded residual against the supplied portrait. The private `panel`, `refine` and `texture` jobs include both the regular 512 readback and the extra 640 readback in measured time. [score_detail.py](score_detail.py) degrades known high-resolution footage to measure reconstruction error. Those synthetic pairs cannot show how the full system looks on a call.
* [phaseclock.py](phaseclock.py) tests two cross-modal timing changes. `hold` shifts only silent video intervals immediately before speech. `checkhold` repeats two conditions at new offsets with a new seed and `voicehold` keeps those inputs while changing prompts from the observed audio. The `align` test has a zero-offset control and four signed offsets. [sinkprobe.py](sinkprobe.py) measures how video queries respond to rotating one frequency of the initial block's keys. Its alternate logits never feed the generator. [rapid.py](rapid.py) includes a separate `intra` diagnostic on shared history projections within one window.
* [display_codec.py](display_codec.py) uses the same H.264 preset with an explicit 640 × 480 geometry. The regular playground remains on 512 × 384. Its decoder, transport and client would all have to accept the larger frame before deployment.
* [rms.py](rms.py) checks the BF16 normalization and split rotary launches against the installed operators before trusting a shape during capture. [shared.py](shared.py) shares position views only when address, layout, device and dtype agree. [guards.py](guards.py) overwrites scratch buffers, cancels, restores and compares against eager rendering.
* [decoder.py](decoder.py) checks the temporal support of the symmetric decoder. [boundary.py](boundary.py) changes only the overlap residual. [appearance.py](appearance.py) calibrates decoder moments per call. Changing any of these can change pixels despite identical denoising states. [score_seams.py](score_seams.py), [score_rollout.py](score_rollout.py) and [delivery.py](delivery.py) distinguish these effects.
* [oracle.py](oracle.py) captures the model's own committed latents and replays each decoder intervention on them. The full temporal decode has access to later frames. It is a reference for decoder fidelity only. It never drives a streaming candidate.
* `watch` and `watch2` replace visual text projections in listening mode. `depth` and `depth2` split the middle band by solver step or layer, repeating the control and full middle band. Keep the original quiet references, `longface` and `marathon`, with their saved SHA-256 records.
* `quarterproof` exercises the 8-, 16- and 24-tick checkpoints, including each restoration after graph buffers have been reused. `quarter` compares a 320 ms deadline per segment across five methods. Run the separate motion and shape scorers for this grid. With the same eight starts and the combined kernels, `quarterfast` is the timing repeat. `qdproof` and `qfill` test discarding, restoring and replacing only the speculative right support of the video decoder.
* [overlap.py](overlap.py) measures generous and restricted availability of the next decoder window. `dual` and `dual2` add the midpoint correction and test missed, alternating and available display replacements. `stitch` and `stitchcut` put the offer and the independent encoder on the VM clock. Check both the normal receiver and the cuts before considering any change to packet scheduling.
* [padding.py](padding.py) changes the replicated right neighbor at selected decoder convolutions. `edges` and `edges2` must repeat the same reference and baseline hashes.
* [repair.py](repair.py) calibrates a small output correction from twelve seeded random tensors, before any portrait is loaded. `calibrate` and `calibrate2` verify the same paths and controls against the uncut decoder. Each calibration runs independently.
* [selective.py](selective.py) keeps the three adapter-sensitive video projections on the original path. `select` compares unprojected caches, a self-attention bank and a second scheme with separate video-to-audio banks at each solver evaluation.
* [rephase.py](rephase.py) probes the fixed video anchor. [values.py](values.py) modifies selected video value projections only during the quiet cue. These interventions are independent and off by default.
* The diagnostic runner patches module functions temporarily. Use a single serialized worker process. Keep the demo on its own renderer. There is no serving migration or global feature flag here.
