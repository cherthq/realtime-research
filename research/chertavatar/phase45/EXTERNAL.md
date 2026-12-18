# Separate test on public portraits and recordings

This is an offline renderer workload. It is **not an official StreamEval evaluation**, a rank, or an estimate of its scores. No benchmark prompts, oracles, published outputs, other systems' scores, judge calls or interactive timing enter this test. This panel was added after the internal study was locked. It must not be used to change the rules or select winners in that study.

## Inputs and differences from the official task

* Credit: [StreamEval contributors](https://github.com/StreamEval/StreamEval/tree/e3babc20b83457dfc02914e2b64172401cdc833c), [development data](https://huggingface.co/datasets/StreamEval/StreamEval/tree/9cde56a10e3a5b081bff07b5d634564c8c974cd3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The optional [fixture builder](fixtures.py) verifies exact file lengths and hashes against a pinned manifest. No input images, audio, checkpoints or outputs are distributed here.
* Use all 20 avatar performance cases in the development panel, 061–080. Each includes one synthetic adult character and 2–6 short speech clips. Keep the provided times, upsample the mono PCM to 48 kHz, place the clips on a silent track, use the existing worker's 4:3 conditioning crop and pad the last generation block with zeroes. Score only requested ticks. All original wide and stylized shots stay in the denominator. Long recordings have substantial silence.
* [Official protocol](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/docs/evaluation.md) measures delivery with interactive input, timed commands, repeated sessions and external judges. This offline transform ignores gesture commands, uses the known speech waveform with the same seven-tick right context as the earlier screens, and opens from the worker's quiet prefix. Do not compare to the board, credit command following or infer client playback.
* One fixed seed per case. Four conditions in fresh processes, subject to available GPU time. Raw four-step whole and raw four-step split, raw two-step split with its adapter and a separate split four-step with the locked weak brightness rule. Same profiles and all requested media. The two-step condition changes both schedule and adapter. The weak condition must match raw split exactly until its first intervention. Count missing or invalid jobs, never swap cases. A short pilot on the first synthetic case checks plumbing only.

## Readout locked before rendering

Include per-case median and p95 synchronous block service and packet deadline misses. Exclude warm-up and storage. Use each case's median first 12 seconds for the brightness reference. Count ticks below half and one tenth of that value, jumps beyond 15%, repeated RGB, all before the display mask. For quality, sample the two [visible frame positions](quality.py) per complete block and use the pinned CPU MUSIQ metric.

Track eyes and mouth on visible ticks during the provided clips with 800 ms padding and one tick per 160 ms elsewhere. Measure face coverage, mouth gap (normalized by width), and speech–silence contrast. Require adequate tracking for face-dependent conclusions and keep failed cases in the coverage table. Compare lag zero and ±240 ms in 40 ms increments against a smoothed waveform envelope in the padded intervals, including a known 120 ms delay control. This correlation measures response to sound energy only. A separate short-event loss criterion compares the share of speech clips where a tracked mouth exceeds the local quiet range. Estimate uncertainty using whole matched cases. Treat poor coverage, noisy detections, synthetic subjects and temporal aliasing as limitations. Do not infer lip realism or conversation quality from automated scores.

## Supplement after the first whole-block render began

The primary readout above is unchanged. Some long whole-block samples showed large exposure excursions. Estimate sensitivity to the exposure denominator using the split arm's first 12 seconds as the **same** reference for all methods, on visible ticks divisible by four. Report actual sample counts. This coarser trace can miss short events.

Reuse [posture](posture.py) at 320 ms, 1.28 s and 2.56 s from starts divisible by eight. Compare the median endpoint displacement of the shoulders relative to the background at identical ticks with all intervening sampled light levels at least half of the common reference. Count all eligible pairs, then restrict to shared tracks with six valid points per region. Report ratios where at least 80% of all scheduled pairs and at least 20 pairs qualify, with exclusions per case and lag. Bootstrap cases, never overlapping time points. Compare split with whole and compare each alternative split variant with raw split. This is an exploratory motion retention measure. A low value can reflect rigidity or less jitter. A high value can be an unstable image. Neither establishes how natural a person looks.

## Independent four-step speed replication

After starting the four-method image panel, add paired trials of the [exact accelerated programs](public_clock.py) on **all twenty cases**. Repeat the original eager whole versus graph whole, then the eager reversible split versus graph split with a single prompt projection bank. Compare a conventional prompt-cached whole worker in a separate process as well. No change to the visual outcome criteria. This speed check requires the original model weights, not the private recordings, sampler or previous experimental results. It can be rerun independently.

Use all 1,648 blocks including the padded last blocks. Randomize the order inside each pair using seed 521223. Keep separate recurrent states. Query the actual three-block opening of the same subject. Refuse a positive timing result on any missing or mismatched RGB image, selected-frame digest, previous state, history, RNG state, active profile, clock or thermal check. For every method, require the optimized arm to reproduce its earlier public image run exactly if that run is present. Repeat the first case only to qualify a new environment. Do not use the pilot for ranking. The main graphs can use different memory plans to fit the two paired trials. Keep a 380 ms break after each arm outside the measured service time. Run without accompanying quality scoring. The standalone stock cache check is susceptible to run order. Report all packet deadline misses, median and p95 including long tails and the distribution of matched **per-case** median speed ratios. Use the existing 1.5× and zero missed packet targets. Treat the twenty paired cases as the resampling units.

### Reproduce the public-input timing check

Use an isolated virtual environment with the dependencies and model snapshots from [the GPU guide](../phase3/README.md#replay-the-evidence). Point CHERT_ASSETS at a folder with just the existing checkpoints directory. Use private, fresh CHERT_OUTPUT storage. As for the other research commands, run in research/chertavatar. Set CHERT_CPU_PY to the Python executable with NumPy, Pillow and SciPy, and CHERT_GPU_PY to the existing AvatarForever interpreter. Use the same paths for installed LTX libraries. The first command downloads only verified public data. The following jobs run offline. Durations are time limits in seconds.

```bash
set -eu
CHERT_LIMIT=800  bash phase45/run.sh cpu public01 fixtures
CHERT_LIMIT=4400 bash phase45/run.sh gpu cw4 public_clock public01 whole
CHERT_LIMIT=7000 bash phase45/run.sh gpu cs4 public_clock public01 split
CHERT_LIMIT=3300 bash phase45/run.sh gpu cc4 public_clock public01 cached
python -m phase45.public_rate "$CHERT_OUTPUT" "$CHERT_OUTPUT/check" \
  --whole cw4 --split cs4 --cached cc4
```

For a short smoke test, use fresh job names and append `--pilot` to each public_clock command and to public_rate. To verify the archive in addition to the paired trials, also generate sewhole and sesplit with the [external renderer](external.py) and add `--rerun sewhole sesplit` to the full public_rate invocation. All these paths use the original four-step sampler. Only the separate two-step few arm needs the private adapter. Do not publish assets, credentials, benchmark judgments, or anything derived from restricted data without authorization.

### Framing as a motion confounder

Added after viewing the five dimming cases on whole. In cases 066, 067 and 069 the subject changed from a wide shot to a close-up. Label the seven full-body source images 063, 066, 067, 069, 074, 077 and 079. Keep all the others as a separate group. Compare the first and last two seconds of each sampled video at the 160 ms grid. Report the fraction of pixels assigned to foreground (probability over 0.5) and the cosine of full-frame DINOv2-S/14 features to the normalized mean opening feature. Report the median distance between outer eye corners only with face tracking available on at least 80% of both windows. Repeat face measurements on mirrored pixels. Missing eyes in a full-length portrait are expected to be common. The segmentation mask can include props or fail on illustrations. Treat all three measurements as diagnostic and check the synchronized stills. Never reward zoom or a motionless image as improved human motion.
