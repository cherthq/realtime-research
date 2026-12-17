# Matched clocks and external context

The target for the main comparison is unchanged four-step Chert rendering. The [original paper](https://arxiv.org/html/2608.12107v1) reports 27.2 generation FPS at 768 × 512 on an H100. Its throughput includes diffusion and VAE decoding. [Avatar-Forever's command line](https://github.com/leeruibin/avatarforever) accepts a complete audio track. [AVTR-1](https://avtr-1.avaturn.live/) reports chunk times for five frames on different hardware. [AURA](https://github.com/kyutai-labs/aura) uses a different model and native resolution. [NVIDIA VideoFDB](https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html) evaluates interactive vision and speech agents. These figures and tasks cannot rank our renderer. We do not convert single-portrait timings into leaderboard positions.

## Independent repetitions

Some pairs in the second 512 × 384 whole-block run (`mixwhole`) overlapped CPU scoring. Repeat the same inputs and methods without concurrent scoring or another GPU user. Do not replace the original data. Check all 192 outputs, the first 32 source ticks after warm-up and the per-portrait service distributions.

## Continuous film protocol

At 512 × 384 and at the paper's 768 × 512, use the same portrait (call07), seed 42 and 2,001 source frames on one H100. Keep the unmodified worker, the optimized whole graph and an interruptible path distinct. Use four evaluations and no pacing or deliberate cool-down between blocks. Include the 25 + 32 + 32 opening, last partial release, all copies and x264 drain in the continuous Chert rate. Verify the decoded duration, audio, frame count and resolution. Warm-up starts before the continuous clock. Report service after the opening separately, as well as missed 640 or 1,280 ms budgets. The generated video file has 25 ticks/s. A Chert call displays at most 24 frames/s.

Also run the pinned upstream CLI on the identical input image and WAV at 768 × 512. Run a 145-frame input check before the full length at defaults and the authors' fast inference and history-cache settings. Report its own printed interval, script clock, code version and decoded frame count. Preserve different prompts, startup paths and codec defaults. Do not report an exact acceleration against a different implementation. A failure or thermal event stays in the ledger.

Before ranking any external numbers, check the movie actually produced. Split the first 2,000 frames into eight aligned 10-second sections. Verify the final frame, audio track, time base and movie identity. Measure decoded audio relative to the common source waveform. Score SyncNet on these fixed sections, inject ±120 ms and carry forward any missing facial support. Sample technical quality (MUSIQ) every 16 ticks on the native raster. Include dark and repeated frame diagnostics. A chunk with too little speech or visibility cannot support a sync conclusion. Intervals describe repeated audio on a single reference. This is an offline engineering check. It does not use a microphone or establish phone latency, cross-speaker quality, or the authors' benchmark score.

## Scaling at 4:3

Keep the production geometry unchanged. Use the separate process-local research geometry at 640 × 480 and 768 × 576. These are different from 768 × 512. Compare on the same warm speech loop and two development portraits with a matching trimmed 512 × 384 condition. A deployed split pipeline must meet both half deadlines. An average above real time with a late first half is insufficient. Peak memory and all failed attempts are part of this result.
