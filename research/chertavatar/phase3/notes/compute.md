# Reusing transformer and decoder work

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## Where the speed comes from

The [Avatar-Forever paper](https://arxiv.org/html/2608.12107v1) already caches history features in ForeverCache. Our intervention works around the extra computation of serving two independently replaceable windows. It retains the 48 transformer blocks, weights, two solver steps, prompt embeddings, random sequence and 25 Hz model clock. The application publishes at most 24 frames per second.

![A 16-tick prefix, a replaceable suffix, and a decoder with an optional appearance correction](../../phase3/renderer.svg)

A 16-tick window covers 640 ms. It can start with 920 ms of available audio, including 280 ms of future context. The full 32-tick path needs up to 1,560 ms. These durations describe input requirements. The provider can deliver audio in bursts or mark the end of a reply earlier.

* **Keep the midpoint.** The first pass uses a padded tail. The second asks only for the new queries and reads the saved keys and values from the committed prefix at the corresponding diffusion step. A replacement must start at an available checkpoint with the same committed input. Already published audio and video stay committed.
* **Reuse exact work.** [CUDA graphs](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs) replay the front and back transformer calls for each solver step. The graph owns its working memory. Issued checkpoints own their saved tensors. Equivalent rotary position views share storage when their addresses, offsets, layouts and types match. Sharing cut one retained midpoint from 2,955.5 to 2,086.0 MiB in [four rollback checks](../../evidence/phase3/guards.csv). This saving applies to a saved midpoint. The graph and prompt caches still cost memory.
* **Reduce memory traffic.** An H100 BF16 RMS kernel and a split rotary kernel replace repeated primitive operations after runtime equivalence checks. The reduction order matters. See PyTorch's [normalization](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/layer_norm.cpp) and [CUDA reduction](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/Reduce.cuh). [UnStep](https://arxiv.org/html/2609.32518v1) motivated testing rotary fusion and decoder layout separately. We left the sampler schedule alone.
* **Decode only the needed temporal support.** [LiveVAE](https://arxiv.org/html/2611.34912v1) studies how local decoder dependencies are. We retain the trained symmetric convolutions. Trace the padding, symmetric convolutions, residual paths and temporal upsampling backwards from the requested 16 frames. Cut each stage after its final consumer. The changed convolution shapes produced a small RGB difference in the first paired check, median absolute error 0.0255 on a 0–255 scale and a maximum of 2. The last latent states matched. Use the full decoder for the strict pixel comparison.

The [small paired speed experiments](../../evidence/phase3/kernels.csv) used 20 blocks per arm. Every accepted arm had to match the other arm's entire movie, recorded crop, final latents and random state. These runs screen mechanisms. The larger paired test above decides the timing budget.

| Isolated change | Median per 32 ticks, before → after |
| --- | ---: |
| BF16 normalization on the captured graph | 839.9 → 657.1 ms |
| Cached text projections on top of normalization | 657.1 → 635.2 ms |
| Rotary fusion with cached key normalization | 637.5 → 607.5 ms |
| Shared positions and uniform schedule rows | 609.2 → 572.1 ms |
| Also broadcast the three initial groups' modulation rows | 580.7 → 568.6 ms |

**Changing speaking cues.** The [cue switch check](../../evidence/phase3/switch.csv) compared recomputing prompt projections with three validated profiles and a working copy. The bank saved 32.8 ms at the median (612.1 → 579.3) and 37.5 ms at p95 (621.6 → 584.2) on 20 matched blocks. All RGB, latent and random-state hashes matched. Across two repeats there were 12 cue changes and 96 staged graph replays. Storing the projections for all three profiles and the working copy costs **9 GiB**. With a single fixed prompt, the bank costs 2.25 GiB. An unfamiliar prompt takes the eager path. Avoid reserving that extra space on a memory-constrained worker.

Two tempting shortcuts failed. Reusing post-rotation self-attention projections across different query lengths changed BF16 values in three video layers. Cross-modal projections also varied by solver step. The [aggressive cache](../../evidence/phase3/pixels.csv) changed final states and individual pixel channels by up to 216. The [alternate decoder layout](../../evidence/phase3/decode.csv) changed all 48 outputs and took longer for both halves.

**Can we shrink the decoder further?** In [the edge test](../../phase3/halo.py), the first convolution in a residual block keeps the one neighbor that its second convolution still needs. Neither convolution computes outputs that later layers discard. Over four inputs per half and three repeats, this reduced the median front decode from 63.0 to 59.9 ms and the back from 51.7 to 49.0 ms. Every readback differed from the ordinary support crop, with a maximum change of 2 out of 255. That is a separate `trimmed` experiment. It was left out of the main quality panel.

## Keeping movement and appearance separate

**Motion at a join.** [SAGA](https://arxiv.org/html/2607.08020v1) uses spectral guidance in acceleration space. Here the VAE can decode one overlapping tick twice with different temporal neighbors. Save the previous pre-normalization activation for that tick, about 3 MiB at 512 × 384. Subtract the new reconstruction of the same tick. Apply the difference to the new decoder features with a [short fade](../../phase3/boundary.py) that minimizes squared second differences subject to fixed endpoints. The correction decays within the new window. The original motion and past frames remain intact. The frequency-split variant applies a longer fade to coarse changes.

**Lighting.** [Adaptive instance normalization](https://arxiv.org/abs/1703.06868) motivated a per-channel correction. The decoder estimates a reference from the last eight hidden frames of the first generated block. Each new frame receives a bounded shift toward that mean and a contrast change of at most 5%. The reference resets with the session. [RefDecoder](https://arxiv.org/html/2605.15196v1) uses trained reference attention. Our separate `still` trial gates a high-frequency correction by warm-up variance and current disagreement. It requires no new image encoder.

**What we rejected.** [Enhance-A-Video](https://arxiv.org/html/2502.07508v1) inspired the temporal attention gain. A middle-layer gain reduced false openings from 26 to 21 of 48 reference-closed ticks in four clips, but reduced articulation and increased first-word error. [EmbodiedHead](https://arxiv.org/html/2604.17211v1) inspired the local audio mask. Full masking in the selected layers reduced first-word error from 0.122 to 0.093, while mouth excursion fell from 0.220 to 0.158 and shoulder motion fell from 0.082 to 0.064. See the [matched attention trials](../../evidence/phase3/attention.csv). A spectral sink correction inspired by [FreqForcing](https://arxiv.org/html/2607.27110v1) helped one portrait's upper-face correlation but worsened the other portrait's background and lighting stability.

**Waiting for speech.** The [80-clip test](../../evidence/phase3/restart.csv) varied only the future context visible to the model when every current sample was zero. Hiding all seven future ticks changed open-mouth counts from 207 to 199 of 248 reference-closed ticks. Only seven of twenty comparisons per arm had measurable closure and reopening. A smile can cross the mouth threshold. Keep the lookahead and count censored cases explicitly.

## How to interpret the tests

* [Short clips](../../evidence/phase3/clips.csv) reuse four recordings with two portraits and four start offsets. One recording passed the original source checks. Three have source warnings and serve as stress tests. Replaying different offsets changes timing, without adding independent people. The measured mouth gap, head and shoulder flow, eye landmarks, and pixel changes are proxies. They cannot establish identity, naturalness or human preference.
* [Boundary measurements](../../evidence/phase3/seams.csv) compare neighboring frames in 8-bit luma. A smaller change at one join can just move motion later. Check the worst step over nine transitions, the following six steps, internal motion, and independently encoded [H.264 packets](../../evidence/phase3/delivery.csv) together. The raw model clock includes 25 ticks per second. The playback analysis masks one tick per second and accounts for the gap.
* The longer tests use 36 blocks (46.08 seconds) per portrait and method, with 7.68 seconds of digital silence in a repeated signal. They are short drift tests. A change in head position can change measured brightness. A fixed corner can contain movement too. [VBench](https://arxiv.org/abs/2311.17982) motivates separating temporal consistency from the amount of motion. These scores are local diagnostics.
* Only use an idle H100. Two earlier 640 runs and one layout trial showed thermal slowdown and were discarded. The paced trials check both live temperature and the increase in hardware and software thermal slowdown counters. They measure a single stream and do not establish sustained multi-user capacity.


## Which other computations can be removed?

A narrower [projection reuse test](../../evidence/phase3/projection_repeat.csv) stored history keys and values only between solver evaluations of the *same* window. It kept the cross-modal paths separate. That saved about 11 ms on 20 blocks (565 → 554 ms median) and used another 3.1 GiB. The final latent and RGB checks failed on **all four** matched movies, with identical random state. Skipping the old rows also changes the matrix shape of the projection on the new rows. This result rules out substituting the cache as an exact optimization.

One change passed all four paired RGB and latent tests. Combine scale, bias and residual gating in [video modulation kernels](../../phase3/rms.cu), retaining the intermediate BF16 rounding points. Reuse the schedule rows measured above and read the values inside each kernel. Median time fell from 565.0 to 551.3 ms, p95 from 569.7 to 559.4 ms on 20 blocks. The two-step checkpoint and the decoder stayed fixed.

[Transferring a checkpoint](../../phase3/workspace.py) from a front graph to the next graph used to copy the same saved tensors twice. The latest worker leaves its graph buffers intact on the same branch. It skips the second copy only for precisely the same cache and prefix tensors. Another front replay invalidates that shortcut. Switching back to an older checkpoint reloads the independent snapshot. The [four guard cases](../../evidence/phase3/workspace.csv) took 24 shortcuts and four explicit restores over 80 graph replays. All four five-block sequences retained identical images, final latents and random state. Median 565.4 → 559.5 ms, p95 568.9 → 562.3 ms, peak allocation 47.27 → 46.33 GiB. This test used the grouped baseline. The gain cannot simply be added to the other changes.

The largest new isolated saving came from [decoder normalization and activation](../../phase3/pixels.py). A [CUDA kernel](../../phase3/pixels.cu) computes per-position energy and consumes it directly during the SiLU activation. It avoids writing an intermediate FP32 feature volume. On the first use of a shape and stride it checks exact BF16 agreement with the regular path. It leaves the final norm available to the picture corrections. It falls back for unsupported layouts. In a paired screen it used the fast path 1,536 times over 63 verified layouts, and the original path for 192 unsupported calls. Median time was 562.6 → **529.8 ms**, p95 570.4 → **536.7 ms**. All four five-block movie hashes, latents and final random states matched. These checks apply to the sampled inputs and this hardware. [Call counts](../../evidence/phase3/pixel_calls.csv)

**How much history can the two solver calls safely share?** I kept the full projection at layers 0, 24 and 47 (the layers with sampler projection hooks). For the remaining 45, [reuse the video self-attention history](../../phase3/selective.py) after rotary encoding. The history belongs to a single branch. A changed prompt has a separate prompt cache. This version and a second version with two separate cross-modal banks matched all four complete movies and final sampled states. The [20-block timing screen](../../evidence/phase3/selected_cache.csv) gave p95 of 570.6 ms without reuse, 552.8 with self-attention alone and 552.8 with both. The latter lowered the median from 548.2 to 543.0 ms but increased peak allocation from 48.06 to 48.96 GiB. I selected the smaller cache for the rollback test.

**Can the worker drop its fourth prompt slot?** A [swap kernel](../../phase3/swap.cu) exchanges equal-sized BF16 banks on the same stream as the graph. Only the active one needs a fixed address. This stores three prompts in 6.75 GiB. The [cue-change test](../../evidence/phase3/swaps.csv) verified matching pixels, latents and random state across the four sequences. Peak allocation fell from 54.08 to 51.74 GiB. p95 went from 571.9 to 575.6 ms over 20 blocks. This is a memory option for a single serialized worker.

**Can a continuation avoid another copy?** When a prefix exists, the first implementation joined the reference and active keys, split that result apart at the same boundary, then inserted the committed prefix. The [single-allocation version](../../phase3/selective.py) places the three pieces in their final order on the first pass, once for keys and once for values. It takes the unmodified path everywhere outside those 45 attention sites. The returned tensors never reuse writable storage from the committed checkpoint.

The [cross-attention modulation check](../../phase3/shared.py) removes a different repetition. The audio-to-video and video-to-audio paths each build the same gate from the same noise level in each of 48 blocks. Compute the gate once and its four scale and shift rows together. A second read must use the very same table and timestep tensors. Only the modulation parameters are common. In particular, audio attention can change the current picture between directions. The newly normalized picture is still read separately. The video scale and bias use the same two-rounding kernel as the self-attention ablation.

**Which inputs really stay the same?** A [schedule cache](../../phase3/schedule_cache.py) computes rotary coordinate tables and timestep embeddings once per denoising step on a single frozen model. It combines both streams' coordinates, per-token timesteps and noise levels in a small byte comparison. Shapes, strides, precision and autocast mode also have to agree. A mismatch takes the original path without enlarging the cache. Fresh speech, text, reference conditions, history and noisy latents always pass through their own projections. A CPU test exercising the upstream preprocessors changes every dynamic input, forces misses with a changed position and cross-modal noise level, and checks all returned fields for equality.

[SyncCache](https://arxiv.org/html/2606.30849v1) motivates keeping audio updates separate from visual reuse. Its reported systems use 40 and 50 sampling steps. Here a skipped iteration would remove half of the two-step sampler. I reuse verified intermediates instead. The failure of the four whole-movie projection comparisons above is why I check the final frames as well as isolated cache outputs.

A [second projection test](../../evidence/phase3/joined_cache.csv) avoided copying the history, prefix and new positions into a second combined tensor for each attention call. On 40 paired blocks, median time fell from 551 to 543 ms and p95 from 560 to 551 ms. The `single` path matched all eight full clips and final latents, and neither path missed a deadline. This is a separate 512 projection test. The combined timing tables do not assume this gain.

The [combined cross-modal scale and gate](../../evidence/phase3/av_rows.csv) also reproduced eight full movies including their terminal states. On 40 blocks the median went from 549.1 to 539.5 ms and p95 from 559.1 to 545.7 ms. No half missed its deadline. This suggests about 10 ms of redundant work in this isolated treatment.

On 192 transformer evaluations the [schedule cache](../../evidence/phase3/schedule_checks.csv) populated eight entries across four runs, made 184 successful reuses and saw no mismatched input. Each run retained 423.3 MiB, independent of call length. All eight final states and movie hashes matched. Median time for 32 ticks decreased from 548.2 to 538.3 ms, p95 from 556.2 to 547.2 ms, with no late halves. That gain is also from a separate comparison. [Schedule timings](../../evidence/phase3/schedule_cache.csv)

### Putting the savings together

[The combined 512 panel](../../evidence/phase3/stack/packets.csv) used the exact same portraits, seeds and input waveforms as `final`. The BF16 normalization and SiLU path ran 40,704 times, with 5,088 deliberately unsupported calls. There were no failed layout comparisons. All 32 complete images per repeated method matched. The full-decode median decreased from 631 to 547 ms and the calibrated decode decreased from 579 to 512 ms between panels. Native medians were 559 and 560 ms. The native comparisons within each run are more informative than subtracting timings from different runs.

Two further [rollback checks](../../evidence/phase3/guards.csv) used the 45-layer history cache. Both covered four branch tests, 24 in-place continuations, four required restores, 20 cue switches and eight eager fallbacks. The second enabled prompt slot exchanges and the cached audio front end. The text allocation fell from 9 to 6.75 GiB. Eight of 48 audio calls used the verified silent output. The primary speed test leaves these optional caches off.

For a replication with new noise, keep all four recordings and two portraits but add 30,001 to each noise seed and reshuffle renderer order. Compare `native`, unmodified `checkpoint`, `exact`, `balance` and `joint` in the same run. Leave the two controls outside the optimized decoder. Require no altered full images in the exact path, unchanged terminal states on the appearance paths, zero missed half-windows and p95 within 5% of native. Report both peaks around the join and after it. This tests sensitivity to noise, not unseen identities.

### What changed on the GPU?

[CUDA profiles](../../evidence/phase3/profile.csv) used the same two halves starting at ticks 64 and 80. The earlier configuration already used the shared graphs, normalized text, rotations, and fused RMS. Both used the `balance` decoder. The second added grouped rows, workspace reuse, history reuse, fused affine and pixel operations, cue exchange and audio caching. Both ran all 24 expected solver graph replays including warm-up and preroll. No eager fallback occurred.

| Summed GPU kernel time by name, ms | Earlier | With reuse and fusion |
| --- | ---: | ---: |
| Elementwise | 121.9 | 63.4 |
| Matrix products | 193.5 | 176.9 |
| Copy | 58.1 | 47.5 |
| Convolution | 64.9 | 65.1 |
| Attention | 50.5 | 51.1 |
| Other kernels and layouts | 47.3 | 53.3 |
| Total | 536.2 | 457.3 |

The largest reduction was in elementwise kernels. Some operations moved into other groups when fused. Attention and convolution were nearly unchanged. There were 35,496 measured kernel calls after the changes, versus 37,760 earlier. Rank remaining work using these rough name groups from one profiled block. Use the shuffled, uninstrumented panels to estimate throughput.

### Reusing work before the denoiser

The pinned encoder builds a mel transform for every input and resamples 48 kHz audio repeatedly. PyTorch's [resampling guide](https://docs.pytorch.org/audio/2.7.0/generated/torchaudio.functional.resample.html) explains why the transform form can save repeated filter construction. The [private experiment](../../phase3/prepared.py) uses the same kernel construction device and dtype as the original functional call, which requires the pinned torchaudio implementation. It keeps the existing audio model and all 71 ticks of the warm input, including prior sound and lookahead. A silence shortcut is eligible only when **both channels of the complete waveform are zero**. A one-count sample anywhere, even in the history, takes the normal path. Different geometry or an encoder change also falls back.

All five paths produced **108/108 bit-identical outputs each**. The 12 complete silent windows went through the fast path. All 36 probes with a single nonzero sample took the full path. On 60 speech inputs, [median encoding time](../../evidence/phase3/audio_encoder.csv) went from 3.61 ms (stock) to 2.97 ms (saved mel filter), 2.76 ms (also save the resampler) or **1.62 ms** (capture the audio encoder graph). With the simpler cache, speech took 2.79 ms and complete silence took 0.094 ms. This is a modest saving. The amount of audio needed to start and the voice model's response time have not changed.

## Can eight-tick windows use the same saved checkpoint?

The [quarter-window rollback test](../../phase3/guards.py) covers the 8, 16 and 24 tick positions. It compares each replacement with a direct run, overwrites working memory and checks that an unrelated session cannot use a checkpoint. All 12 branches agreed. The three saved states required 1,642, 2,086 and 2,530 MiB each, respectively. That cost is per retained position. It excludes the model and graph pools.

Each portrait and start position has one first window. [Eight clips with four subdivisions per block](../../evidence/phase3/quarter_speed.csv) give 176 windows and 44 complete blocks per method. The old eight-tick renderer missed **176 of 176** deadlines, the full decoder missed 45, and `balance` missed **8**. All eight were at tick zero. The other 168 finished on time. These were warmed starts of measured clips, not process startup. The clock was 320 ms. For `balance`, the first quarter of each full block had a p95 of 325.4 ms, versus 222.3, 218.3 and 192.8 ms on the remaining quarters. A 949.6 ms p95 for all four together can hide a real first-packet delay. Eight-tick inference sees 600 ms of waveform at each call. The time saved collecting audio cannot be counted as a reduction in caller wait without also measuring the extra renders and queue.

With the [additional reuses](../../evidence/phase3/quarterfast_speed.csv), the full decoder still missed seven of 176 deadlines. `balance` met **176 of 176**, with p95 304, 197, 194 and 171 ms by quarter. Its 32-tick median was 845 ms and p95 856 ms. It repeated all eight original short-window movies and the two other arms repeated all 16 of theirs. The 12 cut and restore cases still matched.

**Passing the timing screen exposed a picture failure.** Median p95 full-frame brightness change was 3.073 levels with `balance` at 8+7, versus 0.117 at 16+7 on the same eight starts. Median motion across the midpoint was 6.27 vs 1.29. First-word opening error was actually smaller (0.101 vs 0.125), illustrating why a lip score alone is unsafe. [Short-window images and motion](../../evidence/phase3/quarterfast_clips.csv) · [Transitions](../../evidence/phase3/quarterfast_seams.csv)

### Why check the decoder's right neighbor?

At offset zero the denoiser estimates all four video codes using only 15 ticks of waveform, with the rest of the input silent. The next two continuations query only one code each. The [shape adapter](../../phase2/windows.py) scatters those results into a full-width output with zeros in unqueried positions. The sampler transforms those positions too, but they have no model prediction. A symmetric convolution can still read them. At offset 24 all slots are filled. A [causal decoder with its own feature cache](https://github.com/NVlabs/Sana/blob/main/diffusion/model/ltx2/streaming_decoder.py) has a different dependency structure.

I tested three [decoder-only alternatives](../../phase3/quarter.py). `qLast` repeats the current code into unqueried positions. `qDraft` uses the two remaining estimates saved during the first evaluation. `qMix` averages the two estimates. This uses no additional diffusion calls. Keep the draft only in the decoder checkpoint and only until it is consumed. If the speech epoch changes or the seven overlapping ticks disagree, use `qLast`. Only the current generation enters autoregressive history. Byte checks cover cancellation, repeated restores, rejected foreign checkpoints and matching recordings.

**Screen.** Require lower brightness p95 and lower peak movement around the midpoint on both portraits, below 0.25 and 2.0 levels respectively at the median. Keep at least 90% of the 16-tick median head, shoulder and mouth movement, no additional early false openings versus the 8-tick control, no late quarters and p95 per block within 5% of the 8-tick control. The 8-tick throughput must also be reported relative to the original native 32-tick cost. Faster first output and higher sustained throughput are separate objectives.

**What broke the quarter images?** In the [eight same-input reruns](../../evidence/phase3/qfill_clips.csv), filling the unqueried slots before decoding cut the median p95 brightness change from 3.073 to 0.144 levels with `qDraft`. That is 95.3% lower on this failing control. The [median peak at the midpoint](../../evidence/phase3/qfill_seams.csv) fell from 7.269 to 1.820. The draft did not recover the movement. The peak still reached 2.655 on Studio desk, the quiet opening count rose from 18 to 22, and median mouth excursion was 0.162 versus 0.208 with 16-tick windows. Repeating the last code and averaging both codes each gave 19 false openings. The test isolates invalid right context as one major source of flashing. It also shows why a brightness improvement alone cannot qualify a shorter window.

The [draft renderer](../../evidence/phase3/qfill_speed.csv) met all 176 quarter deadlines, with a first-quarter p95 of 304 ms against 320 ms of video. The unfilled control missed one. Whole-block median / p95 was 843 / 850 ms. The corresponding 16-tick `balance` result was around 512 ms at the median, and the native unsplit block around 560 ms. Leave quarters off.

## How much does the combined exact path save?

These [randomized runs](../../evidence/phase3/packed_render_speed.csv) include schedule reuse, graph-based audio processing, repeated zero-waveform handling, grouped audio-video rows, the 45-layer self-history bank and the earlier graph and fusion work. The same 32 starts per arm cover 158 warmed blocks at each resolution. The full decoder (`exact`) and the appearance change (`joint`) answer different questions.

| Resolution | Path | 32-tick p50 / p95 (ms) | Front / back p95 (ms) | Deadline misses |
| --- | --- | ---: | ---: | ---: |
| 512 × 384 | Native unsplit | 552 / 562 | — | 0 / 158 |
| 512 × 384 | Exact | 495 / 509 | 313 / 202 | 0 / 316 |
| 512 × 384 | Joint | 462 / 477 | 304 / 179 | 0 / 316 |
| 640 × 480 | Native unsplit | 800 / 802 | — | 0 / 158 |
| 640 × 480 | Prior checkpoint | 1,346 / 1,364 | 807 / 559 | 159 / 316 |
| 640 × 480 | Exact | 744 / 755 | 477 / 288 | 0 / 316 |
| 640 × 480 | Joint | 690 / 709 | 466 / 252 | 0 / 316 |

`exact` matched the previous checkpoint for **64 of 64** full-video hashes, state and noise across the two sizes. `joint` matched its **own** earlier corrected output at every start, as did the unsplit control. The 512 comparison uses the earlier `final` checkpoint. At 640 all four arms ran together, giving a **1.81×** median speed ratio for exact reuse and **1.95×** including the changed decoder. Against unsplit native 640 the corresponding gains are only **1.08×** and **1.16×**. Report the denominator. No prompt changes were exercised here. [Hash checks](../../evidence/phase3/packed_render_checks.csv)

Both graphs recorded 1,270 schedule hits from 1,272 calls after two fills, 196 silent encodes served by reuse in 636 audio calls, and 318 continuation reads. All 66 decoder normalization layouts were verified at each resolution. The 2,544 unsupported invocations used the original computation. No accelerated graph fell back. [Counters](../../evidence/phase3/packed_render_cache.csv)
