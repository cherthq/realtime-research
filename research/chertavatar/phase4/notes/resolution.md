# More pixels on one GPU

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 17. What happens at higher resolution?

Compare [packed history](../../phase3/graphs.py) at 768 × 576 with the earlier ceiling run. Require the same initial and final states, random draws, complete RGB and speech timing on **all** 24 clips. Report block and front p95 separately. The 32-tick budget is 1,280 ms and the first 16 ticks have 640 ms. A block can fit while its first half is too slow to publish. Check the work actually performed on both halves at 512 and 768 via a separate [CUDA profile](../../phase3/profile_gpu.py). Profiling affects timing, so use paced clips for the real deadline test.

[FlashAttention-3](https://arxiv.org/abs/2407.08608) exploits Hopper's asynchronous hardware. Our [SDPA check](../../phase4/attention_probe.py) tests the two backends available in our pinned PyTorch build alongside automatic selection. It does not install that paper's implementation. Use the same three video attention layers as the MLP test, along with the full history and the three shorter calls per block. Include layout conversions, verify the default against live activations and measure numerical change before considering a substitution. Run twelve shuffled batches of nine CUDA graph replays per shape and method. Only try a replacement on the complete model if the isolated time drops at least 10% and peak relative L2 error stays below 1%. A changed floating point order requires separate clip, speech and drift checks.

Packed history reproduced the 24 source trajectories and reduced trimmed median block time by 8.5%, 1,080.89 → 989.45 ms, with p95 1,095.55 → 1,004.02. **44/44 fronts still ran late**. Front p95 fell from 706.83 to 675.10 ms. The back fell from 394.33 to 336.11 ms. The native control stayed near 1,103 ms. See [paired states](../../evidence/phase4/wide_match.csv) and [service](../../evidence/phase4/wide_reuse.csv).

At 768 the sampled front contains 258.3 ms of matrix multiplication, 115.1 ms of attention, 79.5 ms of convolution and 53.0 ms of copies. Corresponding numbers on the back were 87.4, 34.1, 67.3 and 55.8 ms. The isolated cuDNN attention mixture took 3.88 versus 6.74 ms per weighted group at 768 and 0.84 versus 1.68 at 512. The largest relative L2 change measured was 0.144%. That qualifies it for subsequent full-model trials. [Profile](../../evidence/phase4/packed_kernels.csv) · [Kernel pairs](../../evidence/phase4/attention_cost.csv)

## Experiment 21. Why does the 768 renderer spend 22 ms reading a block back?

The [GPU worker](../../../../realtime/gpu/avatarforever.py) assembles and copies 32 RGB frames even when [the checkpoint](../../phase2/windows.py) returns only one half. At 768 × 576 this is **40.5 MiB**, of which 20.25 MiB may be discarded. The combined readback and history interval in all 220 earlier measurements took 21.45–27.73 ms. On 512-wide and 640-wide outputs it sometimes ran in under 2 ms. Check for host allocation effects before interpreting this difference as GPU scaling.

Test new destinations and resident writable pages, regular and [NVIDIA page-locked memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory), whole and half copies. Log process minor page faults separately from the final consumer copy. Use 32 shuffled rounds at each of three sizes after two warmups. Require byte identity, independent returned storage and no borrowed buffer after release. Synchronize before reading the output as advised in [PyTorch's transfer guide](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html). This microbenchmark uses known bytes and no motion model.

Then rerender all eight 768 starts with a [single-owner download](../../phase4/download.py) in the full worker. Test a cached normal destination for the half, a pinned destination for all 32 frames, and pinned memory with just the requested range. Keep both halves for a speculative pair. Count bytes actually requested, including warmup, and independent output copies. Demand identical RGB, final state and noise against the original `balance` clips. Require both better median and p95 service and zero missed **640 ms** deadlines to qualify 768. A faster transfer alone cannot establish the latter.

**Isolated transfer.** At 768 × 576, copying all 32 frames and producing an owned 16-frame result took 10.65 ms median and 31.19 ms p95. A preallocated regular buffer with only 16 copied took 3.78 and 9.40 ms, and a pinned buffer with 16 took 2.39 and 6.99 ms. Allowing consumers to borrow storage would make a misleading comparison. The all-frame path took 3.11 ms at the median in the transfer itself. The additional copy on the CPU accounted for 7.05 ms median, with a median of 585 minor faults. The corresponding CPU copy for pinned half storage took 1.88 ms and had zero median minor faults. New destinations and page residency matter, particularly at the largest resolution.

**Complete worker.** All four methods reproduced the RGB, noise and state hashes on eight 768 starts each. The 88 timed halves per method include 44 expensive fronts. Block time includes both halves.

| Destination | Readback p50 (ms) | Block p50 / p95 (ms) | Front p95 (ms) | Halves over 640 ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 21.68 | 995.28 / 1,003.90 | 674.72 | 44 |
| Cached pageable half | 1.45 | 955.19 / 966.53 | 654.74 | 17 |
| Pinned block | 0.96 | 953.65 / 962.30 | 651.44 | 16 |
| Pinned half | 0.55 | 953.84 / 961.99 | 651.59 | 17 |

Even the quickest transfer only saved about **4%** on full block time. Reuse a 40.5 MiB full pinned slab in the next check. It tied the half-copy result to within 0.4 ms at both block quantiles, needed a third of the resident staging memory and had one fewer late half. Every standalone arm still failed the deadline test.

## Experiment 27. Avoid a second copy of each 3D convolution input

[Reactor's Wan VAE investigation](https://www.reactor.inc/blog/optimizing-wan-decoder) and [StreamRender-H3](https://nvlabs.github.io/Sana/Sol-Engine/StreamRender-H3/) suggest studying memory movement inside the upsampler. A causal decoder can keep a state from preceding convolutions. Our decoder is symmetric. Reusing temporal neighbors after a change of continuation would generally produce different features. A previous layout conversion changed all 48 test outputs and ran slower. Here the input is already complete, so we can eliminate a copy **within one operation**.

The upstream convolution duplicates the first and last plane of a normalized and activated tensor and then concatenates the three pieces. Have the same CUDA kernel write those two extra planes when producing the activation. Compare plain decoding, the existing fused activation, direct writes in the existing layout, and a channels-last residual stack with the same BF16 conversion and reduction order. Revert to the original operation on unsupported shapes. Check each new shape against the exact standard result before using it. The weights stay frozen. The remaining spatial operators see the original layout.

Run all eight [saved latent paths](../../phase4/decoder_paths.py) under all four implementations. Include both halves, one warm-up each per portrait, then three shuffled timed passes of six blocks. Hash the committed path before decoding. Compare **all** picture bytes against the unmodified VAE and require zero mismatches including the boundary frames. Use ≥5% reduction at both the median and p95 of decoder time relative to the current fused activation for a full-worker trial. This experiment measures neither reply latency nor the network.

An initial run was rejected when the board recorded 1,228,554 µs of software and 9,999 µs of hardware thermal slowdown. Leave 1.2 seconds between passes outside the timer, shuffle methods within each repeat and retain the same zero-throttling requirement. This measures isolated decoder cost. Recheck any winner under the full renderer's load.

Across eight 192-frame sequences, three repetitions and all four methods, every decoded byte matched. The previous fused pixel path took 637.87 ms median and 640.37 ms p95 per full sequence. Fusing the border operation cut those to 600.93 and 603.30 ms. Preserving channels-last storage through the residual branches reduced them to **558.31 and 560.80 ms**. Both versions were faster than the pixel control on 24/24 matches with no fallback. These are elapsed times for 192 frames.

## Experiment 32. Can the service changes carry the larger picture?

[FlashAttention-3](https://arxiv.org/abs/2407.08608) illustrates the impact of work scheduling on Hopper. The [real-tensor assay](../../phase4/attention_probe.py) includes strides and output conversion for the four video self-attention calls at three distinct network depths. At 768 × 576 the default pass on the largest tensors took 1.270 ms versus 0.717 ms with [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Attention.html). The latter changed the output, with worst observed relative RMS 0.00143. Only the frozen two-step, BF16 video self-attention is eligible for this trial. Keep audio, cross-attention, checkpoint writes and masks intact.

Use the [same eight 768 starts](../../phase4/combined.py) and the earlier 640 ms criterion. First switch the decoder layout in the locked control, then release unused snapshots. Require identical bytes, final latents, audio and random state at each step. Next use a separate process with one cuDNN graph set at this size and compare the same two decoder layouts with eager snapshots. Distinguish a change of numerical path from an exact reduction in work. Compare speed on all halves and the front p95. Even if one of these clears the deadline, a change of numerical path still needs independent motion, speech and long-run checks.

Across three sampled layers, sum the median cost of each of the four self-attention calls in each layer. cuDNN cost 49.9% of default at 512 and 57.5% at 768. On the 512 profile all attention accounts for just 51.4 ms across the two passes, compared with 172.5 ms in matrix multiplication. These measurements were instrumented. Even halving all attention would only save about 26 ms of their sum. Compare complete movies under both kernels on 32 restarts using the same shape, speech, motion, identity, temporal and speed checks as the precision study. [Kernel timing](../../evidence/phase4/attention_cost.csv)

The initial 768 combined attempt hit 420,148 microseconds of software thermal slowdown. A separate 768 profiler attempt hit 5,760 microseconds of hardware thermal slowdown after warm-up. Reject both without blending timings from partial runs. Keep the same 1.28 s cadence within clips. Allow 4.5 s between independent experimental arms and allow 8 s outside each separate 768 profiler capture. This does not establish sustainable continuous load.

**Full 512 comparison.** The two solver passes with cuDNN self-attention reduced median service from 467.98 to 456.03 ms and p95 from 480.39 to 467.82. Both missed the required 3% gain. On screened starts, false-opening samples increased from 26 to 30 and median maximum change near joins rose from 2.37 to 2.83 (+19%). On stress starts, the median absolute phonetic lag increased from 0 to 40 ms, the mean from 18.3 to 21.7 ms and false openings from 124 to 130. The paired MUSIQ difference was +0.095, with 20/32 wins. Retain the original attention backend. A large timing win at one tensor shape bought only 12 ms on a whole block.

## Experiment 39. Does transfer or compute set the 768 deadline?

Use the same 44 blocks in eight starts as experiment 21. There are 88 half windows including 44 fronts. Compare two separate processes, each internally randomized. Both use 768 × 576. Require zero late half windows and better median and p95 block time than the pinned control. Only compare pixel identity within a numerical path. The [layout and attention checks](../../phase4/combined_report.py) are separate.

| Configuration | Block median | Block p95 | Front p95 | Worst half | Late | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned control | 953.0 | 959.8 | 652.5 | 744.3 | 18 | 56.35 |
| Layout | 925.0 | 934.1 | 636.5 | 636.8 | 0 | 56.04 |
| Layout with deferred checkpoint | 917.0 | 927.1 | 630.7 | 671.3 | 1 | 50.43 |
| cuDNN video attention | 907.5 | 916.8 | 617.5 | 627.8 | 0 | 56.35 |
| cuDNN and layout | 881.0 | 890.2 | 603.4 | 643.3 | 1 | 56.13 |

Layout saved about 15 ms from the front decoder alone and preserved all eight full sequences byte for byte. Saving another 5.6 GiB with delayed ownership missed a deadline. The faster attention changed all eight sequences even though the two new decoder layouts for that attention agreed exactly. The first layout attempt hit a thermal event and was discarded. The reported comparisons have a 4.5 s cooldown between clips, with pairs paced at 1.28 s. They test warmed rendering and omit phone transport. A worst-case margin of 3.2 ms is too narrow to infer stable 768 service.

Test layout, delayed ownership and the pinned control again, changing the seed, offsets to 3, 11, 19, 27 and including all four recordings on each portrait. Demand equality of all full RGB, crop, state, random and input hashes within each start. Repeat the same deadline rule, report all failures and use a 5.4 s cooldown. This measures transfer to new starts on familiar material.

**Profiler across sizes.** From the two [kernel traces](../../evidence/phase4/packed_kernels.csv) the summed time grew from 436.6 to 944.9 ms for one profiled block per size. Matrix products explain 173.2 ms of the 508.2 ms change, attention 97.9, convolution 81.7 and copies 66.9. Attention took 115.1 ms on the 768 front versus 34.1 on the continuation. Profiling changes timing, and kernel sums omit host work. This identifies costs to investigate, without predicting conversational speed.

## Experiment 41. Does a larger grid help the actual picture?

Measure the same eight starts under the same balanced appearance policy. Compare 640 × 480, 768 × 576, and 768 with the changed attention kernel. Use the same speech and seed. Changing the spatial grid also changes the noise realization. Code the larger crop next to the 640 crop enlarged with cubic interpolation, keeping the model clock and dropping one picture in 25. Compare the uncompressed inputs at common display sizes independently of the private review videos.

In the [geometry comparison](../../evidence/phase4/geometry.csv), moving from 640 to 768 gained a paired median **1.36 MUSIQ points at 640** (7/8 wins) and 0.63 at 512 (6/8). At 640 both portrait medians were positive, +0.83 and +1.40. At constant 768 geometry the new attention changed that score by only +0.11 at 640 and +0.06 at 512. The median phonetic offset and independent landmark lag were −40 ms in all three groups, indicating a one-tick visual lead in this probe. The mean absolute phonetic offset was 45, 35 and 30 ms respectively. These eight starts share **one recording**. Eyes and eyebrows can visibly change with the grid. This is a technical score on two views, with no human ranking, handset playback or guarantee of sharper real features.

## Experiment 45. Is the 768 quality gain repeatable?

Compare the same decoder layout and BF16 attention at 512 × 384, 640 × 480 and 768 × 576 on all eight portrait and recording combinations at offsets +3, +11, +19, +27. Use the new seeds from experiment 39. Normalize the video to 512 for optical flow and mouth measurements. Compute MUSIQ on two common display grids, without a face crop, before compression. Use the same integer seeds, reference, audio and clock. Noise fields at different sizes cannot be identical. Rest between clips differs for thermal reasons. Do not pool the eight pilot starts with the new grid.

Compare each larger size to both smaller sizes separately. For a detail result require a paired median gain of at least half a point at display width 640, at least 24 wins out of 32, positive medians on both portraits and a positive median at display width 512. Check all four recording medians too. For a service candidate, also require no 640 ms half or 1280 ms pair overruns, intact tracking, at least 90% retained median head, shoulder and articulation movement, and at most 5 ms additional mean absolute phonetic lag. Separate clean from difficult starts for motion and timing checks. Flag increases in false openings, failed closure or missed articulation on either group. These are engineering screens. A short, spaced replay with repeated subjects cannot establish a perceptual difference, sustained throughput or time to voice.

**Confirmation.** All three 768 implementations reproduced the same pixels and latents on all 32 starts. The earlier layout missed 63/320 halves. The new layout missed 1/320, as did delayed ownership of the midpoint. The p95 front times were 650.79, 636.39 and 630.44 ms. The two outliers have different signatures. On `call07`, recording 1, offset 3, tick 64, decode took 167.63 ms versus a 114.47 ms median. On `call07`, recording 2, offset 11, tick 64, the deferred arm spent 115.33 ms **outside** the five CUDA stages, versus 9.14 ms median. The collector experiment does not identify the reason for this specific pause. [Replayed frames](../../evidence/phase4/more_agreement.csv) · [Individual windows](../../evidence/phase4/more_times.csv)

| Size | Median per 32 ticks | Front p95 | Worst 32 ticks | Late halves |
| --- | ---: | ---: | ---: | ---: |
| 512 × 384 | 448 ms | 288 ms | 598 ms | 0/320 |
| 640 × 480 | 660 ms | 440 ms | 770 ms | 0/320 |
| 768 × 576 | 925 ms | 636 ms | 1,030 ms | 1/320 |

Every full pair finished within 1.28 s. The half-window requirement still fails at 768. [Matched costs](../../evidence/phase4/grid_cost.csv)

**Neither bigger size passed.** The paired median 640-wide technical image score increased by 1.582 points in going from 512 to 640, with 27/32 wins. Going from 512 to 768 gained 1.392 with 24/32 wins. At 512 display width those contrasts **reversed**, to −0.915 and −1.342. The 640 run kept only 68.7% of clean-recording shoulder motion, and missed active mouth openings 12 times on the stress set versus four at 512. At 768 the clean recording kept 60.8% of the head motion and 56.2% of the shoulder motion. The stressed inputs retained both, with fewer quiet openings (122 vs 172) and one more active miss. [Scores](../../evidence/phase4/grid_images.csv)

A shared integer seed does **not** imply a shared spatial draw. The avatar uses different numbers of random tokens on these grids. Test that alternative explanation directly in experiment 69.

![Same inputs and two portraits, compared to 512 by 384](../../evidence/phase4/sizes.svg)

The median **paired** changes at 640 × 480 differ by portrait. At a 640 px display width, Brick room gained 2.37 technical score points across the paired starts, with a median of only 0.48× head and 0.53× shoulder motion. Studio desk gained 0.78 points with 1.39× head and 0.99× shoulder motion. Counting quiet ticks with a mouth over the threshold, Brick room improved from 143 to 83 while Studio desk rose from 41 to 136. Each denominator is 338. Pooling people before taking a difference can obscure these opposite effects. The pairs share audio, portrait and timing. The new noise control in experiment 69 tests whether the random input can account for some of the mismatch.

## Experiment 69. Does a bigger grid inherit the same motion?

[FreeInit](https://arxiv.org/abs/2312.07537) examines the role of low-frequency structure in initial video noise. [Integral Noise Warping](https://arxiv.org/abs/2411.01212) motivates preserving marginal noise statistics when spatial coordinates change. Here there are no extra denoising passes or motion supervision. Take an existing 512 Gaussian input field and ask if an orthogonal extension makes a 640 or 768 render follow the 512 movement more closely.

**Control.** Use the first and last offsets (3, 27) of experiment 45 on all eight portrait and recording combinations. This is a diagnostic on the same initial conditions. Freeze the 512 draw from all three silent warm-up blocks and all five later blocks for each seed. Omit the first clean image code. Both evaluations of any rewound block must draw exactly the same fresh noise. Confirm all eight source movie hashes against the original runs and verify native higher-resolution controls against all 16 corresponding clips per grid. The 512 draw is private and contains no portrait features. Each resolution still computes the real portrait conditioning and fresh motion locally.

**Intervention.** Write `A` for the separable orthonormal DCT extension from small to large grid in [cosine.py](../../phase4/cosine.py). Given small input `x` and independent high-grid noise `z` use `A x + (I − A Aᵀ) z`. Since `Aᵀ A = I`, projecting back recovers `x`. The covariance is the identity for independent standard Gaussians in exact arithmetic. Check relative error below 0.4% in both bands after BF16 conversion. As an equal-energy control rotate the source noise 180 degrees spatially before lifting. Use identical high-band residuals. This destroys spatial correspondence while keeping the DC component, cosine magnitudes and temporal order. The clean reference and every overwritten history token stay untouched. Run all model trials without the low-resolution video itself as input.

**Decision rule set before rendering.** On the common 512 measurement grid compare the full vectors of head and mean shoulder motion after background subtraction, in pixels per model tick. Require the same usable ticks across all four paths, at least 90% coverage, and compare at the actual retained ticks. For each body region and resolution require the aligned method to reduce median paired vector RMS error to the small clip by ≥10% versus both independent native and rotated controls, win at least 12/16 vs each, and win in median on each portrait. Aggregate the two phases per seed separately. Report motion magnitude and articulation events on the clean and stressed records, sizes and display scores separately, and count every half over 640 ms. Lower motion error alone does not establish natural movement or a better avatar. Keep the experiment 45 image, mouth and service screens for any recommendation.

**Some motion is shared. The motion range still changes.** All 40 native runs matched the earlier stored controls, including draws, pixels and final states. The largest relative projection error after casting was below 0.00168. Every displayed interval was available. In the table below, 1 means the same motion error relative to the 512 reference, and a smaller ratio favors alignment. Count a win at a strictly smaller error. The two entries in each cell compare against native and spatially reversed inputs, respectively.

| Grid | Motion | Median error ratio | Wins of 16 | Seed wins of 8 | Pass both |
| --- | --- | ---: | ---: | ---: | --- |
| 640 | Head | 0.782 / 0.999 | 10 / 8 | 7 / 7 | No |
| 640 | Shoulders | 0.769 / 0.803 | 13 / 16 | 7 / 8 | Yes |
| 768 | Head | 0.770 / 0.796 | 13 / 13 | 7 / 7 | Yes |
| 768 | Shoulders | 0.835 / 0.841 | 12 / 11 | 7 / 6 | No |

Corresponding motion vectors got closer while their amplitude fell. Aligned head and shoulder magnitudes retained 81.4% and 76.8% at 640, 87.8% and 72.3% at 768 in the median of paired ratios. On the larger display the technical score gained 1.38 on 13/16 winning pairs at 640 and 1.17 on 14/16 wins at 768 (median change over *all* pairs). At 512 the changes were −0.03 and −0.17 respectively. Neither size passed all tests.

| Grid and sampling | Quiet openings, screened / stress | Missed speech samples, screened / stress | Full block median / p95 ms | Half-blocks over 640 ms |
| --- | ---: | ---: | ---: | ---: |
| 640 native | 10 / 133 | 0 / 11 | 659.6 / 666.8 | 0 |
| 640 aligned | 0 / 34 | 0 / 11 | 660.8 / 668.6 | 0 |
| 640 reversed | 9 / 106 | 0 / 4 | 660.8 / 666.0 | 0 |
| 768 native | 10 / 75 | 0 / 2 | 925.8 / 934.0 | 0 |
| 768 aligned | 0 / 62 | 0 / 7 | 926.8 / 937.6 | 2 |
| 768 reversed | 3 / 129 | 0 / 7 | 926.2 / 934.9 | 1 |

There were 50 screened and 288 stress quiet samples per row. At 640, just two of eight seeds accounted for 76 of the 109 fewer open samples, and the effect reversed on one. At 768 one seed alone added 15 while another removed 30. The transform preserves the target Gaussian marginal in real arithmetic. It provides a **control for comparing motion across resolutions**, with no clear mechanism for improving the typical picture drawn independently at the larger size. Plan construction and coefficient checks were outside timed rendering. [Matched measurements](../../evidence/phase4/coupling_images.csv) · [Timing](../../evidence/phase4/coupling_speed.csv) · [Projection checks](../../evidence/phase4/coupling_noise.csv)

## Experiment 75. Are spatial coordinates responsible for smaller movement?

Experiment 69 showed weaker motion even after controlling for spatial noise. A fixed stride in position space covers less of the face on the larger grid. [Position interpolation](https://arxiv.org/abs/2306.15595) scales rotary coordinates. [DyPE](https://arxiv.org/html/2510.20766v1) varies the scale over the course of image denoising. Test a two-evaluation analogue of that principle on the 640 × 480 path. This is a motion experiment at supported resolutions. Neither paper establishes the effect in this avatar.

Keep the coupled 512→640 noise, high band, 16 starts, exact prompt, 24 FPS publication sample, solver times and output grid from experiment 69. The [intervention](../../phase4/space.py) scales vertical and horizontal **video self-attention** coordinates by 512/640 during the first step only (primary), both steps or the last step only. Also repeat the unmodified paired 640 render. No scale on the time axis or the cross-modal positions. Use the same policy on the three initial blocks and all generated pairs. Allocate separate scheduling caches for each arm to avoid reusing an earlier rotation. The LTX CPU check on the real BF16 positions verified that only the selected self rotations changed. Test for matching unchanged samples and draw state before scoring.

Require at least 90% paired median head and shoulder amplitude vs 512, at most 115%, smaller absolute errors in both amplitude ratios than the untreated 640 render and no more than 5% higher median vector error for either region. Use the same within-tick comparisons and coverage check as experiment 69. Do not accept fewer open samples in silence at the expense of extra missed active samples vs 512, or higher mean absolute sync offset by more than 10 ms on either screened or stress audio. Also require at least 12 of 16 wins on the large display with ≥0.5 median gain and no greater than 0.5 median loss at 512 vs the small render. Require p95 within 5% of the untouched matched 640 mode, no late halves, and 4:3 throughout. An informative negative result would eliminate a spatial-coordinate-only remedy under this test.

**Reject uniform scaling.** Leaving both evaluations unchanged reproduced the saved matched controls. Scaling the last only lost usable tracking on eight of 16 starts, so the ordinary face scorer could not complete. Count these as failures. An independent coverage pass includes every clip. When scaling only the first, all starts tracked and the 640 technical score rose from 58.07 to 63.51. Direct inspection showed a visibly different person and room. The outer-region error against the untreated 640 image was 60.5 levels. Even the higher technical score cannot justify this.

## Experiment 76. Preserve high spatial frequencies

[FiT](https://proceedings.mlr.press/v235/lu24k.html) studies frequency-aware changes to rotary embeddings in diffusion transformers. Test a separate two-step policy here. In each spatial dimension scale phases for frequencies that complete up to one cycle across the original image. Fade that scaling linearly to identity at four cycles. Retain all temporal and cross-modal phases. Use experiment 75's unchanged seeds, comparisons and rejection rules. [Implementation](../../phase4/space.py) · [Coverage](../../evidence/phase4/rotation_cases.csv) · [Paired results](../../evidence/phase4/space_cases.csv)

| Rotated evaluations | Head ratio | Shoulder ratio | Missed active ticks | False opens | Median score gain at 640 | Wins / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neither | 0.814 | 0.768 | 11 | 34 | +1.38 | 13 |
| First | 0.851 | 0.782 | 2 | 52 | +2.36 | 14 |
| Last | 0.928 | 0.839 | 4 | 68 | +1.12 | 12 |
| Both | 0.815 | 0.697 | 6 | 58 | +1.38 | 13 |

All 64 clips tracked. At the five sampled times on the first recording for each portrait, the gross scene replacement was absent. Outer error was 6.18 levels on the primary arm. Across the four arms block p95 was 666–670 ms, with no late 640 ms **half**. Head, shoulder and score comparisons use the paired 512 images. The last-only change improved amplitude agreement the most but fell short of 90% at the shoulder and doubled false openings versus untreated 640. Neither scaling policy qualifies. Keep the 512 render as the motion reference.

## Experiment 80. Can more movement be recovered in the 640 render?

Try amplifying changes between neighboring video codes after attention, leaving their mean unchanged. A feathered region below the reference mouth starts 52 reference pixels lower. The intervened layers are 8, 10, …, 34. Compare a 25% gain on video self-attention (primary), audio-to-video attention, both and area-matched above controls. Keep the temporal code in the warm history unchanged at each intervened site. Further layers and recurrent transitions can spread the effect beyond the edited area. Keep the 16 paired starting points and all quality checks of experiment 75. [Intervention](../../phase4/body.py) · [Geometry checks](../../phase4/space_report.py)

All 96 paired clips had complete face detection. All 960 half windows met their 640 ms deadline. Pair p95 was 672.6 ms without the edit and 673.8 ms in the primary. The table gives median per-start motion ratios against the corresponding 512 × 384 controls, total errors, and median paired change in the technical score calculated at display width 640. Higher movement only helps here if it approaches the reference while preserving the other measurements.

| Intervention | Head ratio | Shoulder ratio | Missed active | False opening | Score change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 0.814 | 0.768 | 11 | 34 | +1.379 |
| Video, below mouth | 0.869 | 0.738 | 11 | 39 | +1.768 |
| Video, above control | 0.805 | 0.714 | 12 | 42 | +1.470 |
| From audio, below | 0.834 | 0.757 | 12 | 35 | +1.481 |
| From audio, above | 0.815 | 0.648 | 11 | 34 | +1.247 |
| Both below | 0.791 | 0.724 | 5 | 46 | +1.470 |

**Reject all edits.** The video intervention did reduce the median absolute shoulder-ratio error relative to its upper control (0.319 versus 0.351). The median motion ratio still fell below 0.90, and mean absolute sync error on the stress set was 13.3 ms higher than at 512. The combined edit recovered more active samples but also opened during more quiet samples. On the Brick room example at shift 3, gaze and blink state changed around tick 21 even though the mask was below the mouth. A local change inside attention can affect distant pixels. [Images and motion](../../evidence/phase4/regional640.csv) · [Service](../../evidence/phase4/regional640_speed.csv)

## Experiment 101. Can we protect the 768 front from a slow heap scan?

Revisit the exact high-resolution renderer. Its earlier outlier spent 115 ms outside named stages. [Log collection intervals](../../phase4/service.py) and replay one forced pause on matching frames, leaving the other three offsets free of injected work.

**The forced pause is fixable. One ordinary packet still missed.** All 32 paired starts matched the earlier high-resolution output checks. [Packet timing](../../evidence/phase4/wide_service.csv) and [overlap with collection](../../evidence/phase4/wide_trace.csv) distinguish two effects.

| Packet group | Packets per arm | Normal heap | Frozen warm objects |
| --- | ---: | ---: | ---: |
| Forced full scan, median scan / front (ms) | 8 | 145.89 / 759.89 | 0.29 / 614.81 |
| Remaining packets at that offset, misses | 72 | 0 | 0 |
| No injection, p95 front / worst packet (ms) | 240 | 630.41 / 632.30 | 630.77 / 672.48 |
| Forced / ordinary misses | 8 / 240 | 8 / 0 | 0 / 1 |

The one-time median [preparation](../../evidence/phase4/wide_setup.csv) was 136.16 versus 134.64 ms. In the ordinary miss (call07, second recording, shift 3, tick 64), recorded decoder time rose from 115.15 to 172.21 ms. Denoising cost 485.56 versus 486.66 ms and the new heap scan took 0.23 ms. There is no evidence that a scan caused this miss. Nor can a successful injection diagnose the earlier uninstrumented delay. **Reject as a guarantee of 768 service.** Retain the collection instrumentation.

## Experiment 117. How fast is the renderer at the dimensions reported by Avatar Forever?

The [official release](https://github.com/leeruibin/avatarforever) quotes 27.2 FPS at 768 × 512 on an H100, counting the transformer and decoder. Earlier 768 experiments used 576 rows. Run the width and height from the release as a separate diagnostic. Use the same pinned weights, four recordings, two portraits and schedule in three arms of our [streaming harness](../../phase4/published_grid.py). Two include the same frozen adapter. The split arm also changes the information available to the first half. This is a local comparison against our streaming implementation of the cached four-step renderer. The upstream full-file pipeline, evaluation set and timing harness differ. There is no modification to the supported call shapes.

**The split renderer passed both timing tests. Neither two-step variant passed the quality checks.** Each arm had two panels of 16 short starts. Each start had five measured 32-tick blocks. We spaced the starts of successive blocks by 4.2 s and excluded the spacing from active time. The rate is 32,000 divided by the mean active milliseconds per block. We checked the model hashes, seeds and noise across all three arms. No thermal counter changed.

| Local schedule | Active ticks/s, primary / repeat | Combined median / p95 ms | Late requests | Peak allocated, GiB |
| --- | --- | --- | --- | --- |
| Four steps, whole | 20.77 / 20.77 | 1,541 / 1,543 | 160 / 160 | 43.75 |
| Two steps, whole | 32.69 / 32.72 | 978 / 981 | 0 / 160 | 43.76 |
| Two steps, split | **39.37 / 39.35** | **812 / 821** | **0 / 320** | 49.14 |

Whole requests must finish inside 1,280 ms. The split spends a median 539 ms at the front and 273 ms at the back against two deadlines of 640 ms. The slowest front took 590 ms. Across both panels the combined rate was 39.36 ticks/s. Leaving out any recording kept it above 39.33. The central 95% of all four-recording resamples spanned 39.30–39.43. This measures how these recordings influence the rate on this particular machine. It excludes run-to-run variation, host changes and time between requests. We do **not** display 39 frames per second.

| Local schedule | Median paired shoulder ratio | Active misses / 922 | Missed endings / 136 | Sustained opening, s | Mean absolute lag, ms |
| --- | --- | --- | --- | --- | --- |
| Four steps, whole | 1.000 | 48 | 10 | 9.60 | 35.00 |
| Two steps, whole | 0.795 | 51 | 15 | 6.32 | 38.75 |
| Two steps, split | 0.581 | 49 | 15 | 6.60 | 31.25 |

The split reduced missed active samples by nine in the primary panel but added ten on the repeat. It also added three misses at onset across both panels. Even a favorable +0.76 median paired change in MUSIQ does not satisfy the motion or speech criteria. Landmarks and displacement use the common 512 × 384 measurement grid with padding. MUSIQ uses eight shown frames per clip at original resolution. These proxy measures cannot establish naturalness. The next check measures motion directly on the unpadded images.

[Service per block](../../evidence/phase4/raster_times.csv) · [Matched scores](../../evidence/phase4/raster_scores.csv) · [Aggregation and checks](../../phase4/raster_report.py) · [External protocol](../../phase4/notes/comparison.md)

## Experiment 120. Can the renderer hold the model clock without extra rest?

A five-block sample with pauses between blocks can hide heat or accumulating lag. The [continuous check](../../phase4/sustain.py) measures a single renderer over 81.92 seconds at each of three sizes. Every request has an absolute deadline. A waiting second half may start as soon as its **own** 23 ticks are provided. Earlier finishes never change the clock, and late work reduces the next call's budget.

The same private waveform repeats after 192 ticks. Only the first 160 model ticks are a pixel equality check. The remaining time tests the workload on that same recording. The renderer returns RGB before publication and the 24 FPS cap.

**No missed deadlines in 384 requests.** At all three sizes the first 160 model ticks reproduced the original private RGB digest. GPU thermal slowdown counters stayed unchanged. The largest start error from the absolute release clock was under 0.29 ms. The following times include that start error. Peak memory is PyTorch allocated memory.

| Output size | Requests | Median finish | p95 | Worst | Slowest margin | Peak GiB | Active ticks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 384 | 128 | 219.5 ms | 280.6 ms | 301.4 ms | 338.6 ms | 44.4 | 72.77 |
| 640 × 480 | 128 | 324.3 ms | 431.0 ms | 464.6 ms | 175.4 ms | 47.1 | 49.06 |
| 768 × 512 | 128 | 400.7 ms | 547.1 ms | 585.4 ms | 54.6 ms | 49.2 | 39.60 |

At the primary size the last group finished at wall time 81.55 s. The input clock requested 25 ticks/s. Active rate divides the ticks rendered by time in service only. It excludes gaps between releases, the initial renderer prime (8.67–9.10 seconds across sizes), model loading, encoding for the call and transport. The 24 FPS display cap did not enter this timing test. A 54.6 ms margin on one replay leaves limited room for other work. The articulation and movement failures in experiment 117 remain.

[Release and finish times](../../evidence/phase4/sustained_calls.csv) · [Memory, match and thermal checks](../../evidence/phase4/sustained_jobs.csv) · [Recompute](../../phase4/sustain_report.py)

## Experiment 122. Is the motion deficit an artifact of resizing?

We repeated the endpoint tracking on all 96 original RGB clips from experiment 117. Recalculate the face, chin, foreground and background on the unpadded 768 × 512 frames. Increase site spacing from four to six pixels to keep the same horizontal sampling density. Track at 40 and 320 ms. Compare raw and locally normalized luminance, and apply the exposure-plus-translation calibration on the same body regions. This is a second measurement of the same inputs. It cannot turn experiment 117 into independent replication.

[Unpadded flow](../../phase4/span.py) · [Calibration and observed displacements](../../evidence/phase4/raster_motion.csv) · [Comparisons](../../phase4/raster_report.py)

**Both time scales corroborate the motion deficit.** At least 99.19% of sampled intervals were usable in every group. Median absolute error in the normalized synthetic displacement checks was below 0.001 px. On real motion, require common observations in all three arms, average over time per clip and then take the median of 32 paired ratios.

| Compared with whole four-step | Raw ratio, 40 / 320 ms | Normalized ratio, 40 / 320 ms | Lower in how many clips, 40 / 320 ms |
| --- | --- | --- | --- |
| Whole, adapted two steps | 0.866 / 0.728 | 0.842 / 0.713 | 22 / 20 |
| Split, adapted two steps | 0.558 / 0.555 | 0.573 / 0.535 | 24 / 27 |

The two portraits separately retained 56% and 53% at 320 ms in the split arm. Some scenes moved more than the baseline. Inspect the private three-way replays at `review4/index.html#papergrid/1`. Recording 4, call07 at offset 3 is close to the overall longer-interval median. Recording 1 at offset 19 includes both extreme directions on different portraits. The viewer uses compressed video. All numbers above are from the original buffers. This comparison does not establish that people prefer greater movement.
