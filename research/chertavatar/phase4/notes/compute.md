# Where the GPU time goes

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 5. Is the same reference really the same computation?

[Avatar-Forever](https://arxiv.org/html/2608.12107v1) reuses historical context after the first solver step. The first step still revisits the reference. [FIS-DiT](https://arxiv.org/html/2605.11869v1) suggests using a fresh subset of temporal maps to update cached residuals. [SyncCache](https://arxiv.org/html/2606.30849v1) and [AVCache](https://arxiv.org/html/2612.11383v1) motivate checking sensitivity by region and modality. Our [probe](../../phase4/reuse_probe.py) leaves every layer active. It compares the outputs of the video MLP and video-to-text attention in each of 48 blocks on six windows of each of eight input cases. A silent reference pass fixes a per-portrait baseline. An identical repeat must match exactly. Compare reference change to recent history and new motion. All methods predict the **first two** reference maps, either from calibration alone or with residuals from the last one or two fresh maps at the same spatial cells. Report normalized RMS and exact matches. Exclude the identical quiet repeat from prediction quality. Errors on cached rows are not evidence of speed or visible quality.

Use the first two cases only to choose any approximate reuse band. Verify on the rest, keeping all self-attention, audio cross-attention, recent motion and active rows live. Compare actual rendered outputs and p95 service before recommending any skip. A layer can be highly predictable and still be cheaper to recompute. A change to causal state needs a separate interruption test before use.

**Eligibility set before collecting probes.** The two design cases are the same utterance on both portraits. Limit each candidate module's maximum relative error over their ten non-control windows to 0.05, on the two withheld anchor maps, separately for zero, one or two fresh maps. Keep layers 0, 24 and 47 live because of sampler hooks. This threshold is an engineering screen. Record the maximum transfer error on the other three utterances and the fraction exceeding 0.05. The other utterances share the portraits. Even a small local error can amplify over layers. Only adopt the approximate variant if it reduces median service and p95 at least 3% in a matched rerender, meets every deadline, retains at least 90% of speech, head and shoulder excursion, and does not increase false openings, drop active words, increase median sync error by over 5 ms or raise either first-word or 800 ms shape error by over 5%. Require no rise over 5% in peak seam steps. Compare against the **fast** path.

**What survived a change of recording?** The first two reference maps never repeated exactly in the 30 non-calibration windows from the other six cases. Median prediction error with a static anchor was 15.2% on the MLP and 11.2% on the text branch, compared with 65.5% and 75.1% change on active maps. In the design pair the 5% criterion selected 22 static locations, 17 using one fresh map and 18 using two. Across the other cases, 7 of 660, 0 of 510 and 6 of 540 predictions in these sets respectively exceeded 5%. The single fresh map is the only option to advance to the rendering test. Gains on 17 locations need to pay for calibration, concatenation and kernel size changes. [Layer results](../../evidence/phase4/responses.csv)

**The cost of actually using the prediction.** Reusing these maps stored 102 MiB of tensors and took a median 554 ms for the initial probe. With the same 32 inputs and all 158 timed blocks per method, p50 / p95 fell from 468.25 / 480.57 to 467.37 / 479.54 ms. No deadline was missed. The medians saved about 0.2%, well short of 3%. Lower approximation error local to a layer does not pay for gathering, concatenating and copying the partial tensors. This timing includes the whole renderer. It does not identify how much each of those operations costs.

The reuse version cut open samples from 26 to 13 on the screened inputs and 124 to 118 on stress inputs. On the latter it raised first-word aperture error from 0.07883 to 0.08290 (+5.2%) and the brightness step from 0.07814 to 0.08329 (+6.6%). Median paired technical score moved by −0.082. Reject the extra reference bank. The acceptance test is for all metrics together. [Paired rendering results](../../evidence/phase4/screen_cases.csv) · [Initialization details](../../evidence/phase4/screen_calibration.csv)

## Experiment 9. What could pay for the higher resolution?

The [earlier profile](../../phase3/notes/compute.md#what-changed-on-the-gpu) attributed 176.9 of 457.3 ms to **all** matrix products. Erasing every one of those kernels in that capture would leave 280.4 ms of other measured work. This gives a 1.63× ratio of summed kernel times, an optimistic illustration for one block. We can only affect part of it. A tenfold or hundredfold end-to-end claim would be unsupported.

[Q-DiT](https://arxiv.org/html/2406.17343v1) motivates accounting for the activation distribution as sampling progresses. Here we [convert activations per token](../../phase4/quantize.py) and use per-output-channel weight scales on the video MLP. Each projection uses the [PyTorch 2.7.1 SM90 rowwise kernel](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/RowwiseScaledMM.cu). The second activation conversion optionally includes tanh GeLU. Test the unchanged module, a BF16 GeLU epilogue, FP8 with separate or combined GeLU, fast accumulation, and expansion-only or contraction-only conversion. All paths include biases, both projections, activation costs and BF16 output. We leave audio, normalization and attention alone.

Start at 768 × 576, the resolution most at risk of missing its 640 ms front deadline. Repeat at 512 × 384. Use the [same four forwards](../../phase4/matrix_probe.py) of a real speech block in transformer layers 4, 22 and 42. Capture independent CUDA graphs and time shuffled batches of nine graph replays in twelve rounds. Require the full BF16 reference to exactly reproduce the live tensor, finite stable replays and no thermal slowdown. Report per-layer and per-pass relative L2 error and median batch service. Screen for at least 10% lower total median MLP time and maximum relative error at most 8%. This deliberately loose local error bound qualifies an **experiment**. The complete clip, speech, motion and deadline tests remain essential before accepting any precision change.

**The isolated result.** The values below sum twelve medians (three layers, four passes each). A speedup here is specific to these matrix operations. The relative L2 column is the worst case over those twelve pairs. All 24 BF16 references reproduced exactly. None of the other methods was exact. [Per-input numerical test](../../evidence/phase4/matrix_result.csv) · [2,016 shuffled observations](../../evidence/phase4/matrix_times.csv)

| MLP | 512 ms | 512 speed | Worst relative L2 | 768 ms | 768 speed | Worst relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4.604 | 1.00× | 0 | 10.213 | 1.00× | 0 |
| BF16, fused epilogue | 4.370 | 1.05× | 0.31% | 9.816 | 1.04× | 0.31% |
| FP8 expansion | 4.045 | 1.14× | 2.78% | 9.488 | 1.08× | 2.74% |
| FP8 contraction | 4.019 | 1.15× | 3.03% | 9.024 | 1.13× | 2.98% |
| FP8, separate GeLU | 3.720 | 1.24× | 4.11% | 8.825 | 1.16× | 4.03% |
| FP8, combined GeLU | 3.490 | 1.32× | 4.11% | 8.265 | 1.24× | 4.03% |
| FP8, fast accumulation | 2.855 | 1.61× | 6.84% | 7.266 | 1.41× | 6.96% |

**Whole-clip test.** Compare combined GeLU with and without fast accumulation to BF16 on all 32 paired 512 starts. Use the same frozen weights to prepare temporary FP8 values at layers 4 through 43 except 24. The three sampler sites and the first and last four blocks stay in BF16. Score the two numerical settings independently against the original control. Apply the 3% speed and speech checks in experiment 5, require at most 5% more brightness change, preserve at least 95% of edge strength and limit the native technical score drop to 0.5 at the median and on both portraits. Count late halves, show drift in motion and both crop-size scores, and report memory including the simultaneous comparison graphs. No rollback or live path can mix state from different renderers.

**Full clips.** Both FP8 variants missed zero out of 316 half deadlines, as did BF16. The H100 held all three graph families for the comparison. The first multi-graph attempt ran out of memory. Sharing the immutable text bank, releasing unused allocations at capture and enabling expandable segments allowed it to run. Peak measured tensor allocation on the paced clips was 60.3 GiB. A peak for one renderer under production traffic remains unmeasured.

| Video MLP at 39 sites | Block p50 / p95, ms | Native MUSIQ change | Wins | Screened median / worst join neighborhood | Stress false opens / missed speech | Stress absolute offset median / mean, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 466.4 / 475.6 | – | – | 2.37 / 4.27 | 124 / 5 | 0 / 18.3 |
| FP8 | 449.2 / 455.5 | +0.274 | 21/32 | 2.76 / 5.51 | 127 / 7 | 0 / 18.3 |
| FP8 fast | 444.9 / 450.3 | +0.600 | 29/32 | 2.83 / 5.22 | 121 / 4 | 20 / 20.0 |

The faster variant saved 21.5 ms at the median. The offset detector works in 40 ms increments, so a median of 20 can result from averaging the middle two values. The join measure takes the maximum mean absolute luma change in nine neighboring steps and then the maximum across joins in a clip. It is sensitive to movement. The 5.22 event was **after** the join, where the immediate change was 2.39. A score increase is compatible with more motion or more artifacts. Both FP8 variants fail the original thresholds. [Matched measurements](../../evidence/phase4/screen_cases.csv) · [Costs](../../evidence/phase4/screen_speed.csv)

## Experiment 19. Which precision changes are carried into the next block?

[Q-ARVD](https://arxiv.org/html/2605.21072v1) studies propagation of quantization error over autoregressive frames. [6Bit-Diffusion](https://arxiv.org/html/2603.18742v1) studies block sensitivity, and [AdaTSQ](https://arxiv.org/html/2602.09883v1) studies different precision budgets across diffusion steps. For our two-step model the question is whether letting even one layer use FP8 for **a single restart block** can affect the next **BF16** block.

* Take an unchanged BF16 checkpoint after 96 ticks. Test each of the 39 video MLPs in isolation at the speech restart. Hold the audio and random innovations fixed. Change every MLP back to BF16 for the next block. Compare with an unchanged branch, all 39 sites for one block, and all 39 for two. This diagnostic [computes both precisions](../../phase4/sensitivity.py). Its timings are irrelevant. Require both always-on and always-off controls to reproduce the earlier full trajectory, pixels, latent state and random state on all eight cases.
* Rank layers only with recording 1 on the two portraits. For each portrait and block measure RGB RMS, RMS on the nine fixed mouth cells, RMS of the temporal difference mismatch, and relative latent error. Scale each by the median over individual layers at that position. Use the worst of those ratios. Report how the selection transfers to the six other cases, which share the portraits. The mouth mask stays in place even when the lips move.
* Fit no additional parameters. Keep the eight most sensitive sites in BF16, use static fast FP8 on the other 31, and invert the order for an equal-cost control. Use the same speed and appearance criteria as experiment 9. Distinguish deviation from the baseline from genuine visual improvement. Single-site effects need not add linearly.

### Results from isolated changes

On the six transfers, changing all 39 sites once gave median mouth-region RMS differences of 2.50 during the change and 11.95 in the following BF16 block. The second value was larger in **all six** pairs (1.29× to 6.73×). Latent error rose from 0.044 to 0.130. Keeping FP8 for both blocks gave 10.81 and 0.120 on the second block. This rules out a need for *fresh* FP8 computations to see disagreement grow. It does not prove a visible defect, or tell us if the images got worse.

The ranking reserved sites 4, 7, 10, 12, 13, 14, 16 and 19 for BF16. Compared with reversing the ranking, median mouth error across the individually perturbed sites was lower in six of six transfers on the first block and three of six on the next. Individual sensitivities alone give little confidence about a combined fast renderer.

## Experiment 40. Did preserving eight layers fix mixed precision?

The [matched comparison](../../phase4/efficiency.py) saved 17.1 ms per 32 ticks (468.2 to 451.0). The paired technical image score rose by a median 0.450 on 26 wins out of 32. With the eight least sensitive layers protected it rose 0.292, with 24 wins. On the screened speech recording, the selected eight reduced detected quiet openings from 26 to 23 and retained 90.0% of mouth excursion, close to the minimum. However the worst join rose from 4.27 to 5.59 and the median from 2.37 to 2.70. The equal-cost control also failed. Reject both. The increases in the technical score and the worse temporal joins occurred on the same clips.

## Experiment 57. Can we remove the unused prompt reads?

[DiTCtrl](https://arxiv.org/abs/2412.18597) routes prompts spatially. [ToCa](https://arxiv.org/abs/2410.05317) selectively recomputes tokens. Here the mask is known *before* the forward pass. The alternative quiet prompt cannot affect a query with zero mask. The primary read, latent history and speech stream are always computed. No previous attention output is reused in place of a needed one.

The [routed graph](../../phase4/route.py) gathers only the 3 × 3 mouth locations in each of two latent maps. Apply the same quiet keys and values, interpolate in FP32 and write the 18 results back into their original positions. The index and gain buffers have stable addresses. Skip the entire alternate path when the ordinary profile is already quiet or no group is eligible. Two CUDA graph sets share the projected text bank. On a switch the receiving graph must acquire its own checkpoint. Test the dense reader, gathering alone, whole-read bypass alone, and both. Include the unmodified no-cue renderer to measure the original price of this operation.

On the original 320 measured half-windows, 42 need one group, 24 need two and the other 254 need none. The dense secondary read therefore presents 320 × 384 rows per layer and solver call, while the fixed-shape conditional version should present 66 × 18. This is a count of submitted query rows. The kernel may round up to a tile and the original reader may cost only a small fraction of the block.

Use an eight-start pilot on the first offset. Check both saved control hashes and all five complete arms. Do not infer exactness from algebra. CUDA implementations can choose different floating-point reductions as the query count changes. For a valid exact path require identical raw pixels, noise, final history, prompt schedule and cuts for every applicable pair, no eager fallbacks and no missed deadlines. If the pilot passes, test the four offsets together with new timing order independent of the pilot. Report memory including all graphs, cross-graph copies, per-packet costs by eligibility and the full p50 and p95. Call the change material only with 3% or more saved at both percentiles compared with the dense reader and a benefit on both portraits. This cannot qualify the underlying mouth cue for deployment.

The dense control and packet-only bypass passed the eight-start pilot. The packed reader changed the image and state at every start. The [shape diagnosis](../../evidence/phase4/route_launch.csv) in experiment 60 explains the follow-up and the repaired full replay.

## Experiment 60. Does the split change an attention value?

The small [routing pilot](../../evidence/phase4/route_exact.csv) failed the exactness check. Plain and dense both reproduced eight starts, as did skipping only unused packets. Both 18-query variants failed all eight image and latent comparisons. They agreed with each other on all eight. Six suffixes per conditional treatment changed graphs. All six reloaded their history. This implicates the change in shape. The [pilot](../../evidence/phase4/route_time.csv) median was 489.88 ms for dense and 485.95 ms for skipping whole reads. Neither the 80 tested packets nor the six switches per arm justify a performance claim.

[FlashAttention-2](https://arxiv.org/abs/2307.08691) partitions work across queries. [PyTorch's attention documentation](https://docs.pytorch.org/docs/main/nn.attention.varlen.html) also describes how splitting the K/V reduction can change bits. A short sequence might trigger different scheduling. Do not infer the cause from a kernel name alone. [Observe real queries](../../phase4/row_check.py) at 16 blocks and both solver evaluations on two portraits. With the original weights, only the launch layout changes. Keep the values for 18 selected rows. Compare a repeated dense call, padding to a range of query lengths, a larger logical batch with zero-stride repetition, and forced FlashAttention. Compare the dense repeated output before blaming the gather. Trace selected launches in the first block. An isolated match still has to pass the original complete replay checks.

In [1,536 launches](../../evidence/phase4/route_launch.csv), the dense repeat and the 384-row permutation were exact in all 64 samples. Packing 18 queries together changed 295,803 of 4,718,592 BF16 elements with a maximum absolute error of 0.125. Forcing FlashAttention gave the same count and maximum. The variable-length operator changed 572,005 values at either requested limit. Padding to **65, 96 or 128** rows or broadcasting a batch of **two or six** preserved every observed value. Lengths 64 and 129 both failed. Traces of the 18, 65 and 384 row dense-layout calls show split-KV kernels. Only the launch shape was manipulated. The traces do not identify the number of partial sums or prove which rounding operation changed.

Test the same 18 rows as two 9-query sequences sharing the same keys and values. The microtest repeated queries to change the logical batch. This version has a different nine locations per time step. Keep the failed pilot and measure the full 32 matched starts before accepting even a numerical equivalence claim. Require exact hashes on this build. Treat another GPU or attention backend as untested.

### Two nine-row reads

All 32 [matched starts](../../evidence/phase4/route_exact.csv) per method had the same full RGB, visible crop, source noise and final latent digest as their designated control. This includes the one offset from the pilot. The other 24 starts are new to this dispatch test. All three CUDA graphs together peaked at 60.85 GiB allocated, with 3.86 GiB incremental allocation and 3.35 s priming for the gathered graph. There were no eager fallbacks or late halves.

| Policy | Secondary query rows | Restores | p50 / p95 per block, ms |
| --- | ---: | ---: | ---: |
| No extra instruction, timing floor only | 0 | 0 | 485.63 / 500.95 |
| Full secondary read | 122,880 | 0 | 491.79 / 508.39 |
| Skip inactive packets | 25,344 | 46 | 491.84 / 502.23 |
| Only the 18 rows | 5,760 | 0 | 488.86 / 505.27 |
| Both changes | 1,188 | 46 | 490.45 / 502.00 |

[Logical query count](../../evidence/phase4/route_time.csv) is per selected layer and solver evaluation, summed over 320 halves. The full read submits 320 × 384 rows. The conditional read submits 66 × 18, **103.43× fewer**. Operators can still work on rounded tiles. Going from the full read to both changes saved 0.27% at the median and 1.26% at p95. The paired median saving across 160 matched blocks was 3.65 ms. All three CUDA paths load the same prompt projections. On 104 unselected suffixes with no switch, the paired median saving was 2.79 ms. On 22 unselected suffixes after a switch it **cost** 3.95 ms. The 24 selected suffixes after a switch cost 5.67 ms more. Changing graphs calls the restore path and loses some reuse. The groups differ by cue and location, so these differences include other effects. No treatment reached the 3% service threshold. Do not maintain two extra graphs in the demo for these savings.

## Experiment 99. Can one matrix multiplication supply three projections?

[PyTorch’s packed projection example](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html) applies when query, key and value share their input. Test it on [actual video rows](../../phase4/matrix_probe.py) with frozen weights, preserving the activation shape of each half. Leave cross-attention and sampler-hooked layers alone.

**The projection outputs match, but rearranging them costs more than packing saves.** All four methods matched every Q, K and V tensor at 12/12 sites per resolution. Summed medians for the sampled projections are in milliseconds.

| Width | Three BF16 calls | Packed K/V views | Packed Q/K/V views | Packed, then contiguous |
| --- | ---: | ---: | ---: | ---: |
| 512 | 1.659 | 1.625 | 1.559 | 1.971 |
| 768 | 3.725 | 3.636 | 3.632 | 4.516 |

Even leaving the three outputs as views saved only 6.0% and 2.5%. Restoring contiguous outputs increased the cost by 18.8% and 21.2%. The 10% target was missed, so stop at the operator test. The numbers exclude attention, projection weights on other blocks, memory traffic from history and the rest of rendering. [Equality](../../evidence/phase4/projection_result.csv) · [Paired replay times](../../evidence/phase4/projection_times.csv)

## Experiment 104. What does a fresh worker have to do before it can answer?

The original trial recorded a backend load duration but did not partition graph capture or warm-up. Use new worker processes. Start at module entry, after the job lock and Python interpreter launch. Use the original first portrait, seed, PCM and settings. The output must reproduce the exact first block from experiment 91. There is no network, retry, speech service or phone in this clock. [Startup probe](../../phase4/boot.py)

**Startup takes over a minute for every path.** One fresh process per method, with whatever filesystem cache the host already had. The instrumented setup sum begins at the script's import timer. It includes loading and verification, creation of initial history and preparation of the sampler. The backend timers overlap with the load interval and are not added twice.

| Renderer | Setup, s | Of which load / graph, s | First call, first output / complete wall ms | Three repeats, median first output / complete wall ms |
| --- | ---: | ---: | ---: | ---: |
| Native four | 78.53 | 65.52 / 0 | 891.0 / 891.4 | 889.1 / 889.6 |
| Native two | 72.84 | 64.11 / 0 | 543.8 / 544.1 | 540.5 / 541.0 |
| Split two | 80.19 | 63.97 / 5.06 | 358.1 / 565.5 | 290.5 / 478.2 |

Each unsplit output contains all 32 ticks. The split first output contains 16. The sum of split render calls alone was 542.1 ms on first use and 463.4 ms at the repeat median. Wall time also includes restoring the starting state and assembling both halves. This puts an upper limit on the benefit of measuring only internal service time. All 12 starts matched their original RGB, draw state, video code and sound features. Keep the model initialized for calls. A first render with all its input in memory is not a cold call or a caller-to-answer measurement. [Setup](../../evidence/phase4/boot_cost.csv) · [All starts](../../evidence/phase4/boot_repeat.csv)

## Experiment 108. Can a captured decoder protect a high-resolution deadline?

Playback already uses a captured transformer. The [decoder experiment](../../phase4/decode_graph.py) also records both 16-frame decoder paths with [CUDA graphs](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs). Copy the current latent, overlap and color statistics into static storage. Copy the next boundary out so restoring an earlier checkpoint never reads a subsequently reused output slot. Test numerical equivalence and wall time separately.

**The graph reproduced the pictures but did not improve the front deadline.** Across 32 matched starts, each arm reproduced all reference crops, full-frame sequences and latent digests. All 640 halves were below 640 ms. Per-block median / p95 went from 916.20 / 925.81 to 914.65 / 924.09 ms. Front p95 was 629.27 vs 629.28 ms, short of the required 3 ms reduction. The slowest request went from 630.55 to 632.59 ms. The graph adds 706 ms at startup. The shared process reached 50.45 GiB allocated and 67.93 GiB reserved. Median per-start heap preparation was 110 and 111 ms. Neither graph capture nor heap preparation is charged to a render.

Two incomplete attempts exposed implementation errors. First, a digital silence prefix can request a 32-frame decoder pass even though it only hands off the first half. Keep that full interval intact using the ordinary decoder. Second, each new portrait creates a new noise generator. The pinned deterministic decoder checks the architecture, verifies generator state during warm-up and accepts a replacement of the same type on the same device. The completed run includes the warm-up in the call counters. There were 33 initial calls, 28 subsequent whole-interval requests and 100 front plus 161 back graph launches. All reported elapsed times exclude warm-up. Do not change the default decoder.

[Per-stage timing](../../evidence/phase4/decode_timing.csv) · [Output agreement](../../evidence/phase4/decode_proof.csv) · [Startup and memory](../../evidence/phase4/decode_meta.csv)
