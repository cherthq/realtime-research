# Four-step streaming on one H100

**Can we make a video packet replaceable in mid-turn, keep the original four model evaluations, and still render ahead of playback?** For the tested 512 × 384 renderer the answer is yes. Matching the movement of the full-block model is harder. An interruption point changes what the network can see.

[Protocol](phase45/DESIGN.md) · [Keep or reject](phase45/CHOICES.md) · [How to rerun](phase45/README.md) · [Mechanism](phase45/METHOD.md) · [Experiment ledger](evidence/phase45/results.tsv) · [Study tables](evidence/phase45)

This research branch leaves the demo settings and weights unchanged. We adapted [Karpathy's autoresearch loop](https://github.com/karpathy/autoresearch/blob/master/program.md) to video inference. Each proposal has a bounded run, a matched control, a recorded decision and a reason to stop. The study includes rejected changes, incomplete runs and hardware limits. The paper and public implementation of [Avatar-Forever](https://github.com/leeruibin/avatarforever) are the starting point.

For the later timing, eye, mouth, color and resolution checks, see the [follow-up results](phase45/FOLLOW_RESULTS.md) and [reproduction guide](phase45/FOLLOW_RUN.md).

## Rendering the same work faster

![Full blocks and replaceable halves with four steps, H100](evidence/phase45/speed.svg)

A source tick lasts 40 ms. The display clock presents 24 distinct frames per second. The worker computes 32 source ticks at a time. The split version can replace an **unsent** second packet at tick 16. Each packet must finish in 640 ms. Rendering 32 ticks faster than 1.28 seconds on average can still fail that test.

| Matched comparison | Blocks | Baseline median | Optimized median | Matched RGB and end state |
| --- | ---: | ---: | ---: | ---: |
| Whole block, ten portraits | 120 | 899 ms | 441 ms | 120/120 |
| Whole block, eight transfer portraits, quiet host | 192 | 906 ms | 436 ms | 192/192 |
| Replaceable halves, eight transfer portraits | 192 | 1,712 ms | 741 ms | 192/192 |

[Discovery](evidence/phase45/paired.csv) · [Four recordings](evidence/phase45/retest.csv) · [Other controls](evidence/phase45/crosscheck.csv) · [Individual timings](evidence/phase45/timings.csv)

The optimized split renderer ran **2.31× as fast** as the eager split (portrait bootstrap interval 2.30–2.34×). Its front and back p95 times were 492 ms and 358 ms. We checked equivalent outputs before comparing speed. Switching from a 32-tick renderer to two 16-tick packets changes the computation. Pixel equality holds within each comparison. Service times include synchronized RGB readback. Model loading, graph capture, external scoring and transport are outside that clock.

The first mixed whole-block comparison overlapped with CPU scoring. Its eager path missed 15 of 192 deadlines. We ran the [same inputs again](phase45/BENCHMARK.md) without that scoring. The eager p95 went from 1,331 to 939 ms and it missed zero deadlines. Optimized p95 was 446 ms and 443 ms respectively, with zero misses. Both repetitions retained a median speedup of 2.08×. Other host work is a plausible confounder. These two runs do not isolate CPU contention as the sole cause of the slow tail.

The baseline matters. Against the stock prompt-cache run on the same 120 starts, the whole-block gain was 1.98×. The optimized split clock should be compared with the eager four-step split. The prior [two-step result](PHASE4.md) used an adapter. More steps for otherwise comparable work can cost more than that deployment.

### Why pin the GPU allocation policy?

When the study monitor restarted, one run changed the first frame block before the treatment activated. We kept it as a [failed pairing](phase45/RESTART.md). For the first 25 blocks of the same untouched input, the default allocator reproduced all 25 outputs of the slow run and none of the approved control. Expandable GPU memory segments recovered all 25 approved outputs. The median first-packet decoder cost changed from 250 to 71 ms, the denoiser stayed near 358 ms and the reserved footprint fell from 76.78 to 73.74 GiB. The mismatched 30-minute run missed nine deadlines. This is a reproduction condition, so the ratio between these *different* outputs is excluded from our acceleration claims.

[Allocation and image controls](evidence/phase45/allocator.csv)

### Does the gain survive at a larger size?

At **768 × 512** we had to release the text projection cache to fit both implementations on the test H100. All 24 paired blocks on two development portraits matched exactly. Median time fell from 1,550 to 887 ms (1.75×), taking the number of full blocks above 1,280 ms from 24 to zero. That is the paper's raster shape, wider than the demo. The rates of 20.64 and 36.07 source ticks per second exclude cooling pauses. They cannot be ranked as end-to-end FPS.

The **4:3** tests ask a stricter question. Can a new piece of interruptible video be ready every 640 ms? We held the audio, two development portraits and four evaluations fixed. With no prompt projection cache the p95 for a first packet was 466 ms at 512 × 384, 686 ms at 640 × 480 and 1,008 ms at 768 × 576. Both larger sizes missed 24 out of 24 front deadlines. At 640 the complete pair still took only 1,094 ms at the median. Its faster second packet hides the late first packet in an average. At 768 × 576 all 24 pairs also exceeded 1,280 ms.

A full-bank 640 attempt ran out of GPU memory on opening the second portrait. A different initialization ran out at the second block. Rebuilding one bank matched all 24 RGB and state comparisons at 640 but missed 23 of 24 front deadlines. These results are from a single GPU and include device readback. They do not set a universal resolution limit.

[Geometry and service](evidence/phase45/geometry.csv) · [Matching states](evidence/phase45/grid_matches.csv) · [Conditions](phase45/BENCHMARK.md)

### Long continuous movie control

The [separate offline comparison](phase45/BENCHMARK.md) used the same 2,001-tick input on six Chert configurations and the two upstream release settings. The unmodified release script stopped before inference because its required loras argument was missing. A private copy added the upstream library's explicit empty tuple. All resulting movies were decoded and evaluated. Only the native 512 × 384 run survived the unpaced thermal check. We censored the other seven clocks even when the media passed. Those clocks cannot support a sustained speed comparison. Chert's whole renderer matched all 63 decoded tensors **before** video compression and outgoing model states at each of two resolutions, including the opening and partial ending.

| Path | MUSIQ | Mean absolute offset | Range of signed offsets |
| --- | ---: | ---: | ---: |
| Chert whole 512 × 384 | 65.87 | 5.7 ms | −40 to 0 ms |
| Chert split 512 × 384 | 65.78 | 0 ms | 0 to 0 ms |
| Chert whole 768 × 512 | 59.07 | 40 ms | −40 to −40 ms |
| Chert split 768 × 512 | 59.13 | 40 ms | −40 to −40 ms |
| Upstream 768 × 512 | 61.62 | 97.1 ms | −80 to 200 ms |
| Upstream fast + cache 768 × 512 | 59.81 | 85.7 ms | −40 to 200 ms |

Seven of eight 10-second sections per movie were scorable. The ±120 ms controls produced a median difference of 240 ms. The decoded audio had zero measured constant delay relative to the original. No movie showed an exact repeated pair or a dark frame by the stated thresholds. The upstream default scored higher on still-image quality than our variant at its resolution. The prompts and conditioning implementations differ. One repeated input, a 40 ms measurement grid and a single portrait cannot establish which model people prefer. A zero estimated lag at this resolution does not guarantee simultaneous lip movement on a device.

[Clock eligibility](evidence/phase45/movies.csv) · [Media checks](evidence/phase45/films.csv) · [Image sections](evidence/phase45/film_images.csv) · [Alignment controls](evidence/phase45/film_sync.csv)

### Sustained playout after warm-up

We repeated all four Chert paths below with **one release every 1.28 s** after opening. All four repetitions passed the thermal check and reproduced their own earlier 63 video tensors and 63 model states exactly, including the three opening blocks. Each run used the same one 80 s recording and one portrait. Each steady part finished all 60 blocks by the scheduled deadline.

| Four-step path | Resolution | Three opening blocks | Steady median | Steady p95 | Minimum slack to next slot |
| --- | --- | ---: | ---: | ---: | ---: |
| Original whole | 512 × 384 | 2.54 s | 884 ms | 888 ms | 293 ms |
| Accelerated whole | 512 × 384 | 2.55 s | 438 ms | 442 ms | 765 ms |
| Accelerated split | 512 × 384 | 2.58 s | 741 ms | 748 ms | 474 ms |
| Accelerated whole | 768 × 512 | 4.02 s | 868 ms | 870 ms | 311 ms |

For the interruptible execution, p95 packet costs were 445 ms and 304 ms. No individual packet exceeded 640 ms. The 2.02× ratio at 512 × 384 compares medians for the same whole-block computation. These are production costs for a known input after graph setup. The schedule permits idle time between blocks, and it leaves no evidence that a phone will receive its first word in 438 ms.

[Release timing](evidence/phase45/paced_movies.csv) · [Unpaced vs paced hashes](evidence/phase45/paced_matches.csv)

### A clock effect in the upstream baseline

![Absolute lip timing along an 80 second sequence](evidence/phase45/alignment.svg)

Four latent video codes initially cover 25 ticks. Subsequent groups cover 32. In the pinned [upstream helper](https://github.com/leeruibin/avatarforever/blob/de4deb6a55c9567a17dad58d67390fe089993630/packages/ltx-pipelines/src/ltx_pipelines/utils/autoregressive.py#L33-L56), sound is divided in proportion to the number of codes seen. At boundary k the sound endpoint is ceil(2,001 × k / 251), while the visual endpoint is 8k − 7. The first chunk has seven more audio ticks than emitted frames. That lead shrinks along the movie. An intact audio file can still influence the wrong part of the video.

We [changed only those boundaries](phase45/ANCHOR.md) within a cached, fixed-prompt upstream comparison. All four variants used identical cooling breaks. The repeated control reproduced the earlier movie byte for byte. A positive offset indicates that the mouth movement came later than the sound.

* On the initial portrait, the original allocation moved from −40 to +200 ms across seven measurable sections. Preserving the seven-tick lead until the final partial block held the estimate at −40 ms throughout. There was still a one-tick error. Mean MUSIQ fell by 0.44. The zero- and five-tick alternatives also reduced the span to 40 ms with losses of 0.59 and 0.49.
* On the second portrait with a new seed, the stock path again moved from −40 to +200 ms. The seven-tick correction stayed at −40 ms in all seven scorable windows. MUSIQ fell by 0.34. All three fixed leads reduced the span. Both portraits use the same audio, so the replication controls for the initial appearance and draw only.
* This intervention is a test of the cause of a **drifting** offset on the offline path. It does not correct a persistent playback offset on a phone. The Chert streaming path was already measuring audio positions in fixed ticks. There is no new streaming gain to add to the renderer speedup.

[Initial comparison](evidence/phase45/anchor.csv) · [Injected controls](evidence/phase45/anchor_lag.csv) · [Second comparison](evidence/phase45/second.csv) · [Second controls](evidence/phase45/second_lag.csv)

### Where the speed comes from

The [implementation](phase45/METHOD.md) reuses the phase 3 graph machinery for all four noise levels. Keep the projections needed for the committed prefix independently at each level. Capture repeatable shapes once. Share the allocation pool only inside a strictly ordered packet. Eager execution, cancelled work, deferred writes and a fresh replay check different failure modes. A checkpoint cannot restore a packet already shown to a caller.

We also tested approximate reuse. [Keeping the first acoustic computation](evidence/phase45/reuse.csv) cut the whole renderer from 451 to 379 ms in an exploratory run. Its average error after playing forward was roughly eleven times the single-block error. We rejected it.

The 100× target would require a 32-tick block in about **9 ms** against the measured whole baseline. The [measured matrix shapes](evidence/phase45/arithmetic.csv) imply 39.6 trillion operations just for feed-forward projections on current visual positions. Even granting the [H100 SXM peak with sparsity](https://www.nvidia.com/en-us/data-center/h100/) to those operations gives 20 ms, before attention, audio, decoding or memory transfers. This sanity check applies to these dense matrices and this execution plan. It does not bound a changed model or algorithm.

### What still costs time on the GPU?

We recorded [kernels](evidence/phase45/profile4.csv) on two individual blocks per size, keeping the timed service runs separate. The replay verified all six outputs per size. Among front-packet kernels, names beginning with `nvjet_tst_` accounted for about 192 ms at 512 and 301 ms at 640. Attention kernels took 56 and 110 ms. Convolution kernels took 45 and 74 ms. At 640 the corresponding measurements for the back packet were 153, 53 and 58 ms. These sums can include concurrent operations and profiling overhead. The 512 run used resident projections for all prompts, while the 640 run recomputed them. Do not attribute the whole difference to image area or identify a mathematical operation from a compiler-generated symbol.

### Keeping one projected prompt in GPU memory

The network alternates between listening, onset and speaking prompts. Rebuilding the projections for the active prompt reduces peak allocation by 8.81 GiB. The work occurs at a prompt change, which is why the median alone can be misleading.

| Repeated 48 blocks, two portraits | Allocated peak | Locked host bank | Median | p95 |
| --- | ---: | ---: | ---: | ---: |
| All projections on GPU | 60.39 GiB | 0 | 740 ms | 748 ms |
| Rebuild the active prompt | 51.58 GiB | 0 | 740 ms | 795 ms |
| Transfer later layers during generation | 53.64 GiB | 10.12 GiB | 747 ms | 808 ms |

Every output and the ending state matched for each start. On the initial 20-block workload the rebuild version took 46 ms longer at the median. Keep the full bank for speed when it fits. Use the smaller bank for capacity tests. Reject loading all four levels from the host at a switch. Its slowest first packet took **4.23 seconds**. Reported peaks count allocated tensors. Memory reserved by the allocator is higher and neither number is a multi-user capacity estimate.

[Allocation and transfer](evidence/phase45/storage.csv) · [Paired verification](evidence/phase45/storage_proof.csv) · [Cancel and restart](evidence/phase45/storage_abort.csv)

### Moving a transfer past the GPU wait

Putting a copy on another CUDA stream was insufficient. A device-wide synchronization after prompt selection blocked the renderer until the copy finished. [Starting the copy inside the first solver evaluation](phase45/OVERLAP.md), with an event checked before each later level, preserved **192 of 192** output and final-state matches.

At 640 × 480 with one level kept on the GPU and [packed decoder borders](phase45/CATALOG.md), the paired median first-packet saving was 59 ms. The first-packet p95 fell from 705 to 639.86 ms. This looks fast enough at p95, but two measured packets still took 687.18 and 640.05 ms. We counted both misses. The longest included a 135 ms decoder call when switching to the first quiet pair. The other two partitions missed three and four packets respectively. No partition passed the size check in this test.

At 512 × 384 the packed decoder itself gave a 694 ms block median, down from 710 ms on 24 matching starts in the same trimmed layout. The separate 48-block copy experiment had no late half. Its first-packet p95 fell from 504 to 440 ms and its full-block p95 from 808 to 743 ms. Median residual time outside the solver and decoder fell by less than 1 ms, missing our 10 ms criterion on that workload. These are matched measurements in separate processes. The estimates have different baselines and cannot be added together.

[Seven comparisons](evidence/phase45/staging.csv) · [Per-block stage intervals](evidence/phase45/staging_times.csv) · [Extra startup qualification](phase45/SHAPES.md)

### Preparing two decoder layouts and one output buffer

Warming both [decoder shapes](phase45/SHAPES.md) checked 55 layouts using synthetic active and silent inputs. That added 2.26 s during setup and reduced the slowest first packet from 687 to 644 ms. Two of 24 still took longer than 640 ms. Both late packets spent at least 15 ms in the final readback and history stage, against 1.94 ms at the median.

We then reused the [single-owner output buffer](phase45/READBACK.md) from the earlier size study. It reserves another 28.125 MiB of locked host memory and took 11.68 ms to allocate. The worker still transfers the entire 32-tick RGB array for each half, then copies into storage owned by the recipient. That final stage peaked at 0.923 ms. Median front time fell from 631 to 627 ms. The maximum fell to 633 ms and all 24 blocks matched RGB and state. The small 7 ms margin motivated a larger test.

Repeating the entire 640 × 480 setup on eight other portraits and four recordings reproduced **192/192** decoded blocks and end states against the trimmed control without a prompt cache. The median cost per pair fell from 1,088 to 995 ms. First-packet p95 went from 678.1 to 631.3 ms and the number over 640 fell from **192 to zero**. The front maximum was 634.674 ms. This comparison tests all four changes together. It includes 49 prompt switches, setup warmed 55 layouts and the optimization held approximately 10.15 GiB in locked host storage. There was a cooling gap between pairs.

[Setup and decisions](evidence/phase45/buffer_setup.csv) · [Packet measurements](evidence/phase45/buffer_clock.csv)

### What if we actually release every 640 ms?

We paced the two half packets at [absolute times](phase45/METRONOME.md), without breaks inside each 30.72 s sequence. Each resolution used four recordings on eight portraits. The times below include waking up. Every block matched the RGB and retained state of that raster's earlier reference.

| 16-tick releases | Blocks matched | Front p95 | Back p95 | Minimum time left | Late |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 384, resident prompt | 192/192 | 491.8 ms | 356.1 ms | 82.28 ms | 0/384 |
| 640 × 480, portraits opened in advance | 192/192 | 631.4 ms | 374.8 ms | **3.17 ms** | 0/384 |

An earlier 640 run stopped after 169 blocks. The device reported another 359,979 microseconds of software thermal slowdown. We excluded the entire run. For the next attempt we [prepared all portraits](phase45/catalog.py) ahead of the graph and checked the thermal counters across preparation and rendering. Generation of the opening states took 24.56 s of work in total, plus the planned cooling intervals. Restoring one took 0.31 ms at the median. The counters stayed flat. We changed the startup process between tests, so this comparison cannot identify what caused the earlier slowdown.

**Keep 512 as the safer split choice.** The 640 first packet has almost no spare time for encoder, scheduler or network work. Neither measurement includes obtaining speech, calling a phone or starting a new conversation during an existing one.

[Checksums compared](evidence/phase45/paced_half_matches.csv) · [Wall clock](evidence/phase45/paced_half_service.csv) · [All deadlines](evidence/phase45/paced_half_packets.csv)

### Do video and audio arrive on time for five minutes?

We paced the split renderer at **one packet every 640 ms** and sent the raw images and the actual waveform to a separate local process. That process consumed 480 samples at a time, checked images on the 25 Hz source clock, held the scheduled frame to limit display updates to 24 FPS, and hashed the displayed image sequence and consumed audio independently of the sender. It compared every 32-tick pair to an earlier [unpaced four-voice render](phase45/MIXED_LONG.md). All eight trajectories used 235 complete blocks (300.80 s each). No pauses or thermal slowdowns occurred inside the timed releases.

* **3,760 of 3,760 packets arrived by their target.** The first half took 445.3 ms at p95 through readback and 453.4 ms through receipt. For the second half these times were 307.6 and 315.5 ms. Receipt includes a check of the raw pixel bytes. The median extra cost was 8.1 ms for each half. The smallest margin on either half was 64.1 ms.
* All 1,880 RGB block hashes matched. No 10 ms audio read missed its next slot (240,640 reads, maximum delay 5.61 ms). No displayed picture check was one source tick late (57,752 updates, maximum delay 4.23 ms). At packet ends we observed at most one queued packet waiting behind the one in use.
* The [clock](phase45/SINK.md) starts from a warmed model. The first dispatch assumes that 16 ticks of audio plus seven of support are available, or **920 ms of sound**. The receiver schedules its first read 640 ms after release. This is a test of sustaining an existing schedule. The time spent waiting for the sound depends on how it arrives. No network, codecs, client drivers or physical devices were involved.

**Half-hour repetition.** The earlier call04 input, random draws and all 1,407 RGB block hashes matched. The receiver got all 2,814 packets with at least 53.4 ms remaining. It checked 43,223 pictures without a 40 ms overrun. **One of 180,096 audio reads** was 10.236 ms late. This was in packet 793, which arrived 330.16 ms before its deadline. Received samples matched exactly. A process can wake up late even when data are already available. The result cannot establish audible playback quality. The late green patches from this portrait still arrive in the video.

[Packet records](evidence/phase45/sink_packets.csv) · [Timing and hash checks by portrait](evidence/phase45/sink_service.csv)

### Recovering some safety margin at 640 × 480

The [vectorized rotation](phase45/ROWPACK.md) grouped two adjacent BF16 channel pairs per thread without altering either rounding operation. All 90 shape comparisons passed. The measured rotary kernel improved by 1.247× on the long shapes. The scale kernel improved by 1.006× and stayed unchanged.

On 24 development blocks the front median fell 3.19 ms. In the paced experiment on eight other portraits, all 192 blocks matched their reference pixels and histories. The median front duration fell from 625.06 to **621.89 ms**, p95 fell from 631.42 to **627.60 ms** and the smallest margin increased from 3.17 to **6.50 ms**. None of the 384 packets missed. This passed the prescribed small optimization test. Six milliseconds still leaves little room for contention. This result applies to the prewarmed image bank. The 512 × 384 configuration is the safer research default.

[Kernel screen](evidence/phase45/pack_decision.csv) · [Paired clocks](evidence/phase45/pack_clock.csv) · [All packet comparisons](evidence/phase45/pack_packets.csv)

### Is the extra detail at 640 worth the smaller margin?

We [rendered the same inputs](phase45/DETAIL.md) again, this time keeping the raw images. At each size the corresponding timed run matched all 192 outputs and states. For a fairer comparison we also generated a third version at 512 with the same shorter decoder support as the large render. That shortened decoder preserved every ending state but changed all 192 image blocks. The paired median change in the 640-display still-image score from shortening the decoder alone was just 0.001.

On eight portraits, the larger renderer improved the median paired MUSIQ score by **1.28 points** (1.00–1.71) when both outputs were shown at 512 and **1.14** (0.35–2.39) when shown at 640. These comparisons use the same shortened decoder. The paired median similarity change was −0.0035 (−0.016 to 0.016), and motion ratios were 0.877, 0.919 and 1.001. The eight-image intervals for movement included 1. The median change in absolute timing discrepancy was zero over whole recordings and +5 ms over per-utterance averages. A 40 ms grid does not resolve a 5 ms individual event.

**Check the mouth during silence.** The original digital pauses provided 61 central ticks, or 2.44 seconds. The larger version spent a paired median of 340 ms longer above the 0.08 gap threshold. The range across bootstrap samples included zero (−40 to 1,360 ms). The mirrored estimate was 300 ms (−40 to 1,460 ms). On portrait 09 the difference was 2,240 ms on the original view. Some of this can be a change of resting expression.

We therefore [checked motion separately](phase45/SIZE_REPEAT.md) on all 53 pairs of points 160 ms apart entirely inside a pause. Six of eight had larger mean changes in lip gap at the larger size, in each orientation. Median paired change was +0.0119 of mouth width (−0.0005 to +0.0166) on the original and +0.0074 (−0.0004 to +0.0181) on the mirror. The more stringent 0.16 gap threshold gave a median difference in open duration of zero on the original. No single threshold settles how the mouth looks. Both small references beat the larger render on at least one prespecified criterion. We retained 512 for interaction.

[Hash and state controls](evidence/phase45/detail_exact.csv) · [Paired metrics](evidence/phase45/detail_metrics.csv) · [All portraits](evidence/phase45/detail_cases.csv) · [Quality criteria](evidence/phase45/detail_decision.csv) · [Pause sensitivity](evidence/phase45/pause_metrics.csv)

### Does the pause finding repeat?

**The initial pause difference shrank in four more runs.** We compared 32 pairs across eight portraits and four new seed assignments. All 768 larger blocks passed the projection check. The new estimate of extra mouth opening above 0.08 during digital silence was **30 ms** (−120 to +460 ms), and the mirrored estimate was 20 ms (−180 to +460 ms). Seed medians in the original view were −20, +300, −60 and −160 ms. Neither view consistently showed higher mean movement inside the pause. The one-frame change in lip gap during speech did increase across all four seeds in both views, by about 0.0025 and 0.0027 of mouth width. A tracker moving more cannot establish clearer pronunciation.

The more reproducible tradeoff was **upper-body movement**. At 640 the net shoulder movement rate relative to 512 was 0.810, **0.867** and 0.826 over 8, 32 and 64 display intervals. The middle estimate had an interval of 0.718–0.933. All four seeds were below one there, and the original source clock gave 0.879 (0.720–0.929). The repeated panel compares the regular 512 decoder with the shortened 640 decoder. The original experiment holds the decoder choice fixed. Noise arrays differ with the grid even under identical seed assignments. These results support retaining the smaller configuration and leave the explanation open.

[All repeated pairs](evidence/phase45/size_panel.csv) · [Strict pauses](evidence/phase45/size_opening.csv) · [Per-seed contrasts and intervals](evidence/phase45/size_effects.csv) · [Checks on the inputs](evidence/phase45/size_manifest.csv)

### Two simultaneous streams

Can a single worker service two 1,280 ms clocks? This [sharing experiment](phase45/SHARED.md) tested only **whole** four-step 512 × 384 rendering. Both portraits were prepared before the first timed release. The worker alternated between independent histories using the same captured model. Swapping state and copying frames were charged. No live media engine, phone, speech service or call admission was involved.

| Two clocks on one H100 | 32-tick blocks | Matched isolated reference | Late | Worst, including queue |
| --- | ---: | ---: | ---: | ---: |
| Eight portrait pairs, simultaneous release | 384 | 384 | 0 | 1,022 ms |
| Same pairs, staggered by 640 ms | 384 | 384 | 0 | 444 ms |
| One pair for five minutes, simultaneous | 470 | 470 | 0 | 1,026 ms |

In the long run the median cost of each dispatch was about 442 ms. The second job waited another 455 ms at the median. Its p95 response from scheduled release to saved result was **900 ms**. The smallest remaining margin was 254 ms. The staggered trial shows how scheduling affects time in the local queue. Waiting 640 ms to start an arbitrary turn could consume that advantage. We measured isolated pairs with known release clocks, not an improvement in caller latency. The 740 ms service cost for two replaceable halves would on average exceed the budget if duplicated serially.

[Service and queue](evidence/phase45/shared_costs.csv) · [Output and memory checks](evidence/phase45/shared_matches.csv) · [Every release](evidence/phase45/shared_packets.csv)

### One interruptible stream and one buffered stream

Can we make one owner interruptible while the other still has a whole block of sound? The first owner can save and restore its key and value bank while the other uses the same graph. The [short pilot](phase45/COEXIST.md) met 36 deadlines and reproduced 24 isolated results. The tightest margin was just 25.1 ms. We attempted 24 consecutive blocks per person. **The hardware thermal counter changed by 10,001 µs on the first pair.** This invalidates the timing of the whole attempt. No assertion about sustained capacity follows.

We then ran a different workload. The two owners remained in memory but the test inserted 10 s gaps between six-block bursts. This added **480 s of gaps** across 491.52 s of concurrent content. All 768 completed blocks matched their isolated pixels and histories. **16 of 1,152 dispatches were late.** The two owners releasing at the same instant accounted for 14 late second packets. Median queue time before those second packets was 270 ms across all simultaneous-release trials. With the buffered owner starting 640 ms later there were two late first packets. The buffered side met all its deadlines. Maximum lateness across both offsets was 77.6 ms.

[Burst and pilot clocks](evidence/phase45/coexist_costs.csv) · [All releases](evidence/phase45/coexist_packets.csv) · [Cache and output checks](evidence/phase45/coexist_matches.csv)

### A reproducible source of slow packets

In the eight burst trials with misses, one dispatch per affected trial took roughly an extra 110–125 ms. In another process, we [timed Python's cyclic garbage collector](phase45/HEAP.md) from the same clock as the dispatches. The same 16 deadlines were missed. All eight unusually slow calls overlapped a full collection. A single full sweep before the timed trials did little to help.

After preparing the model graphs, we explicitly collected once and used [CPython's permanent generation](https://docs.python.org/3.11/library/gc.html#gc.freeze) for objects already tracked at this point. This kept over 438,000 warmed objects out of later scans. Automatic collection of new allocations continued. We restored the collector when the test stopped. The two processes for confirmation ran in reverse order, with the change first.

| Fresh process | Added startup | Full collections during trials | Total full sweep time | Longest overlap in one dispatch | Misses per 1,152 | Tightest margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observe | 0 ms | 8 | 967.6 ms | 139.65 ms | 16 | −82.0 ms |
| Early sweep alone | 91.1 ms | 9 | 1,077.4 ms | 132.46 ms | 15 | −76.7 ms |
| Exclude warmed objects | 79.2 ms | 25 | 10.4 ms | 0.80 ms | 0 | +16.3 ms |
| Exclude warmed objects again | 92.3 ms | 25 | 10.5 ms | 0.84 ms | 0 | +16.6 ms |
| Observe again | 0 ms | 8 | 994.6 ms | 132.51 ms | 18 | −85.5 ms |

All five runs reproduced every one of their 768 control blocks and states. Relative to the two controls, maximum overlap was **175× and 157× smaller** and the total time in full sweeps was **93× and 94× smaller**. These ratios describe the collector alone. Some CPU pauses can overlap GPU work and a delayed call can delay the next one, so subtracting a pause from total reply time would be misleading. Peak allocated GPU memory was 70,123 MiB throughout. The change in host resident memory from the first to the last trial ranged from +0.5 to +18.1 MiB under the intervention, compared with +4.2 to +19.4 MiB for ordinary collection. Frozen cycles can retain memory beyond a call. This experiment applies only to an isolated research process with bounded lifetime. Cooling breaks remain in all five trials.

[Decision](evidence/phase45/heap_summary.csv) · [Per-stream p95 and queues](evidence/phase45/heap_parts.csv) · [Dispatch clocks](evidence/phase45/heap_packets.csv) · [Collector traces](evidence/phase45/heap_events.csv) · [Equivalence](evidence/phase45/heap_matches.csv)

### Does excluding warmed objects help one continuous call?

We [specified a separate decision rule](phase45/TAIL.md) for eight matched five-minute calls with no cooling breaks inside a call. The portrait, speech and packet deadlines were identical within a pair. Both arms logged collections and each ran first on four portraits. All **7,520 packets** arrived in time, with exact pixels and consumed audio and no picture check 40 ms late.

In all eight controls the slowest packet was 332, with a 122–136 ms full collection overlapping its render. Excluding warmed objects cut each call's worst time to receive a packet by at least 110 ms. The median reduction was **119.4 ms** (paired 95% bootstrap interval 110.6–121.8 ms). Median paired p95 changed by just −0.11 ms. Preparing the heap took an extra 119 ms at startup. The largest paired increase across device peak allocation and within-call host memory growth was 8.7 MiB.

**Stop before the longer test.** Of 240,640 scheduled audio reads per arm, one control read was 10.88 ms late on portrait 04. Three reads were 10.51–13.35 ms late on portrait 01 with the change. The receiver already had all four packets, with at least 187 ms to spare before the first read. This fails the limit on late callbacks, even though the few events do not establish whether the change caused them. We cannot infer that a listener heard a glitch or an earlier reply.

[Per-call checks](evidence/phase45/tail_times.csv) · [Paired decision](evidence/phase45/tail_effect.csv) · [Packet clocks](evidence/phase45/tail_packets.csv) · [Collections](evidence/phase45/tail_events.csv)

## What the split changes

The [confirmation panel](phase45/CONFIRM.md) combines four recordings on eight portraits at a new seed. They have appeared in earlier work. Paired intervals resample whole portraits. None of the frame counts represents an independent listener.

* **Still frames.** The four-step split gained 0.69 MUSIQ points (95% interval 0.42 to 1.28) over four-step whole. The DINOv2 crop similarity change was +0.0035 (−0.0001 to +0.0073). The two scores describe appearance. Neither can validate a blink, gesture or conversational response. [Image comparisons](evidence/phase45/pictures.csv)
* **Movement.** Median shoulder speed from net displacement retained 88%, 86% and 86% of whole over 8, 32 and 64 display intervals. The 8-interval measure fell on all eight portraits. That misses the preregistered 95–115% envelope. We also measured motion between seams to distinguish a quieter subject from fewer jumps. [Trajectory changes](evidence/phase45/confirm.csv) · [Interior movement](evidence/phase45/confirm_rhythm.csv)
* **Articulation.** The median shift in first-word miss rate was zero percentage points, with an interval extending up to +9.7 points. Whole and split mean absolute full-sequence SyncNet offsets were 45 and 40 ms. A 40 ms tick limits the interpretation of that small difference. [Early and late speech](evidence/phase45/lips_paired.csv) · [Offsets and injected controls](evidence/phase45/sync.csv)
* **Static timing fixes.** Shifting the acoustic positions by one, two and four ticks on the two development subjects changed mean absolute offset from 20 ms to 40, 60 and 140 ms. A constant offset correction can push other phrases late. [Timing changes](evidence/phase45/delay_sync.csv)

**Timing convention.** Each 40 ms source tick generates a frame. On the 24 FPS display path an interval can span two source ticks. In the short studies, [net movement](phase45/movement.py) divides distance by the elapsed time of 8, 32 or 64 display intervals, about 0.33, 1.33 or 2.67 seconds. At the shortest scale the actual window spans 320 or 360 ms. The [interior](phase45/rhythm.py) and [long-duration](phase45/posture.py) instruments instead use fixed spans of 8, 32 or 64 source ticks (0.32, 1.28 and 2.56 seconds). Some study plans used the nominal source durations for both. The distinction matters for precise comparisons. We kept the original settings throughout.

### Which change cost movement?

A matched [solver comparison](phase45/MATRIX.md) separates the number and spacing of the noise levels, the learned two-step adapter, and the final decoder changes. The measurement uses the shortest window of eight display intervals across eight portraits. Ratios are median paired ratios. Read each row against its own control. Multiplying the medians would give a different result.

| Change | Retained motion | 95% paired interval |
| --- | ---: | ---: |
| Four steps, switch from whole to split | 88% | 66–92% |
| Keep split, switch from four to two evaluations without adapter | 73% | 63–88% |
| Keep two-step split, load the trained adapter | 99% | 94–108% |
| Keep adapted split, add appearance calibration and trim | 99% | 97–100% |
| Combined two-step package versus four-step whole | 59% | 54–74% |

The sampling schedule was the clearest change. The two-step package rendered in 454 ms versus 741 ms for the four-step split in this screen. Loading the adapter on the same short schedule left substantial uncertainty about its own contribution. Both appearance comparisons preserved every ending state while changing every decoded block. The difference of the split effects across schedules has an interval spanning no interaction at each horizon. These observations are about movement proxies, not perceived quality.

[Paired effects](evidence/phase45/matrix.csv) · [Controls and clocks](evidence/phase45/matrix_setup.csv) · [Decoder states](evidence/phase45/matrix_decode.csv) · [Interaction tests](evidence/phase45/interactions.csv)

### Does the movement result depend on the initial noise?

The [repeat experiment](phase45/SEEDS.md) rotated execution order over **four new seeds**. There were 32 paired draws per contrast, across eight people. We combined the four log ratios per portrait before resampling the eight portraits. Each arm produced 768 blocks. No additional person entered this experiment.

| Change relative to four-step whole | 8 display intervals | 32 intervals | 64 intervals |
| --- | ---: | ---: | ---: |
| Split the packet, keep four evaluations | 87.6% (76–90%) | 86.5% (81–97%) | 82.3% (75–97%) |
| Split and use the existing two-step adapter | 58.4% (51–79%) | 55.5% (46–77%) | 58.1% (42–74%) |

With the split fixed, reducing the evaluation count without the adapter gave 75.4% of the four-step movement at eight display intervals. Adding the adapter on that short schedule gave 97.4% of the bare two-step displacement (95.4–102.8%). The strongest systematic loss again came from the schedule. Restoring the four evaluations alone did not recover the full movement range.

Under the two-step adapter the estimated change from whole was **−7.75 short close-and-reopen events** per 30.72 s on the original read and −8.25 when mirrored. With four steps the estimates were −0.25 and −0.50 and both intervals included zero. These events are relative threshold crossings, so less eye activity cannot establish healthier eyes. The interval for sustained partial closure included zero in both comparisons and readings.

[Trial checks](evidence/phase45/seed_setup.csv) · [Motion and face changes](evidence/phase45/seed_effects.csv)

At exactly 320 ms on the original 25 Hz source, the four-step split retained 87.3% (76.3–90.0%) and the adapted two-step retained 58.6% (50.9–80.8%) of whole. That sensitivity check gives the same ordering as the displayed sequence.

### Does the movement loss last half an hour?

![Motion under two sampling methods and over half an hour](evidence/phase45/movement.svg)

We matched [24 half-hour trajectories](phase45/LONG_COMPARE.md) across eight previously studied portraits. Each arm saw the same 56 repeats of a 32-second recording, followed by the same partial repeat. We verified the input and random-generator sequence, all 45,024 source ticks per movie and the display mask. The three arms used **no brightness correction**. This workload tests recurrent generation under repeated speech. It cannot stand in for twelve hours of distinct dialogue.

| Median paired shoulder displacement relative to the four-step whole block | 320 ms | 1.28 s | 2.56 s |
| --- | ---: | ---: | ---: |
| Four steps, split | 97.1% (96–101%) | 95.9% (94–99%) | 98.7% (92–100%) |
| Two steps with adapter, split | 65.3% (47–77%) | 59.7% (39–81%) | 56.6% (43–85%) |

The first comparison retained at least 83% of candidate spans for every portrait and lag. All eight subjects were inside the 95–115% range at 320 ms, six at 1.28 s and six at 2.56 s. The median looked better than in the short trials. The audio and the tracking procedure also changed. These data cannot attribute the difference to elapsed time. In the separate windowed analysis, the four-step split's 2.56 s ratio was 99.4% over cycles 0–3 and 89.5% from cycle 50 onward. Shortening the solver again had the larger movement cost.

On the uniform paired samples the four-step split changed time at low eyelid aperture by +0.19 percentage points and open-mouth silence by −0.39 points relative to whole. The reflected estimates were +0.09 and −0.51. In the 928 densely sampled ticks, the paired median change in sustained partial closure was +20 ms and +120 ms respectively. A difference this sensitive to the view gives us little reason to expect a visible fix for half-closed eyes.

Using the plain four-step split’s first cycle as a common reference, the whole, split and two-step paths respectively spent **425, 581 and 3,365 ticks** below half brightness. Counts using each path's own reference were 424, 581 and 3,354. Two portraits supplied all 3,365 severe ticks for the two-step model. Its lower near-black count than the four-step split (127 vs 165) missed that longer moderate dimming. No arm repeated an entire adjacent sampled picture or recorded a positive increase in late vs warm allocated memory. Compare speed only on the separately paired clock tests.

[Trajectory and exposure](evidence/phase45/long_arms.csv) · [Movement estimates](evidence/phase45/long_ratios.csv) · [Coverage](evidence/phase45/long_displacement.csv) · [Speech and time windows](evidence/phase45/long_windows.csv) · [Eyelids and mouth](evidence/phase45/long_aperture.csv)

### A shoulder can move more for the wrong reason

We first measured motion on both sides of seams, then repeated the test strictly inside packets and with a second tracker matching separated endpoints. The [decoder screen](phase45/MOTION.md) applied a local contrast change over the shoulders while leaving the denoising and saved history alone. On the four-recording transfer:

* Combining pair contrast and the preceding two-code trend raised interior 320 ms displacement by **8.0%** (1.8–10.8%) relative to split. Applying the same change above the subject gave +0.1%. Reversing the direction gave −7.7%.
* Relative to whole, the combination still retained just 91%, 86% and 87% of net displacement. Direct endpoint tracking also showed a shortfall at each horizon. A separate single-decode repeat of the smaller pair-only rule matched all 192 expected outputs and states and had no late packets. Passing that speed test says nothing about whether the movement is enough.
* A second [prompt experiment](phase45/MATRIX.md) changed the number of packets that emphasize the first spoken words. An offline control used the whole block's activity decision on **all 24 blocks**, including decisions that a causal worker could not know in time. The median eight-interval movement ratio was still 0.83. Prompt timing alone did not close the gap.

[Geometry](evidence/phase45/motion.csv) · [Away from seams](evidence/phase45/motion_rhythm.csv) · [Independent tracking](evidence/phase45/endpoints.csv) · [Exact single pass](evidence/phase45/motion_control.csv) · [Prompt matching](evidence/phase45/cue_sequence.csv) · [Prompt effects](evidence/phase45/cue.csv)

The [opening posture test](phase45/POSTURE.md) tried to recover longer movements. With 20% contrast against the opening position the upper tail of midpoint transition errors increased by 33% and 55% on the two development subjects. No setting passed both subjects. [Posture results](evidence/phase45/posture.csv)

In a [further test](phase45/IMPULSE.md), we changed the denoiser's estimate of the clean motion at the shoulders in the first two solver steps. The reference reproduced every image and state in 48 blocks. Giving more weight to differences **within** a packet raised interior movement 6.7% and 31.9% on the two development subjects. The second portrait lost 0.7% over 32 display intervals and spent an additional 240 ms with partly closed lids, beyond the 200 ms limit. Comparing with the preceding two codes instead cost 4.3% interior movement on the first portrait. None of eight changes qualified for transfer.

[Interventions](evidence/phase45/impulse.csv) · [Paired checks](evidence/phase45/impulse_setup.csv) · [Selection](evidence/phase45/impulse_rank.csv)

We also tested [two temporal filters](phase45/SWAY.md) on the visual codes entering the decoder. They carried a running reference across packets while leaving the denoiser state unchanged. Zero strength reproduced each of the 48 baseline blocks and the stored history. The slower 0.25 variant gained only 0.6% in the weaker portrait's interior movement metric. The faster 0.50 variant recovered at least 3.1% in the same metric, at the cost of up to **28% more error at the joins**. Neither qualified. This multi-decode screen provides no serving-time estimate.

[Motion by subject](evidence/phase45/temporal.csv) · [Replay checks](evidence/phase45/temporal_matches.csv) · [Decision](evidence/phase45/temporal_rank.csv)

### Why eye steering is off

The corrected [eye probe](phase45/EYES.md) reads frame-rate video decoder features. We discarded the initial capture because it sampled the mouth. The repeat reproduced 48 training blocks and 48 separate test blocks, including the saved states. It tracked aperture with correlations of 0.715 and 0.766 on the two unflipped test sequences. At the chosen threshold the first person's recall was 52%, and the second person's precision was 69%. Only one of four portrait and orientation combinations passed every gate. An intervention driven by these predictions could miss slow closures and change intentional blinks. No automatic eye editing was enabled. [Both orientations and time-shifted controls](evidence/phase45/aperture.csv)

### A quieter mouth can come with worse eyes

During packets containing only digital silence, we strengthened the difference between quiet and speaking text at the mouth in [four layers](phase45/REST.md). Each change affected 44 of 96 packets across two development portraits. The largest negative speaking contribution reduced sustained opening in silence from 9.64 to 3.24 seconds on portrait 02 and 4.32 to 3.32 on 07. On the first, p95 motion error at the half-block boundary grew **55%**. On the second, partial closure increased by 720 ms or 320 ms depending on the landmark read. All eight settings, including the opposite and displaced controls, missed at least one requirement. The first capture attempt had looked in the inactive prompt slots for the active speaking profile. We corrected the lookup before collecting any results. The rerun matched the 48 unmodified blocks.

Could we act directly on the appropriate frames? We reused the [original mouth-band captures](phase45/GAP.md) and paired them with lip-gap measurements, keeping a different mixture of speech aside for testing. On portrait 02 the best of four probes identified only 29 of 61 quiet open frames (30 of 62 after horizontal reflection). On portrait 07 neither reference reading crossed the threshold in any of 87 quiet frames. The probes still raised 24 to 61 false alarms. We stopped before editing the decoder.

[Conditioning](evidence/phase45/rest.csv) · [Packet checks](evidence/phase45/rest_setup.csv) · [Probe observations](evidence/phase45/gap_probe.csv)

### Hiding the provisional acoustic keys

What if unreceived speech should be absent from attention rather than represented by a padded waveform? We removed the last 16 keys from the audio self-attention read for the front packet. The back packet and stored context stayed the same. Interior motion rose to 3.41× and 2.35× the ordinary split on the two development portraits, but p95 midpoint error rose to 2.94× and 1.53×. One portrait also accumulated 960 ms of extra mouth opening in quiet intervals. Weaker interpolations, cross-modal changes and historical deletion controls did not pass. More movement alone is a poor target.

[Design](phase45/VISIBILITY.md) · [Attention results](evidence/phase45/visibility.csv) · [Fractional intervention](evidence/phase45/soft.csv)

### Why the missing audio matters to movement

We separated two decisions at the first 16-tick packet. One determines which speaking profile to apply. The other determines which audio tokens are visible. The second half normally contains zero padding beyond the seven received ticks of right context. The private [support test](phase45/SUPPORT.md) instead supplied up to 640 ms of actual future audio and used a cue computed for the full block. This is an offline control.

With both changes the shoulder displacement ratios relative to whole rose from **0.878, 0.864, 0.860** to **0.984, 1.036, 1.034**. The paired intervals were wide at 0.863–1.060, 0.940–1.165 and 0.934–1.224. The added context could eventually be useful for a trained predictor. The simple echo, reflection and low-amplitude reflection tests failed the development rules. The joint control still changed every final state and every video block despite matching all 192 cues. Reproducing a motion statistic does not establish exact equivalence or better acting.

[Inputs and runtime](evidence/phase45/support_setup.csv) · [Paired effects](evidence/phase45/support.csv)

We then refreshed the acoustic representation using only samples released by a 1× clock during the first packet. By the last solver evaluation the renderer had a median **280 ms** of extra audio, without delaying dispatch. Block time increased from 740 to 745 ms, with no missed deadlines. Movement remained at 0.855, 0.879 and 0.882 of whole. Grouping the speech prompt once per pair yielded 0.805, 0.851 and 0.865. The benefit from seeing a complete future before the first evaluation did not carry over. Neither candidate passes.

[Release timing](evidence/phase45/release.csv) · [Effect on movement, face and articulation](evidence/phase45/release_effect.csv)

We checked whether dispatch ignored enough already-buffered speech to supply the missing context. In [384 matched virtual turns](phase45/RECEIPT.md) the observation hook left every output and schedule unchanged. At both normal service budgets, 108 of 248 continuing fronts had some extra speech samples but none had all 16 missing ticks. The median was zero and the p95 was two (80 ms). We stopped before another rendering trial. [Available input](evidence/phase45/available.csv)

### What if we estimate only a few properties of future sound?

We used the [eight most recent acoustic codes](phase45/PRIOR.md) to estimate the uncommitted part of the window. The renderer still saw exactly 23 ticks of real audio before generating its first 16. The unmodified control matched all 48 original image sequences and ending states. Every arm preserved the cue and met all packet deadlines.

At half strength the estimate reduced squared error by **39.6%** across 16 active windows. Full strength reduced it by **56.3%**. Both beat earlier and opposite-direction controls. At half strength, interior shoulder movement rose 6.7% on one portrait and 23.8% on the other. The first then overshot long-range movement by 29% and the second spent an additional 1.20 seconds with partially closed eyes. At full strength, the second spent an extra 1.24 seconds in that state. **Better acoustic prediction was insufficient.** Neither setting advanced beyond the two development images.

[Signal and timing](evidence/phase45/prior_decision.csv) · [Visual comparison](evidence/phase45/prior.csv) · [Identity check](evidence/phase45/prior_matches.csv)

### Once the caller has heard half a block, should the network reconsider it?

We [recomputed the hidden features](phase45/REVISE.md) at the second packet using the real continuation that had become available. Previously emitted pixels, previous sound and committed visual codes remained fixed. The usual split control matched all 48 earlier outputs and states. All four arms met the individual packet budgets across both development portraits. The p95 second half rose from 308 to 444 ms with recalculation.

Recomputing features increased motion inside packets by 16% and 42%. But the first portrait spent an extra 240 ms with its mouth open during pauses and its midpoint error rose by 16%. The second gained **1.4 seconds of sustained half-closed eyes** and 27% more error at block boundaries. Reconsidering both the hidden features and the speaking cue passed on the first portrait only. Reconsidering the cue alone reduced interior motion by 12% and 8%. None met the selection rule.

[Change by portrait](evidence/phase45/revision.csv) · [Service costs](evidence/phase45/revision_clock.csv) · [Decision](evidence/phase45/revision_rank.csv)

### Can the correct path to the visible prefix help?

The next experiment recorded the intermediate states that produced the first packet. At the second dispatch we [reinstated those states](phase45/TRAJECTORY.md) after each corresponding solver update. On both development portraits, an ordinary split and an unconstrained repeat of the previous intervention reproduced the controls. The constrained version gained **15% and 18%** in displacement strictly inside packets. On the first portrait it also reduced sustained mouth opening in silence by 1.08 s. On the second, p95 error at the full-block seam increased 24.7% and the partly closed-eye interval grew by 1.16 s. Enforcing only the last intermediate state or linearly interpolating the endpoints made the largest motion change even greater. No arm qualified for transfer. All 240 blocks passed both time budgets.

[Measurements](evidence/phase45/path.csv) · [Costs](evidence/phase45/path_clock.csv) · [Selection](evidence/phase45/path_decision.csv)

## Audio that arrives during denoising

A 16-tick packet usually consumes another seven ticks of right context. The [progressive version](phase45/REPLAY.md) starts with the actual 16, then uses completed PCM available at each later denoising step. It never advances the audible track to match a prediction.

On the [simulated 40 ms transport](evidence/phase45/delivery_repeat.csv), the normal-case median to first audio fell from 1,809 to 1,584 ms. Counting 32 offsets on three traces and two additional continuation stresses on two of them, the candidate had zero gaps in 512 simulations. These are repeated offsets. Search acknowledgment and substantive speech have different meanings.

The visual test found a cost. Compared with waiting for seven ticks, starting immediately added **400 ms of mouth opening during quiet intervals** over the combined four-recording sequence (paired median, 40–600 ms). A mirrored read added 520 ms (80–760 ms). Seven of eight portraits increased on both reads. The 32-interval body-motion ratio was 0.898. This version fails the visual criteria even though the synthetic scheduler met its deadlines.

We then [retained 120 ms of context](phase45/MIDDLE.md). The incremental variant reduced the median excess sustained opening from 400 to 40 ms on the main read. With the same scheduling policy, the simulated median dropped by 120 ms, but three of 512 positions showed a gap, up to 90 ms. All three were in the late-burst stress. The short, middle and long movement ratios relative to the full-context split were 0.934, 0.945 and 0.901. Keep seven ticks for now. [Visual results](evidence/phase45/middle.csv) · [Playback stresses](evidence/phase45/middle_playout.csv)

### Real-time replay of recorded replies

In the [paced replay](phase45/REPLAY.md) the avatar ran at actual speed. Speech came from recorded provider traces. The same inputs started at four different times relative to the video block. With incremental audio conditioning, **two of 12** replies started 640 ms earlier. The other ten began at the same time. The paired median was zero. Waiting for zero context without refreshing during generation had the same timing outcome. All 36 playbacks kept the speech samples contiguous. The initial single-position pilot had only shown the faster outcome.

The [partial opening](phase45/LEAD.md) kept the full seven ticks of real context. We replayed three traces at eight more offsets with three policies, **72 turns**. Planning alone produced no change. Admitting a packet with an initial listening segment advanced five of 24 matched starts by 360–520 ms, tied on 18 and lost 68 ms on one start with a new display gap. All 72 delivered the speech samples exactly once. Across the offsets and traces the first-audio median fell from 3,420 to 3,260 ms and the pooled p95 from 4,260 to 4,236 ms. The median *paired difference* was zero. On the one arithmetic recording with a marked answer, the median answer range moved from 3,500–3,620 to 3,340–3,460 ms, again with zero paired median change across offsets. A search acknowledgment is not a substantive reply. These are local replays. The proposed controller failed the no-regression rule.

[Timing of each turn](evidence/phase45/turns.csv) · [Matched changes](evidence/phase45/delay.csv) · [Virtual slots](evidence/phase45/lead.csv)

In 16 additional interruptions the receiver silenced the old speech to within 1.55 ms of the intended cut in the local signal. A previously committed talking packet had up to 578 ms left. That duration bounds the exposure to old motion. It does not measure how long the lips moved. A held image lasted up to 360 ms. The maximum total wait for idle video was 596 ms. These maxima occur on different cuts. Regeneration from an exact prefix is useful, but packets already delivered can still be visible after the sound stops.

In a fresh [receiver video check](phase45/CUTS.md), both orientations of the face tracker detected a mouth excursion during the muted tail in 10 of 16 interruptions. They also detected one in 14 of the 16 matched **listening** windows and 12 of the 16 subsequent idle windows. All 148 old-frame samples per read were tracked. The listening control rules out inferring cancelled words solely from the measured motion. Inspection of the local frames confirmed plenty of movement even before speech. Further testing needs a matched silence-only branch and a human judgment of what looks like talking. This is a separate quality issue from how long a discarded audio branch remains audible.

[Movement after cut](evidence/phase45/excursion.csv) · [Arrival and playout](evidence/phase45/playout.csv) · [Sync estimates on decoded speech](evidence/phase45/decoded.csv) · [Cut timing](evidence/phase45/cut_clock.csv)

### The model can remember speech that the listener never heard

![Lip aperture error relative to an audible-only model replay](evidence/phase45/cuts.svg)

Muting removes sound at the receiver. The renderer still has two copies of recent audio. One contains the original waveform. The other contains learned audio features. We changed the waveform and **re-encoded only the last 16 sound positions** with silence starting at the mute. All previously committed images, visual history, earlier acoustic codes, noise and cue state had to stay fixed. The [test](phase45/UNHEARD.md) covers a cut inside the second packet. The reference is what the model would have generated for that packet given only audible speech. The first packet can already carry up to seven ticks of support. This is a deliberately limited target.

* On eight transfer portraits, four recordings, two voiced windows per recording and three cuts per window, the median paired ratio of mouth-gap error over the next 400 ms was **0.297** (95% portrait bootstrap interval 0.091–0.729). The reflected read gave 0.300 (0.101–0.689). The ratio with only the waveform changed was 1.001. Repair took 5.04 ms at the median. Combined repair and next packet took 452 ms at p95. No extra misses occurred. The head jump ratio of 1.006 has a wide interval of 0.848–1.485. The two development portraits showed a smaller reduction of 12–13% and larger head jumps.
* Seven of eight portraits improved on the primary read. Portrait 10 had about 5% more error. Gap duration averaged 131 ms after repair against 165 ms for the reference and 271 ms for the original. Over-suppressing movement remains possible. Only the next listening picture can change. Both orientations found movement in the old, already published video at 162 of 192 cuts. Even the branch using silence for both previous packets showed motion in 32 of 192 windows.
* Each portrait contributes one summary, averaged over its cuts. The time curve uses the unreflected readings. The study has neither a live microphone nor independent human labels.

[Paired scores](evidence/phase45/unheard.csv) · [All windows](evidence/phase45/unheard_details.csv) · [Error over time](evidence/phase45/unheard_time.csv) · [Muted tails](evidence/phase45/unheard_tails.csv)

### After a cut, what still affects the next mouth movement?

We cut speech 120, 305 and 485 ms into a packet, then tested both silence and another word. This [second experiment](phase45/REPAIR_CHECKS.md) had 96 cuts per side and continuation. Compare the first ten frames with a separately rendered path that had only ever received the audible samples. The measured error is the gap between the upper and lower lips relative to that path. The comparison accounts for the eight portraits as units. A closer rendering can still be an unnatural one.

* **Cut in the second packet.** Re-encoding the unheard tail as silence reduced median relative error to **0.504** (0.303 to 0.767) when listening resumed, and **0.738** (0.465 to 0.913) with immediate speech. All eight portraits improved on the original read. Mirrored ratios were 0.518 and 0.774. Substituting a wholly silent packet's codes gave 0.518 and 0.728 on the original read. The evidence supports replacing a stale acoustic history. It gives little support for exact timing inside those codes.
* **Cost.** Median repair took 5.4–5.6 ms. One of the 96 edited continuations into speech took 659 ms, including 653 ms in the renderer itself. An unedited example missed the same 640 ms budget on a different cut. The edit failed the rule against fresh misses. Interruption timing on a phone also involves queued media.
* **Cut in the first packet.** Re-encoding alone left the error effectively unchanged (0.996 and 1.003). Replacing just the unplayed positions of projected acoustic keys and values reduced the ratios to 0.599 and 0.856. Displacing that same replacement gave 1.075 and 0.940. But head movement across the cut increased by **35%** on a return to listening, and **23%** in the mirrored check. Computing a matching silent prefix took a further median 505 ms and 48 MiB of retained tensor data. The 15 ms application time omits that preparation. Reject this method.

[First and second half controls](evidence/phase45/repair_checks.csv) · [Per-person comparisons](evidence/phase45/repair_person.csv)

Changing the stored cue projections and removing preflight together shifted the median cost of an edited transition into speech from 503 to 456 ms. All **1,152 replayed continuations** including the controls matched the earlier RGB and state. Three overruns became one. The remaining one was an edited continuation at 731 ms, including 8.38 ms for the edit and 722.82 ms for rendering. No treatment satisfies the timing requirement in both configurations. The two measurements were made in separate runs. [Configuration comparison](phase45/CUT_CLOCK.md) · [Matched costs](evidence/phase45/cut_costs.csv) · [Branch measurements](evidence/phase45/cut_pairs.csv)

### What reached the local playback buffer

We sent four-step output and recorded reply audio through the local encoder, decoder and receiver in [16 paired interruption replays](phase45/SINK_REPAIR.md). The starting pose was fixed. The local mute left no residual sample on either arm. Only seven paired interruptions landed inside an eligible second packet. All seven updates ran, at a median cost of 4.91 ms. They delayed the first new listening frame by 5.71 ms in the median paired comparison.

* In five of seven eligible pairs the mouth was open less often during the first 400 ms of new video. Two pairs tied. Median paired change was −160 ms and −280 ms in the original and reflected readings. The number exceeding the range threshold in both reads **increased** from three to five. A large movement can include the act of closing. This small experiment does not establish better appearance.
* Across all 16 pairs, both variants still played about 388 ms of already committed video at the median and up to 700 ms. Two gaps preceded the cut, 4.42 ms during startup and 116.54 ms later in playback. The longer gap occurred in a trial that never used the edit. That same trial had a 277 ms polling interval and a maximum Python collection of 0.26 ms. This rules out one suspected cause for that interval but does not isolate the stall. We kept the trace.
* The old video and this scheduling fault are outside the scope of audio re-encoding. Leave the edit disabled on the caller path.

[Sink clock and eligibility](evidence/phase45/sink_repairs.csv) · [Per-window readings](evidence/phase45/sink_vision.csv)

### Did the receiver leave speech unused?

A [second receiver run](phase45/POLL.md) replayed three recordings with eight offsets and the 16 original interruptions, including the trials with earlier stalls. Of 62 first halves dispatched while sound was still being supplied during the normal turns, the median had **zero** complete ticks available beyond 16+7. The largest surplus was four ticks (160 ms). None of the 62 supplied the 16 extra ticks that recovered movement in the offline comparison. Interrupted turns gave another 12 eligible starts and a maximum of one spare tick. Simply increasing the permitted read length would not have recovered those future sounds.

No pre-cut gap recurred on any of these 40 replays. Three receiver poll intervals exceeded 100 ms. Each coincided with over 138 ms of Python collection, unlike the original case. The initial 116.54 ms gap remains unexplained. On cuts, old video still occupied 388 ms at the median (maximum 699 ms). Ten of 16 also had a gap after muting (median 79 ms across all 16, maximum 398 ms), when the intended audio was already silent. The maximum error in the local mute clock was 1.04 ms. An accurate mute and prompt new pictures are two separate outcomes.

[Receiver clocks](evidence/phase45/polling.csv) · [Sound on hand at each request](evidence/phase45/dispatch.csv)

## Why the avatar can go dark

On one portrait, a long run faded to black even though the worker was meeting its deadlines. We restored private generation states before the failure and varied the prior history, incoming sound and random input separately. For one early event, swapping just the spatial averages of the new random noise between the failing point and three healthy points induced the problem in all six reverse tests and removed it in all six forward tests across the two renderers. This isolates a trigger at a specific seed. It does not explain all long-term changes.

A second [decomposition](phase45/AXIS.md) localized the transfer to the last of the four temporal codes. Swapping just its 128 means induced the early failure six times and removed it six times. Swapping the three earlier sets of means also induced one failure. A projection onto a single calibrated light direction induced none. The peak one-direction score around the early onset was only 1.28 standard units, below the stated three-unit alarm. A trigger that can be transferred by a controlled intervention can still be hard to predict.

[Code-level substitutions](evidence/phase45/noise_axis.csv) · [Each dark onset](evidence/phase45/draw_events.csv)

A [development screen](phase45/DRIFT.md) selected a weak correction to the global shift of the clean estimate before the sampler updates it. It uses only the starting reference and recent model outputs. We then reran two full half-hour sequences from the beginning. The input is a repeated 32-second recording. These are discovery runs on the same portrait and random sequence.

| Four-step path | Seconds below half of initial light | Seconds below one tenth | Repeated pairs | Block median |
| --- | ---: | ---: | ---: | ---: |
| Whole | 70.44 | 7.48 | 0 | 438 ms |
| Whole with correction | 0 | 0 | 0 | 440 ms |
| Split | 122.44 | 4.92 | 7 | 746 ms |
| Split with correction | 0 | 0 | 0 | 745 ms |

On the same [30-minute recording](evidence/phase45/duration.csv), the separate calibrated four-step path took 711 ms at the median and spent 73.76 seconds below half of its own opening light level. Calibrated two-step took 459 ms with no such event. On mutually lit stretches the two-step movement ratios relative to raw split were 0.759, 0.670 and 0.668. The calibrated four-step ratios were 1.053, 1.020 and 1.020. These are single runs. Their motion and exposure results have to be considered together.

The late corrected image could still look washed out. Net shoulder motion in the whole run ranged from 89% to 92% of the reference at the three horizons. Preventing a blackout and preserving movement are separate tests. The [transfer plan](phase45/VALIDATION.md) locks the correction before checking other portraits. A zero event count is reported in seconds, never as an infinite gain.

[Boundary controls](evidence/phase45/factor.csv) · [Noise exchange](evidence/phase45/noise.csv) · [Selection](evidence/phase45/rank.csv) · [Exposure](evidence/phase45/exposure.csv) · [Motion on jointly lit spans](evidence/phase45/lit_motion.csv) · [Cancellation](evidence/phase45/guard_abort.csv)

### Eight matched 30-minute transfer pairs

![Brightness and motion by portrait](evidence/phase45/recovery.svg)

For each of eight familiar portraits, we generated one continuous half hour per arm with the same seed, 32-second sound loop, four-step split and exposure reference. Four shared the discovery seed. Each other portrait used its own new seed. The baseline for the correction is the accelerated **split** path, which already lost motion relative to whole.

| Transfer observation | Plain split | With the correction |
| --- | ---: | ---: |
| Source ticks below half of opening brightness | 581 of 360,192 | 4 of 360,192 |
| Equivalent source time | 23.24 s | 0.16 s |
| Time below one tenth | 6.60 s | 0 s |
| Ticks over 1.5 times the opening median | 49 | 86 |
| Adjacent jumps larger than 15% of the opening median | 39 | 13 |
| Pairs frozen on the sampled image grid | 0 | 0 |
| Missed 640 ms packet deadlines | 0 of 22,512 | 0 of 22,512 |
| Median / p95, 32-tick service | 744.8 / 752.2 ms | 745.2 / 752.6 ms |

Only **three** portraits had a severe dimming event and all three improved. The largest contributor accounted for 10.32 seconds of the 23.08 seconds saved. The other five cannot establish efficacy. Two of the three affected portraits shared the discovery seed. The new-seed subset had only one affected case. This limits generalization. Applying the 24 FPS display hold instead of counting all generated ticks gives 23.32 versus 0.16 seconds. The 99.3% reduction on the source clock describes this one defect on the selected recordings. It is unrelated to computation speed, overall quality or reliability on other cameras.

**Decision.** Keep the correction experimental. It acted on 2,010 of 11,256 blocks (17.9%). The median shoulder movement ratios on mutually lit spans were 98.4%, 99.5% and 98.5%, yet only six portraits passed all three motion limits. Portrait 06 had all 86 high-brightness ticks with the intervention, up from 42 in its original run. There were also more unusable shoulder tracks on some corrected sequences. Neither a restoration of light nor a landmark reading establishes that the footage looks natural.

**A rare correction can affect a long stretch.** Portrait 08 had no dark interval on either path. The first 834 RGB blocks matched, but four correction sites were enough to leave all 573 subsequent blocks different. Between the first and second edits, a 260-second stretch, motion retained just 89%, 83% and 79% of the corresponding original levels. The largest subsequent change briefly went in the opposite direction. This is a descriptive example selected after the transfer run. Two trajectories can diverge after a single perturbation. The observations do not establish that repeated application consistently suppresses motion.

The two development controls also disagreed. On the new seed for portrait 07, time below half brightness fell from 58.80 seconds to zero but the jump count rose from three to four. Portrait 02 had no dark interval on either path and movement fell below the lower bound at two horizons. All comparisons exclude the [mismatched allocator run](phase45/RESTART.md).

[Individual results](evidence/phase45/durability.csv) · [Cohort totals](evidence/phase45/cohorts.csv) · [Clock summaries and treatment counts](evidence/phase45/guard.csv) · [Longitudinal measurements](evidence/phase45/cycles.csv) · [Rare interventions](evidence/phase45/rare_updates.csv) · [Color](evidence/phase45/colour.csv)

### Are the eyes and mouth also steadier?

We could compare both paths at [44,727 of 44,800 planned instants](evidence/phase45/face_long.csv) across the eight transfer portraits. The samples use the same clock, light threshold and eye reference. We repeated the landmark detection after horizontally reflecting both videos. This tests detector sensitivity, not independent agreement between humans.

* The median fraction below 65% of normal eye opening moved from 17.96% to 17.92%, or 18.21% to 17.88% after reflection. In the 37.12 seconds of dense footage per run, median paired time with a sustained partially open eye increased by 100 ms on one reading and was unchanged on the other. The sparse observations cannot measure complete blinks.
* During inserted silence, 6,246 paired observations were usable. The share with a central gap larger than 8% of lip width **increased** on five of eight portraits, and on seven after reflection. The median paired increases were 1.48 and 1.80 percentage points. Portrait 04 went up by 6.63 and 7.53 points. This signal can include a silent smile. It is a reason to review the mouth separately, not evidence that the avatar spoke.

[Measurement choices](phase45/FACE_LONG.md) · [All readings](evidence/phase45/face_long.csv)

### Can we intervene less often?

Two changes removed all 1,528 dark ticks in six short replays starting at **known** difficult moments. Both failed the jump criterion. The [timer](phase45/TRIGGER.md) acted on 35 of 88 blocks, down from 49 with the weak correction. It introduced seven brightness jumps in total versus six with the weak rule. A direction measured by [dimming the original portrait](phase45/LIGHT.md) acted on 48 blocks and yielded ten jumps. The rotated direction left 276 dark ticks. We stopped both alternatives at replay. The windows overlap earlier observations, so they are unsuitable as independent validation.

The effect of changing a random draw also proved easier to demonstrate than to forecast. Across the eight transfer sequences the fixed projection threshold caught **zero of eight** episode starts and raised 52 false alarms. Only one new noise sequence with a failure was available. Testing the sign and rotating the channels did not produce a usable predictor either.

We also tested a [change at initialization](phase45/INIT.md) on two early failures. Subtracting half or all of each Gaussian code's spatial mean removed 189 dark ticks, whereas the matched alternating patterns left 189 or 130. Both interventions also changed every one of 34 healthy control blocks. Median adjacent image change on those windows fell to 60–80% of the original, below the 85% floor. We rejected both before testing late windows. Static images alone would miss this regression.

[Initialization controls](evidence/phase45/initial_rank.csv) · [Timer selection](evidence/phase45/timer_rank.csv) · [Later replays](evidence/phase45/projected_stress.csv) · [Draw protocol](phase45/DRAW_TEST.md) · [Separate noise streams](evidence/phase45/draw_validation.csv)

One more [selectivity test](phase45/CONTRACTION.md) used the spatial variation within each clean prediction. Both candidates required a loss of variation before correcting the mean, with an additional extreme-departure escape in the second. The two eliminated all 189 dark ticks in the early whole and split replays. The complementary control left all 189. On the previously healthy windows both candidates changed **17 of 34 blocks**, the same count as the existing weak rule. The edit touched three fewer individual codes, but once a trajectory changes later frames can differ too. Neither qualified for a longer run. [Window results](evidence/phase45/contraction.csv) · [Selection](evidence/phase45/contraction_rank.csv)

### What if we only repair a frame we have already decoded?

The [packet preview](phase45/PREVIEW.md) used the decoded brightness of the next 16 **unreleased** pictures. A detector could spend a second decode on those same 16 pictures, and commit the alternative codes to history only if the candidate passed an image check. Neither arm repeated denoising or changed the audio or noise. In our no-edit control we repeated all 58 decodes, recovering all 29 reference blocks exactly.

Both preview arms removed all 156 severe dark and 105 near-black ticks on the early diagnostic. The more conservative arm made 8 attempts, finished its slowest dispatch in 513 ms and altered **eight otherwise unaffected blocks**. The original weak rule altered nine. The more permissive preview changed eleven. A shifted direction increased the severe count to 159. We rejected both settings before longer tests.

[Per-window comparison](evidence/phase45/preview_early_results.csv) · [Decisions](evidence/phase45/preview_early_decision.csv) · [All dispatch times](evidence/phase45/preview_early_clock.csv)

The [narrower trigger](phase45/OUTLIER.md) retried only packets with at least one unreleased image crossing the opening brightness limits. The two eligible variants repaired all 156 severely dark frames on the initial windows with two retries each and no changes to the 17 earlier control blocks. The mean-and-spread variant had the lower worst measured cost (507.6 versus 509.4 ms). The displaced correction failed.

We froze the selected rule for the three later windows. It changed 29 of 44 blocks rather than 38 with weak correction, and left **177 of the 824 original severe dark frames**. Weak correction had zero. All packets met the render clock. The rule failed the visual requirement, so we stopped before the planned continuous trial and post-edit restore. A successful retry on the first failure would have been misleading. [Early checks](evidence/phase45/limit_early_decision.csv) · [Later windows](evidence/phase45/limit_late_decision.csv)

### Will the brightness result survive a different soundtrack?

We froze the same weak correction and changed **both** the noise seeds and the 32-second audio loop. The [four-voice challenge](phase45/MIXED_LONG.md) included eight 15-minute pairs, 180,224 source ticks per condition. The same portraits had appeared in the earlier experiments. Each rendered stream used 704 complete blocks, or 901.12 seconds.

| Event | Original | Correction | Portraits affected in the original |
| --- | ---: | ---: | ---: |
| Below half the opening level | 78 | 0 | 2 |
| Below one tenth, included above | 12 | 0 | 1 |
| Overbright | 6,027 | 0 | 2 |
| Large single-tick brightness change | 17 | 9 | 4 |
| Repeated adjacent frames | 0 | 0 | 0 |
| Missed packets, out of 11,264 | 0 | 0 | 0 |

Of the overbright frames, **6,025 came from portrait 05**. Portraits 03 and 06 contributed all 78 dark frames. A zero count after the correction makes the sample ratio undefined. There is no defensible 100× estimate for this second comparison. The 95% resampling interval for the mean difference in dark frames per portrait was −25.25 to 0.

Median displacement ratios were 1.001, 0.987 and 0.998. The change in low eyelid readings was +0.70 percentage points in the original orientation and +0.39 after reflection. In the quiet interval around the audio loop boundary the open-mouth fraction rose by a paired median of 1.79 and 2.23 points respectively. Both intervals for the mouth included zero. These observations give no reason to expect a fix for either expression.

A more serious defect survived the brightness test. At 8:43.28 on 05 the correction produced vivid colored areas over the face. At 13:56.56 we saw severe corruption in the uncorrected output. These are selected moments, not condition averages. Portrait 04 showed conspicuous color shifts around the chair and clothing. The original had 419 green-area flags in 20,856 sampled frames and the correction had 425. The correction can prevent blackouts on these recordings and still damage the picture. **Keep it experimental.**

[Per-portrait counts](evidence/phase45/challenge_records.csv) · [All durations](evidence/phase45/challenge_rates.csv) · [Facial and motion estimates](evidence/phase45/challenge_effects.csv) · [Appearance](evidence/phase45/challenge_appearance.csv) · [Unchanged prefixes](evidence/phase45/challenge_proof.csv)

### Can a local color error hide in an evenly lit picture?

On the original long videos, both split methods produced patches of bright green on portraits 04 and 09. We checked all eight portraits using the [recorded pixels](phase45/CHROMA.md). On the regular 320 ms grid after the opening, 243 of 42,448 pictures from the whole renderer exceeded the initial maximum green area by half a percentage point. The four-step split exceeded it 1,815 times and the two-step split 2,365 times. Doubling the threshold gave **201, 1,326 and 1,294**. The order of the two splits changed. Natural scenery, lights, clothing and hair can trigger the test. This is a count of unusual colors, with a threshold chosen after inspecting the images.

**Can we detect it in the model before decoding?** We reproduced all 1,407 blocks of the four-step split on 04 and [examined spatial features](phase45/PATCH.md) for 1,406 blocks with a recorded successor. A local high-pass measure caught 173 of 231 early marked cells with a false-positive rate of 0.30%. Later it found 10,120 of 14,763 cells. Moving the prediction half a frame sideways produced zero overlaps, but the original prediction now fired on 1.57% of unmarked cells. The three other measures also exceeded the 1% false-positive limit. We did not use any of these detectors to edit latents.

[Spatial counts](evidence/phase45/patch_cycles.csv) · [True and false detections](evidence/phase45/patch_local.csv) · [Color counts](evidence/phase45/chroma_costs.csv)

### Can we correct a patch before releasing the picture?

The [pixel check](phase45/GAMUT.md) tried to attenuate unusual color combinations only at flagged locations. The unedited double decode matched all 53 blocks and their end states. Moving the mask sideways never resulted in a retained edit. Neither tested strength qualified for the later comparison.

* On the 29-block target, the stronger intervention lowered sampled green pixels from 35,210 to 8,566 (−76%). But the number of spatial cells containing any excess color fell from 3,901 to 3,518, a 9.8% reduction against a 25% requirement. The weaker intervention raised both counts.
* One 12-block control was unchanged at both strengths. The second control had **1,262** sampled green pixels in the original and a visible artifact at the edge. We had incorrectly assumed it would be a clean control. Both variants changed every block in that window. We kept the original selection and stop rule. The spatial requirement failed independently of this control.
* None of the 530 packet times exceeded 640 ms. The early tests can support a cost estimate for a second decode. They do not establish visual recovery.

[Per-block errors](evidence/phase45/gamut_early_blocks.csv) · [Controls and timing](evidence/phase45/gamut_early_windows.csv) · [Stop conditions](evidence/phase45/gamut_early_gates.csv)

## What happens on public inputs?

We ran the four renderers on [all 20 StreamEval development cases for avatar performance](phase45/EXTERNAL.md). Each condition used the same 80 timed speech clips, 52,500 requested ticks and 35 minutes of content over separate calls of 15 seconds to five minutes. No case was dropped from the clock, brightness or image tables. This is an offline diagnostic using public material. The original command instructions, interactive clock and official judges were outside the study.

| Renderer | Typical 32-tick service | Late packets | Ticks below half | Near black | Repeated pairs | Tracked clips with a mouth response |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four steps, whole | 437 ms | 0 / 1,648 | 2,806 | 58 | 0 | 67 / 75 |
| Four steps, split | 743 ms | 0 / 3,296 | 3,376 | 131 | 1 | 68 / 68 |
| Two steps, split + adapter | 492 ms | 0 / 3,296 | 725 | 239 | 0 | 74 / 76 |
| Four steps, split + weak correction | 744 ms | 0 / 3,296 | 0 | 0 | 0 | 67 / 68 |

Service here is the median of per-case medians. The event counts pool ticks, so longer cases have more influence. The near-black threshold is 10% of that case's own first 12 seconds of brightness. The four-step split dimmed in six cases. Its correction removed every measured episode on this run, reduced abrupt jumps from 22 to eight, and added a median paired 0.61 ms per block. The second calculation with one common reference found 811 dim observations versus zero on 12,604 sampled positions. The code did not preserve every local detail.

* **Look at case 067.** The corrected frame mean never crossed the high threshold. On the 240 of 360 samples with a tracked face on both paths, the 95th percentile of the very bright fraction of the face went from 0% to 53%. Five cases including 067 missed the 80% coverage requirement for a group statistic. In 074 the two trackers covered 494 and 530 samples but shared just four. On visual inspection the drawing and facial proportions changed markedly. The shot and color artifacts in 080 also survived a pass on the global measure. These failure analyses are exploratory.
* **Movement is conditional on visibility.** On matched, adequately lit endpoints the split kept 96%, 96% and 111% of whole motion at the three horizons. The lower confidence limits were 88%, 79% and 78%. Only 12, 12 and 11 of 20 cases respectively had enough common observations. Relative to the four-step split, two steps with the adapter retained 65%, 65% and 63%. The weak correction kept 99%, 99% and 98%. Changes in framing can alter all these ratios.
* **Silence can look like a hit.** At the coarser common grid, 53 of 72 assigned speech and silent pairs had enough shared coverage for the split. Its mouth-opening criterion fired on 53 of 53 speech intervals and eight of 53 silent ones. With reflected images the counts were 52 and nine. This is a movement detector. It cannot say whether the right words were spoken.

[Per case](evidence/phase45/external_cases.csv) · [Paired effects](evidence/phase45/external_pairs.csv) · [Movement](evidence/phase45/external_retention.csv) · [Negative controls](evidence/phase45/external_silence.csv) · [Local coverage](evidence/phase45/external_face.csv) · [Full image](evidence/phase45/external_color.csv) · [Framing](evidence/phase45/external_framing.csv)

### Can a prompt lock the shot?

We [replaced the words “upper-body”](phase45/CAMERA.md) with “fixed-camera” and compared with a second rewording, “waist-up”. The fixed-camera version kept more of the original framing in **three of seven** wide shots. Median absolute area drift increased by 4.94 percentage points. Case 066 ended in a full view with the stage still visible. In 079 the original full view turned into a tight close-up. Cases 069, 074 and 077 had major color or appearance problems under multiple settings.

The fixed-camera prompt reduced dark ticks from 2,806 to 1,665 across the 20 cases. It increased brightness jumps by one. Only 68 of 80 speech clips were scorable against 74 for the original. Waist-up had 62 and produced 155 near-black ticks against 58 for the original. The prompts failed the framing objective. We retained the original instruction.

[Framing and landmarks](evidence/phase45/camera_framing.csv) · [Motion coverage](evidence/phase45/camera_posture.csv) · [All subjects](evidence/phase45/camera_cases.csv) · [Selection](evidence/phase45/camera_gate.csv)

### Can the model retain a wide shot by anchoring the layout?

The [low-frequency projection](phase45/BANDS.md) used the first spatial modes in addition to the mean brightness correction. Compare it with both the mean correction alone and an equally strong, displaced layout. It preserved appearance better than the mean correction on **three of seven** wide shots. The median change was −0.0025 versus the required gain over 0.03. Framing error worsened by 0.007. Although it prevented every severe dark event on this sample and beat the displaced intervention in five cases, it still changed a full-body shot to a close-up in 066 and the subject's appearance in 079. The displaced version introduced 12 dark ticks. Both failed. The comparison page preserves the wide cases, including those where the face detector lost the subject.

[Three paired checks](evidence/phase45/band_summary.csv) · [Two reading directions](evidence/phase45/band_shots.csv) · [Face exposure](evidence/phase45/band_face.csv)

### Did the lips follow the sound?

The [schedule-based comparison](phase45/WORD_CLOCK.md) kept the original presentation mask, generated RGB and unmodified audio. We scored 74 of 80 intervals with the whole renderer, 67 for split, 74 with the two-step adapter and 66 with the weak correction. The rest lacked face coverage. All four had a median minimum-distance offset of **−80 ms**. The mouth moved earlier than the sound by this estimate. The detector recovered the 240 ms difference between two injected delays within one tick in 94.6–98.6% of the scorable samples. Correctly timed visual features were closer to the sound on average than the displaced ones. Across the 62 intervals from 18 inputs available to every arm, the median per-case change in absolute offset was zero in all three comparisons with the whole graph.

[All scheduled intervals](evidence/phase45/word_intervals.csv) · [Scorability and controls](evidence/phase45/word_clock.csv) · [Paired differences](evidence/phase45/word_pairs.csv)

### Should we shift the audio conditioning?

[Shift only the conditioning](phase45/ALIGNMENT.md) by one or two 40 ms codes. Sound, playback timestamps and the number of solver operations stay unchanged. The zero-shift local control regenerated and matched 192 full blocks and states.

* Across the 63 mutually scorable public clips from 19 inputs, a one-code delay reduced the paired absolute timing discrepancy by a median 40 ms (20 to 40 ms). Fourteen inputs improved, one got worse and four tied. Two codes reduced it by 60 ms (40 to 80 ms).
* On the eight private transfer portraits the one-code shift reduced median absolute discrepancy by 40 ms. Seven improved and one got worse on both the individual-voice and whole-track summaries. The two-code shift put the median mouth **40 ms late** with no median reduction in absolute discrepancy. The original two development cases already gave the opposite signal for the one-code shift.
* The one-code setting added **886 dark and 693 near-black ticks** on public cases, relative to the same renderer. Two codes added **3,199 and 1,855**. Near-black ticks are included in dark ticks. These are sums over generated media. Both interventions failed the visual checks. A fixed lead inferred from speech features can differ from the lead a viewer sees on a device.

[Public comparison](evidence/phase45/offset_joint.csv) · [Private comparison](evidence/phase45/offset_effects.csv) · [Visual costs](evidence/phase45/offset_visuals.csv) · [Eligibility](evidence/phase45/offset_decision.csv)

### Do the timing and brightness changes work together?

We completed the [four-way comparison](phase45/JOINT.md) on the same 20 inputs. After the weak brightness correction, shifting the audio conditioning by one 40 ms tick reduced the estimated median absolute offset by **40 ms** (30–40 ms) on the 63 common utterances across 18 inputs. Fifteen inputs improved, two tied and one worsened. The difference in timing gain with and without the correction was zero at the median. On their own available samples, 68 of 80 utterances were scorable with both changes and 66 with the correction alone.

The two changes together introduced **223 dark ticks** (8.92 s) in case 073, across 12 episodes. The longest lasted 4.48 seconds. None occurred with the correction alone. All 498 blocks before intervention matched the one-code control. The central motion ratios were 1.01, 1.01 and 1.00 relative to split on 12, 12 and 11 cases. Ten of 40 exposure comparisons lacked common face coverage. In the sampled frames 074 had severe distortion and 079 lost the subject’s original appearance, while 066 retained a wider view. We rejected the combination. The timing score cannot excuse those failures.

[Common utterances](evidence/phase45/joint_paired.csv) · [Coverage](evidence/phase45/joint_clock.csv) · [Failures by case](evidence/phase45/joint_visuals.csv) · [Decision](evidence/phase45/joint_decision.csv)

### Does acceleration hold across all 20 public inputs?

![Deadlines for both halves of a 32-tick block on public inputs](evidence/phase45/deadlines.svg)

The same four-step calculation ran twice in a randomized order within each block, once using the eager renderer and once using the captured graph. Both members of every pair advanced their own state. For every block we checked the full RGB, retained images, and ending state against each other and against the corresponding earlier run. All **1,648** matched on each rendering path. The whole and split paths have different use of audio context. No equality between those paths is implied.

| Public sample at 512 × 384 | Baseline median | Optimized median | Speed ratio across cases | Late before | Late after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole, one 1,280 ms deadline | 890 ms | 434 ms | 2.049× (2.049–2.051) | 0 of 1,648 | 0 of 1,648 |
| Split, two 640 ms deadlines | 1,723 ms | 740 ms | 2.328× (2.325–2.334) | 3,296 of 3,296 | 0 of 3,296 |

We also gave the unchanged worker its usual text projection cache. In a separate run it took **866 ms** at the median, against the graph's 434 ms, and matched all 1,648 graph results. This leaves a case-level ratio of **1.997×** (1.993–1.999). The separate process allowed a genuine stock configuration. Its comparison lacks the randomized ordering of the two arms above.

The times pool warm blocks. The ratios give each case one vote using its ratio of median times. Intervals resample the 20 cases and capture only variation across this set. The smallest case-level ratio was 2.04× for whole and 2.31× for split. Eager ran first in 804 blocks per comparison. The graph's median split time was 740 ms either way. The slowest first half took **601.6 ms**, leaving only 38.4 ms of margin at that point. The thermal counters stayed flat. A 380 ms cooling interval between arms was outside the timer. The measurements cannot predict sustained throughput under an arbitrary queue or concurrent calls.

[Case breakdown](evidence/phase45/external_rates.csv) · [Order, quantiles and maximum](evidence/phase45/external_spread.csv) · [Aggregate and interval](evidence/phase45/external_speed.csv)

## What the public comparisons can establish

* [Avatar-Forever](https://arxiv.org/abs/2608.12107) reports 27.2 FPS at 768 × 512 on one H100, end to end. One clock in this study reports decoded tensor service after warm-up. Even a higher number on that clock cannot establish a win. The [shared raster tests](phase45/BENCHMARK.md) track the phases separately.
* [AURA](https://nathanielcohen3.github.io/aura_website/) learns four-step causal generation with a rolling history and no audio beyond the current chunk. Its 23× result compares its distilled student with its own long-schedule teacher. The comparison here preserves the number of evaluations. Our [short-lookahead tests](phase45/MIDDLE.md) still had visual or delivery failures.
* [StreamEval](https://github.com/StreamEval/StreamEval/blob/main/docs/evaluation.md) withholds future input, measures the interactive system on the evaluator clock and includes timed commands. [Our public panel](phase45/EXTERNAL.md) uses its development recordings for matched renderer diagnostics. The audio timeline was prepared offline. There are no interaction scores.
* [VideoFDB](https://research.nvidia.com/labs/amri/projects/video-fdb/) asks whether an agent reacts appropriately throughout a conversation. A score for a renderer driven by a known recording cannot stand in for an agent receiving a caller's speech and camera. None of these tests establishes a leaderboard rank or state-of-the-art visual quality.

## Scope and status

The supplied measurements describe a private one-GPU workload. No new dialogue API calls, phone calls or model training enter that workload. No independent human preference votes, live transport traces or public leaderboard scores are supplied by the experiment. A working local loop does not establish what reaches a FaceTime caller.
