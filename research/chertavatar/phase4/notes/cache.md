# Reusing the opening safely

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 3. Which listener work is safe to reuse?

[Video Textures](https://grail.cs.washington.edu/wp-content/uploads/2015/08/schoedl-2000-vt.pdf) uses transition costs to find plausible returns in a video. [Our screen](../../phase4/seams.py) considers every 4–10 block return in the first 36 quiet blocks, two portraits and two cue policies. **0 of 840** candidate cuts fit the within-clip 95th percentile on all four measures of face, body, light and temporal change. A shorter, overlapping horizon also failed (0/168). The cuts are correlated. This rules out using a simple loop on those clips with this screen, without ruling out motion synthesis or better looping elsewhere.

[RadixAttention](https://arxiv.org/html/2312.07104v2) exploits identical prefixes in language models. Here the [prefix](../../phase4/prefix.py) is a single linear path built **before** a call, using zero audio, one fixed portrait, seed, cue policy and model. It stores pictures, [coded video](../../phase4/encoded.py) and forkable model state. It expires after 185 ticks (7.40 s) or upon divergence. It never repeats. No caller content populates it. The renderer switches back to live computation immediately, with a new video keyframe. A session cannot share another user's encoder or cursor. This requires a frozen model and reference. Replace the table on any parameter, reference, codec, kernel or configuration change. The in-process checks catch object replacement. In-place retraining is unsupported.

* Compare six shuffled repeats per portrait of direct rendering, all midpoints resident, and reconstructing a midpoint on demand. Time render plus encode service for the same full 7.40 s, including copies. Report cold construction, amortization over 1, 2, 10 and 100 uses and device and host storage separately. Hot-path speedup is defined **only** on this finite prefix, even if it happens to be large. Each portrait has its own table. No savings for ongoing speech or arbitrary silence.
* At every checkpoint (25, 41, …, 185 ticks), require the prior coded stream and its decoded frames to match, both following speech halves to match in raw pixels and PCM and the final state signature to agree. Check frame counts, foreign-session and cancelled calls, input changes including lookahead, and accidental mutation. A fresh keyframe can change encoded speech. Compare time spent starting speech at interior cuts separately. Reject a layout that buys memory by slowing speech.
* Repeat the timing comparison of native 32, original checkpoint 16+16, exact optimized 16+16 and combined 16+16 on the same run. Check hashes against the independent unoptimized replay, per-half deadlines, within-run p50 and p95 and how the speed ratios move when one portrait or recording is removed.

### Independent repeat of the 512 renderer

In the [matched run](../../evidence/phase4/speed.csv) there were 158 blocks per arm on 32 starts. All 128 movies reproduced their separate reference pixels, ending state and inputs. For each checkpoint render compare both halves together. Only `exact` has to be byte-identical to `checkpoint` itself. The earlier native path uses one 32-frame block and cannot branch at the midpoint. `joint` includes the trimmed decoder, visual corrections and a different output.

| Renderer | Median / p95 per 32 ticks, ms | First half p95, ms | Missed windows |
| --- | ---: | ---: | ---: |
| Native 32 | 557.67 / 575.49 | n/a | 0 / 158 |
| Original checkpoint 16 + 16 | 1,026.53 / 1,080.53 | 584.19 | 1 / 316 |
| Exact 16 + 16 | 497.77 / 510.80 | 313.65 | 0 / 316 |
| Joint 16 + 16 | 465.30 / 479.79 | 305.42 | 0 / 316 |

The exact renderer costs 51.5% less than the original checkpoint, 10.7% less than native. Removing one recording or portrait at a time gives 2.051–2.078× over the original checkpoint. The original miss was in the first block of Studio desk at offset 8 on the first recording. These numbers measure renderer service, excluding the speech model, encoder and playback. [Block timings](../../evidence/phase4/blocks.csv) · [Reproduction](../../evidence/phase4/pairs.csv)

### What is actually 100× faster?

Across both portraits and six shuffled repeats per portrait, rendering and encoding the same synthetic 7.40 s of silence cost 2,276.36 ms at the median. Fetching those pictures, copying the arrays and using the cached compressed stream cost 14.57 ms. Divide direct cost by warm cost **within each pair**. The twelve ratios ranged from 101.62× to 161.87×, median 154.95×. This is work done by the renderer and codec. The viewer still sees 7.40 seconds if the call stays silent. None of the following words are cached.

| Portrait | Direct, median ms | Warm, median ms | Build once, ms | Resident checkpoint storage |
| --- | ---: | ---: | ---: | ---: |
| Studio desk | 2,284.82 | 17.94 | 2,289.99 | 12.31 GiB |
| Brick room | 2,261.73 | 14.57 | 2,574.52 | 12.31 GiB |

A cold single use costs more than direct rendering. Charging each observed warm use its portrait's construction cost divided by the number of complete uses gives ratios of pooled medians of 0.93× at one, 1.84× at two, 8.70× at ten, 56.46× at a hundred and 115.42× at five hundred. These estimates assume **full identical openings**. We have no measured traffic mix. A user normally interrupts the prefix early. Raw CPU pictures need 104.1 MiB per portrait plus about 1.2–1.4 MB for the codec records.

All 22 branch points (11 per portrait) preserved quiet coded bytes and decoding, speech PCM, both raw spoken halves and the final state signature. Keeping only the block endpoints took 17.34 MiB on the device. The missing interior states raised median first render at those ten cuts from 183 to 484 ms and the maximum from 414 to 906 ms. Reject reconstruction on demand for a latency-sensitive handoff. [Service](../../evidence/phase4/requests.csv) · [Cuts](../../evidence/phase4/branches.csv) · [Storage](../../evidence/phase4/storage.csv)

### Does a hot opening matter during a conversation?

Use a [two by three experiment](../../phase4/prefix_pace.py). Hold the allocation resident for all arms. Compare generating each listening interval normally versus retrieving previously stored quiet frames under each of `joint7`, `paced7` and `pacedb7`. Run the same 24 paced turns and eight interruptions per arm. Keep the same estimator by feeding it the measured service time of that synthetic interval when constructed, rather than predicting a live render from the much shorter hit. Log both observations separately. Require identical normal speech input and output, no extra stalls, no late or stale deliveries, and no material regression in speech timing. Check the encoded pictures up to the first departure. Measure time to first encoded packet at the local sink separately from total dispatch work and from the time between the end of the question and first sound. Cold graph setup, table construction, actual caller transport and device presentation are excluded.

The first full-size replay ran out of memory. The completed one used expandable CUDA allocator segments. Peak allocated memory was about 66 GiB in each arm. The [paced turns](../../evidence/phase4/warm_turns.csv) reproduced the first-packet effect, with a much smaller effect on speech.

| Schedule, fresh → resident | First packet median ms | Median paired ratio (minimum) | Median work saved per turn | First sound median / p95, ms |
| --- | ---: | ---: | ---: | ---: |
| joint7 → hot7 | 403.34 → 3.01 | 133.79× (114.00×) | 1,997 ms | 3,260 / 4,020 both |
| paced7 → early7 | 402.09 → 3.00 | 135.22× (94.75×) | 1,987 ms | 3,040 / 3,860 both |
| pacedb7 → earlyb7 | 406.31 → 3.00 | 135.66× (58.74×) | 2,004 ms | 3,101 → 3,100 / 3,996 both |

One hot7 turn gained 2.46 ms, one early7 gained 120 ms, earlyb7 gained 2.54 ms once and lost 40 ms once. All other pairs tied. The source-annotated answer interval medians for joint7 and hot7 were both 3.74–3.86 s on **annotated** traffic. All 72 warm turns delivered exact samples without a gap, insertion, overlap or late speech. Two direct turns had 2.46–2.54 ms gaps. The 24 warm [cancellations](../../evidence/phase4/warm_cuts.csv) had no stale speech or wrong prefix, though the local sink could still hold 699.58 ms of old motion. In the one filmed phase, one low-correlation window against joint7 affected both paced7 and early7, so retaining the prefix did not solve that scheduler issue. The test checks the digest of each issued silent packet up to departure. Only a cache hit must use the initial epoch. A generated silent packet after receipt may carry the new epoch and still have identical bytes.

### How much of an actual turn benefits?

Sum elapsed [renderer requests](../../phase2/stream.py) through each [recorded first turn](../../evidence/phase4/warm_turns.csv), including speaking work. The same Brick room opening was resident for the paired controls. For this accounting exercise charge its entire separate build (2,429.93 ms) to the cached side. First count it once over each row. Then ask what happens if we paid that same build cost every time. Each row after the header is its own reuse assumption.

| Recorded work | Direct total, s | Warm total, s | One build | Rebuild each turn |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic, 8 starts | 22.54 | 7.02 | 2.38× | 0.85× |
| Explanation, 8 starts | 37.59 | 21.99 | 1.54× | 0.91× |
| Search, 8 starts | 35.08 | 19.10 | 1.63× | 0.91× |
| All 24 starts | 95.21 | 48.12 | **1.88×** | **0.89×** |

All 24 pairs spent fewer milliseconds in renderer requests. Seventeen reused 185 delivered ticks, three used 169 and four used 153. Under the observed mean service and one measured build, the second use pays for construction on each recording. The model, graphs and portrait are already loaded. The accounting excludes concurrent users, changes in traffic mix, eviction and requests still running at shutdown. Elapsed request times include dispatch and thread delays. Neither the sum nor its ratio measures GPU billing, capacity or time to an answer.

## Experiment 29. When must a checkpoint be copied?

[PagedAttention](https://arxiv.org/abs/2309.06180) uses sharing and copy-on-write for a growing sequence. Our ownership problem is different. A CUDA replay must write at the same addresses on each new 16-tick prefix. An old listening midpoint might still need to be restored after the next prefix. The [ordinary workspace](../../phase3/workspace.py) saves the cost of restoring the *latest* prefix, but still copies that prefix when it's created.

In the [deferred version](../../phase4/deferred.py), keep one read-only claim on the cached features and both solver steps' keys and values. The same worker can immediately use them to generate speech. If the last reader disappears before the next writer, there is nothing to copy. If someone reads the tensors, follows a different restored branch or starts a new front, first save an independent copy of any surviving claim. A failed copy must leave the claim intact. This requires one serialized owner on the graph stream. It is disabled for the ordinary renderer.

Repeat four interruption checks with changing text, fallback to eager computation, actual overwrite and recovery of an older checkpoint. Require the same continuation and discarded tail as the [previous checks](../../phase3/guards.py). At 512 × 384 time 16 clips in shuffled order per arm. Compare ordinary snapshots, immediate release after continuation and retaining each prefix through one more writer. The final retained prefix per clip can be copied after timing so the overwrite comparison slightly favors retention. Require exact images and latent, random and audio state matches to the previous stack, lower median and p95 block time and no slower p95 front half or missed windows. A live call may keep more snapshots than a serial render.

### Measured effect of the reader's lifetime

Across the 16 matched clips in each arm, **all 48** matched the previous stack's rendered frames, terminal latents, audio and random state. The time samples include 82 full blocks per arm. Counts include one initial continuation. A read, a new writer and a release are distinct events.

| Snapshot lifetime | Copies on overwrite | Peak allocated GiB | Front p95 (ms) | Block median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Eager copy on creation | 0 | 47.15 | 304.68 | 465.55 / 475.86 |
| Drop after use | 0 of 83 | 44.31 | 299.39 | 460.09 / 470.42 |
| Hold through next write | 83 of 83 | 47.15 | 301.54 | 467.90 / 472.89 |

The [lease](../../phase4/deferred.py) cut peak allocation by **2.84 GiB** when the continuation was discarded promptly. This eliminated the copies in that arm, with a **1.2%** median block saving. Keeping old states live gave up the memory gain. No arm missed a 640 ms half deadline. Four separate rollback checks matched the earlier interruption guards. This is a serial renderer result. Measure retention in a queue before attributing any of the time saving to an interactive caller.

Four more pressure tests kept three checkpoints live, overwrote two in forward order and forced the third to be copied during restore. All 12 copies were on overwrite. Replaying old branches 24 times in nonchronological order matched saved images, decoder context and state.

## Experiment 43. Where can we keep an exact midpoint?

[LMCache](https://arxiv.org/abs/2510.09665) moves past computation out of device memory. [FlashOffloading](https://arxiv.org/abs/2611.07542) studies the cost of bringing it back. In the avatar, a fixed listening interval has one known midpoint. Move just those five optional snapshots to page-locked RAM, leave the much smaller full boundaries on the GPU, and load a single requested midpoint directly into the existing 16-tick suffix graph. Never accept caller data. Deduplicate positional inputs only when storage and shape agree. An overwrite, other branch or first use invalidates the staged copy. [Implementation](../../phase4/paging.py) · [Trial](../../phase4/midpoints.py)

Compare three arms in shuffled order at the 22 original cuts. Keep the midpoint on GPU, load at request, or **measure the load separately** just before the call to the renderer. The last arm is an upper bound on what could be hidden by overlapping with audio collection. Time the load and render together too. It earns no latency credit until the overlap works under pacing. Checkpoints must match on all five branch tests in experiment 3, including a recheck after releasing the original allocation and deliberately staging the wrong page. Report host and retained device bytes and check the actual change in allocated CUDA storage. The target is at least 90% less persistent GPU state and a staged render median within 5% of the hot reference. Holding a CPU copy has a real cost. A 12 GiB host reservation may be unjustified when a portrait is rarely used.

**Two layouts were necessary.** At tick 41 there is only one prior segment, and the graph-specific history is absent. The first attempt stopped there. The [first page](../../phase4/paging.py) now copies the actual short-history structure and recreates it only when this branch is used. The following four pages load directly into the captured continuation buffers. No synthetic page holds speech.

The [allocation audit](../../evidence/phase4/allocated.csv) reduced persistent checkpoint state from 12.31 GiB to 32.83 MiB per portrait (384×). The price is 11.69 GiB of pinned RAM per portrait and an initialization copy costing 6.74 s on the first portrait and 243 ms on the second. Device allocator deltas also include transient storage. The model, graph and running call still require memory in addition to these snapshots. All 22 branch points passed both transfers, including the subsequent eviction checks.

On ten [interior cuts](../../evidence/phase4/moves.csv), in-device median render was 183.4 ms, on-demand was 229.3, and staging first cost 52.5 ms then 175.7 ms for the render (228.2 ms median of sums). The slowest staged render still took 510.6 ms on a first branch. The staged renderer met the median criterion. This comparison does not demonstrate latency hiding or remove speech computation.

## Experiment 48. Can a page transfer fit under collection?

On the [paced replay](../../phase4/overlap_pages.py), compare ordinary rendering, host pages requested on demand, and identical pages with one optional preload. Do not keep the hot GPU table. Ask for a page only when the existing planner has no immediate work, actual reply samples are accumulating and the renderer may still use an interior point. Require three or more input ticks still missing and estimate ten ticks of render and send time. Submit on the same serialized owner as inference. Only a correct, current page can be reused. A wrong guess cannot authorize a cut, release speech, change a deadline or consume samples. The observed compute mean still uses actual setup costs, never the hit times.

Repeat 24 ordinary and eight interrupted turns per policy. Check the same input, ordered prefix, audio, gaps, motion after cancellation and first-sound delays as experiment 3. Count predictions, useful reads, completed transfers before dispatch and unhidden work separately. Log the first departure from the opening, including departures without a usable midpoint. Compare the same interior cuts to demand paging. Require a median at least 30 ms earlier for these **renders**, no added deadlines missed or audio errors and no worse first-sound p95 before suggesting a call trial. A prediction improving renderer service need not move a single spoken packet.

**Outcome.** Four of 32 cases used a midpoint. All four preloads were complete before dispatch, saving about 53 ms at each corresponding render. The other five predictions were unused. Across 24 ordinary [turns](../../evidence/phase4/page_turns.csv) prefetch and direct generation both gave 3,260 / 4,020 ms to first sound (median / p95). Peak allocation was 53.81 GiB in this process, compared with 65.9–66.1 GiB with the resident table. All 24 prefetch turns preserved audio and met deadlines. The eight [interruptions](../../evidence/phase4/page_cuts.csv) per arm muted correctly, while maximum holds after interruption were 25.58 ms direct, 84.67 ms on demand, 44.21 ms prefetch. Four useful loads are insufficient for a rollout recommendation. [Transfer records](../../evidence/phase4/page_signals.csv)

Keep the outliers. In the on-demand case for math at phase 4, the silent cache hit at tick 57 took 2,045 ms and left a 970.79 ms gap. It preceded speech at tick 153 and requested no host midpoint. The longest poll gap was 21 ms. A different direct-render turn had a 110.08 ms gap, maximum collection of 327 ms and maximum poll interval of 330 ms. There is insufficient timing inside the 2,045 ms hit to attribute it to a particular operation.

## Experiment 50. Do we need the renderer to service a hit?

Experiment 48 still eagerly materialized the GPU cursor, copied RGB data and synchronized the device at every quiet hit. A user can leave the opening at only one branch. Keep a private ledger of its valid checkpoints and delay materializing any model state until the first miss. Enforce an [immutable CPU backing](../../phase4/sealed.py) for each RGB array, motion grid and compressed packet. Only the sealed codec may consume borrowed frames. The first miss loads a fresh renderer, rebinds the retained states to its private session, restores the necessary cursor and disables reuse for the remainder of the call. The foreground scheduler and model remain unchanged.

[Check both portraits](../../phase4/lookup_trial.py) at all 11 exits against the equivalent eager reader. Require the same encoded and decoded prefix, two raw spoken halves, PCM, billed transfer count and final state. Compare six matched repetitions each, separately charging immutable construction, and explicitly attempt writes through exported arrays. Then repeat 24 [paced turns](../../phase4/overlap_pages.py) and eight cancellations per arm with the same prefetch planner. Require at least 2× faster opening lookup, no ordinary audio errors or late branches, and no greater than 5% increase in median first speech render or p95 first sound. Keep all outliers. A clean repeat cannot determine the cause of a single past stall.

**Observed.** On all twelve [warmed 7.4 s openings](../../evidence/phase4/lookups.csv) the stored video bytes agreed. Sum render plus encode per use. Median cost dropped from 14.85 to 1.13 ms, a median of 13.77× on paired ratios, for 32.81 ms extra to seal the whole bank once. All [44 continuation checks](../../evidence/phase4/forks.csv) matched including state, raw speech frames, PCM and the decoded prefix. The first speech half on an interior cut cost a median 229.58 versus 230.13 ms, and on the other cuts 296.91 versus 296.54 ms. No rebuilds.

| Input to the replay | First video packet median / p95 (ms) | Total rendering median (ms) | First speech render median (ms) | First voiced sample median / p95 (ms) | Worst hold after interruption (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 414.30 / 445.96 | 4,444 | 189.58 | 3,260 / 4,020 | 27.29 |
| Paged, prefetch | 3.19 / 3.43 | 2,404 | 190.14 | 3,260 / 4,020 | 76.50 |
| Paged, prefetch and read-only | 0.92 / 1.62 | 2,382 | 183.12 | 3,260 / 4,020 | 28.08 |

The paired median first-packet ratio for direct versus read-only was **451×**, minimum 179× in [24 replays](../../evidence/phase4/lookup_turns.csv). This measures worker launch to output at a local sink with prepared resources. First sound tied in all pairs. Four openings ended at 153 ticks, three at 169 and seventeen at 185. The first-packet cost excludes advance construction. Experiment 67 charges it. Normal audio was exact. All [eight cuts per arm](../../evidence/phase4/lookup_cuts.csv) muted cancelled audio, but stale motion still reached 699 ms and a hold remained. The read-only path passes the lookup test. Long pauses up to 154 ms between service polls still occurred. These results do not establish a fix for interruptions or an improvement at a phone.

## Experiment 67. How much reuse pays for a listening cache?

The earlier warm lookup started with a resident bank. [This trial](../../phase4/lifetime.py) measures a complete construction per portrait. It includes quiet denoising and decoding, encode, pinned transfer of checkpoints, reclamation of the temporary table and immutable copies. The direct path uses the identical renderer without borrowing outputs. Both begin with the same model, portrait session and CUDA graphs available. No concurrent clients, clock pacing, spoken frames, network transport, speech model or receiver work enter this timer.

For each portrait run eight groups of 32 requests. In each group balance which method runs first and shuffle the order. Use the 24 observed lengths from experiment 50 plus eight earlier cuts. The fixed stress mix has 17 openings of 185 ticks, three of 169, four of 153 and one of every earlier supported length from 25 through 137. This weights long openings heavily and is not an estimate of traffic. For each pair compare every raw picture including any speculative second half and all video payload bytes up to the chosen cut. Check the empty audio metadata, monotonic ticks and cached request count. Reject the run on any difference.

From the [paired rows](../../evidence/phase4/life.csv), divide cumulative direct service by cumulative cached service **plus one full build for that portrait**. Include session binding and packet assembly. Report the separate effect of charging an offline full RGB scan to both arms, and the counterfactual of rebuilding at the measured cost on every request. A 100× claim requires both portraits to meet it on the 256 measured openings with construction included. A hit is meaningful only while everything defining the prefix stays fixed. A new seed, mutable model, changed prompts, new character or real speech precludes that assumption.

Repeat in a fresh process with [PyTorch 2.7 parallel page registration](https://docs.pytorch.org/docs/2.7/notes/cuda.html) and eight mapping threads. Its [allocator](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/aten/src/ATen/cuda/CachingHostAllocator.cpp) reuses pinned allocations. Compare the first portrait with the first and the second with the second. Keep the same shuffled positions, full service repeats and a separate speech continuation audit at all 22 checkpoints. Require identical aggregate fingerprints across processes. The [setup breakdown](../../evidence/phase4/life_build.csv) separates generation, offload and freezing. The offload timer includes both host allocation and transfer. An allocator comparison tests the combined configuration. A single process per option cannot establish an expected cold-start distribution.

**Change the host allocation layout.** The first baseline construction spent 6,805 ms in offload, the second 243 ms. Even with parallel registration, the first offload took 3,578 ms. The first cold result motivated a third experiment. [LMCache, Section 4](https://arxiv.org/html/2510.09665v1) groups small KV operations into larger chunks and pipelines I/O with inference. Here the renderer already has its target addresses. We can share the *allocation* for unrelated tensors without sharing their values or changing the device copies.

Reserve [48 host blocks](../../phase4/slabs.py) of 256 MiB each while rendering the fixed opening. One helper thread allocates host memory. One renderer still issues every device copy and waits for them. Inside each block, fit each distinct history field at a 256-byte boundary, preserving its dense layout. Never return a field to the pool before releasing its bank. Abort on exhaustion. Pinning 12 GiB for a single character is expensive. [NVIDIA's guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory) cautions that excessive pinning can degrade the rest of the system. This job is a ceiling test on a dedicated host, with no caller data in the shared bank.

Rerun the full shuffled workload and exact continuation audit, including thread startup and any wait to join. Keep the same registration settings. Require matching outputs, all previous gates, and ≥100× direct service divided by (one build + all 256 silent requests) on **each** portrait for the scoped reuse target. Report the same ratio on the first 100 requests, with any 32-request group removed, using only the 64 earlier cuts or the 192 later ones, and with repeated picture comparisons counted. The 256 requests are a stress mix chosen in advance. None is a new conversation. Allocating while rendering changes both memory layout and overlap. A timing change in this arm alone cannot separate their contributions.

![Cumulative service and build cost on two portraits](../../evidence/phase4/reuse.svg)

| Fixed opening in run order | Set up bank | Render 256 directly | Build and serve 256 | Ratio | With repeated RGB audit | Rebuild every request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07 | 3.60 s | 501.33 s | 3.89 s | 128.97× | 62.96× | 0.54× |
| 02 | 2.72 s | 504.48 s | 3.02 s | 166.90× | 70.98× | 0.72× |

All 512 [paired requests](../../evidence/phase4/life_slabs.csv) matched. Each portrait had the same prefix and restored-state witness under all three construction methods. One comparison of both paths consumed 60.91 GiB peak allocated device memory. At the [first build](../../evidence/phase4/life_build.csv) the pool mapped host pages in 1.74 s under 3.18 s of priming. The transfer phase then took 243 ms. At the second build mapping took less than 1 ms. [5,020 fields](../../evidence/phase4/life_allocation.csv) fit into 47 of the 48 blocks per bank. The initial construction improvement mainly occurs when starting with a cold allocator.

The 100× result applies only to **batch service of this repeated opening**. At 100 requests, ratios were 52.78× and 69.53× in run order. After 195 and 147 requests respectively the ratio stayed above 100×. Omitting any one balanced group of 32 left at least 113.84× and 147.81×. Keeping the 192 later cuts alone produced 110.43× and 143.49×. Keeping only the 64 earlier cuts gave 21.22× and 28.17×. These are sensitivity checks on one trace per setting, sharing the original setup charge. They are not fresh runs.

The experiment passes the scoped renderer test. It gives no reason to pin this much memory for uncommon characters, keep the same seed on every real call or expect an earlier answer. The 24-turn receiver test in experiment 50 still governs the latter question.

### How much of that memory has to stay pinned?

[ZeRO-Infinity, p. 8](https://arxiv.org/pdf/2104.07857) motivates repeatedly using a limited number of pinned buffers. For this test keep all silent checkpoints on the CPU and compare three ways to restore them. The control stores them in the full 12 GiB pinned pool. The second stores the same tensor values in ordinary RAM. The [third](../../phase4/bounce.py) copies that ordinary storage through two pinned buffers of 48 MiB each, overlapping the next CPU copy with the current GPU transfer. A completion event protects each buffer before reuse. Only the renderer issues CUDA transfers. The two smaller alternatives still store a full copy of the history in ordinary RAM. Pinned amounts refer to application reservations, excluding CUDA driver internals.

Use both portraits and all five interior cuts. With model, portrait and graphs resident, first render the in-device continuation for a control. Rotate the three transfer methods so each appears once in every position per cut. Verify the coded opening, decoded prefix, spoken pixels, PCM, ending state, actual use of one prefetch, invalidation on an unrelated write and thermal counters. Time transfer *and* rendering, separately and added. This comparison keeps all layouts side by side for the controls. It cannot measure the peak memory of a standalone service.

Experiment 48 allows as little as three input ticks to load a page. To keep the existing scheduling policy require every transfer within 120 ms, a p95 first render within 5% of the pinned reference after staging, and no additional 640 ms misses when charging both times. Show the physical payload, allocated buffers and load times even for a rejected method. Success would justify a paced check. The sum of transfer and render alone does not measure speech delay at a receiver.

**Keep the bounded transfer for a paced replay.** All 90 restorations recovered the exact continuation. The 12,556,959,744 bytes of state remain in RAM (11.69 GiB per prepared opening). Application-pinned storage fell from 12 GiB to 96 MiB, a factor of 128. This saves pinned memory while keeping total memory and model FLOPs unchanged. The first side-by-side comparison exhausted available memory near its end. The completed comparison released unused resident references before continuing. Only complete paired observations enter these results.

| Storage | Transfers | Median / p95 / slowest, ms | Above 120 ms | Render p95, ms | Combined median, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pinned | 30 | 52.54 / 52.82 / 52.86 | 0 | 409.32 | 227.89 |
| Ordinary | 30 | 289.06 / 302.82 / 305.52 | 30 | 406.37 | 467.88 |
| Ordinary with two 48 MiB buffers | 30 | 81.06 / 83.66 / 84.51 | 0 | 403.45 | 257.09 |

No combined observation exceeded 640 ms. Ordinary memory alone failed the overlap window every time. [Measurements](../../evidence/phase4/staging_times.csv) · [Reservations](../../evidence/phase4/staging_memory.csv)

## Experiment 79. Is two-buffer staging fast enough during a reply?

Experiment 67 measures isolated transfers. A reply also has to arrive on time while the worker processes new speech. Rotate ordinary rendering, the same fixed opening with all branch pages pinned, and an equivalent bank in ordinary host memory using two 48 MiB pinned buffers. Construction and page registration finish before the clock starts. Reuse the same one-GPU owner, decoder, speech arrival order and cancellation receipts. Count actual transfers from the ordinary bank, compare the first encoded listening packet separately from the first audible sample and inspect holds at each of the eight cuts. [Storage comparison](../../phase4/stage_pace.py) · [Requirements](../../PHASE4_RUN.md)

The sealed opening made the first listening packet available immediately in both cache arms. On 23 of 24 turns all three paths had the same first audible sample. Only the explanation at phase 24 changed (3,520 to 2,880 ms). Hence a 60 ms difference in marginal medians corresponds to a median paired saving of **zero** and mean paired saving of 26.7 ms. The first sound and the first substantive answer are separate.

| Opening | First packet median / p95, ms | First sound median / p95, ms | Clean turns | Clean cuts | Max hold after cut, ms | Last old motion, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Render | 415.84 / 435.28 | 3,320 / 4,020 | 24/24 | 8/8 | 26.67 | 699 |
| Locked | 1.05 / 1.32 | 3,260 / 4,020 | 23/24 | 8/8 | 77.79 | 700 |
| Two buffers | 0.99 / 1.41 | 3,260 / 4,020 | 24/24 | 8/8 | 27.04 | 700 |

The two-buffer path moved 23.05 GiB of host data over the 32 calls. The locked budget for that bank falls from 11.69 GiB to 96 MiB. Both banks were present for this experiment, so this is not a measurement of total process memory. Predictions succeeded on only 4 of 9 requests in the bounded case. Its slowest transfer took 305.5 ms, with at least 48.6 ms of lead on every requested transfer. The small sample does not establish a tail guarantee.

**Inconclusive under the registered clean-run rule.** One locked-bank explanation had a 12.54 ms gap despite exact source samples. There was no page copy on that turn. The longest control poll was 202.62 ms with a 203.38 ms garbage collection. A causal test needs explicit timing of a collection. [Calls](../../evidence/phase4/stage_turns.csv) · [Cuts](../../evidence/phase4/stage_cuts.csv) · [Copies](../../evidence/phase4/stage_signals.csv)

## Experiment 86. A controlled pause on a warm bank

Repeat the same three storage modes with a forced whole-heap collection in each call, repeating in a protected worker. Keep a fresh unreachable cycle after the freeze. Its deletion confirms new cycles are still collectible. An extra full collection and the optional freeze precede each timed trial. These are dedicated research processes. [Isolation](../../phase4/heap_policy.py) · [Schedule](../../PHASE4_RUN.md)

**Keep the staging result, reject the pause change as a complete interruption fix.** The warmed-object freeze reduced the forced scan by >99% in all three comparisons. All 192 probes freed the new cycle and kept automatic collection enabled. The pre-call cleanup and freeze together took a median 150–152 ms in the protected processes. This moves a cost outside the measured reply interval. The largest observed collection inside a reply fell from 224 to 0.92 ms. Only maximum collection time and the explicit probe were recorded. The trace cannot give a complete count of background collections.

| Storage | Median probe before → protected, ms | p95 cut dispatch error, ms | Cuts with holds before → protected | New holds |
| --- | ---: | ---: | ---: | ---: |
| Ordinary renderer | 150.85 → 0.65 | 140.29 → 1.46 | 2 → 1 | 0 |
| Pinned | 153.74 → 0.53 | 139.20 → 1.72 | 0 → 2 | 2 |
| Two buffers | 155.12 → 0.53 | 144.74 → 0.93 | 1 → 2 | 1 |

For all six groups of 24 ordinary replies, first sound was 3,260 ms at the median and 4,020 ms at p95. No normal audio was lost or late. The protected two-buffer worker delivered its first cached packet in 1.50 ms versus 1.40 for pinned. The maximum staging queue wait was under 0.27 ms in both workers. The full-bank replacement with two 48 MiB buffers passed the storage comparison in this protected run. It did not shorten first speech.

Every cut muted old audio. Measuring from actual dispatch adds as much as 144 ms of remaining motion in the faster loop. As in experiment 49, this clock starts later in the stalled loop. From the **scheduled** interruption to the last already issued speech video, 21 of 24 pairs ended together and three ended 640 ms sooner with protection. None became later. The protected groups still had a median 502.5 ms of old motion. No process-level switch removes packets already in flight. Keep the original failure flags and the two clock readings.

[Forced scans](../../evidence/phase4/scan_scans.csv) · [Protected](../../evidence/phase4/safe_scans.csv) · [Cut controls](../../evidence/phase4/scan_cuts.csv) · [Protected cuts](../../evidence/phase4/safe_cuts.csv)
