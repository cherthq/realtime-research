# Phase 4.5 results on one H100

**Keep the four-step acceleration for research. Keep 512 × 384 for the next interactive trial.** The graph reproduced every pixel and saved state of the corresponding four-step control on the public panel. Splitting a render changes its available speech context. It can also change how a person moves and how long the image stays stable.

[Full report](../../PHASE45.md) · [Public replication](../../phase45/EXTERNAL.md#reproduce-the-public-input-timing-check) · [Methods](../../phase45/METHOD.md) · [Audit the tables](../../phase45/README.md#check-the-supplied-evidence) · [Run history](results.tsv)

## Speed at unchanged output

All rows use the same 20 synthetic StreamEval development inputs, 1,648 complete blocks per path, four denoising steps and one H100. The renderer has a 25 Hz source clock and a 24 FPS display cap. Times cover warm computation through synchronized RGB readback. Compute ratios use the median of the 20 per-input ratios. The separate baseline with prompt caching ran in a different process.

| [Comparison](external_speed.csv) | Pooled median before → after | Across inputs | Deadlines missed |
| --- | ---: | ---: | ---: |
| 32 ticks, standard worker | 890 → 434 ms | 2.05× | 0 → 0 |
| 32 ticks, worker with prompt caching | 866 → 434 ms | 2.00× | 0 → 0 |
| Two replaceable 16-tick packets | 1,723 → 740 ms | 2.33× | 3,296 → 0 |

![Per-packet deadlines and distributions](deadlines.svg)

The first and second halves each get 640 ms. The optimized version needed [491 and 359 ms at p95](external_spread.csv). In the separate [paced 512 test](paced_half_service.csv), the smallest remaining margin was 82 ms. The split lets the worker replace an unpublished second half on interruption. A whole block is still faster when the complete audio window is available.

## What the speedup buys

* **Movement.** Across [eight portraits and 24 half-hour renders](long_ratios.csv), the four-step split retained 97%, 96% and 99% of the whole-block median paired shoulder displacement at 320 ms, 1.28 s and 2.56 s. The two-step adapter retained 65%, 60% and 57%. The four-step split also lost some motion on [shorter material](seed_effects.csv). Movement alone cannot tell us what looks natural.
* **Capacity.** Two buffered whole-block streams in one warmed process produced all [470 blocks](shared_matches.csv) on time and matched their isolated controls over five minutes. The later stream had up to 1,026 ms of delay including its local wait. These are rendering results only.
* **Conversation.** On the [local audio replay](turns.csv), feeding newly arrived speech during rendering advanced two of twelve starts by 640 ms. The other ten tied. Trying a partial opening advanced five of 24 but caused a new gap on one. Both paired medians were unchanged. No phone playback measurements were taken.
* **Delivery.** Across eight five-minute sessions the second process received all [3,760 half packets](sink_service.csv) before their first scheduled reads, with at least 64 ms left. No audio read was 10 ms late and no displayed frame check was 40 ms late. The test supplied the 920 ms initial audio window and allowed 640 ms to render and transfer it. The 30-minute repeat delivered all 2,814 packets with at least 53 ms left. One audio read ran 10.24 ms late with the data already available. Neither test used a phone.
* **Resolution.** A [matched picture test](detail_metrics.csv) favored 640 × 480 by 1.28 MUSIQ points at a common 512 grid. The [four-seed repeat](size_effects.csv) found about 13% less net shoulder movement at the middle scale. Extra movement during silence was inconclusive. The [best tested 640 release schedule](pack_clock.csv) left only 6.5 ms at its tightest point.
* **Shared GPU.** In separate [short mixed bursts](heap_summary.csv), excluding warmed Python objects from later garbage collection scans cut missed deadlines from 16 and 18 to zero in both comparisons. The longest collection overlap fell by 175× and 157×. This is one CPU pause. A continuous mixed workload triggered a thermal slowdown. Two live users remain unqualified.
* **Continuous calls.** The same change [cut the worst local delivery time](tail_effect.csv) by a median 119 ms across eight matched five-minute trials. Both arms received all packets in time. [Late 10 ms audio callbacks](tail_times.csv) increased from one to three, so we stopped before the longer test. All four packets were already available.

## Open quality issues

* Half-closed eyes, lip timing and green patches still occurred. A 40 ms change to sound conditioning reduced the [measured timing error](offset_effects.csv) but damaged images. Combining it with a weak exposure correction still introduced [223 dark frames](joint_visuals.csv) in a single public case.
* A [weak exposure correction](cohorts.csv) reduced frames below half the initial light from 581 to 4 in the original eight half-hour pairs. Only three portraits had dark frames in the control. Overbright frames rose from 49 to 86. A [second study](challenge_rates.csv) on new seeds and audio removed 78 dark and 6,027 overbright frames. Almost all the overbright frames were on one portrait, and serious [color errors](chroma_costs.csv) remained.
* No resolution, prompt or correction has passed an independent human preference test. The automatic checks measure risks and potential gains. The controlled renderer test does not follow a complete public interaction benchmark. It establishes neither a state-of-the-art ranking nor a 100× render speedup.

## Next decision

Give reviewers the paired early and late clips without method labels, including examples where a face vanishes or a background changes. Then compare the selected renderer against the current system in a real session, with the same audio and device. Measure the end of the caller’s question to the first audible answer separately from the greeting. Preserve the current demo until both tests pass.
