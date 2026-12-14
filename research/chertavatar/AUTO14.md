# One-render history repair, 14 December 2026

**Question** Can we approximate the extra uncued render in [selective history](SELECTIVE_HISTORY.md) for the *next* block while preserving the video actually displayed? This is offline research. Neither the checkpoint nor serving code changes.

## Decision

Keep the live demo unchanged. The learned single-render repair failed on unused portraits. The ordinary listening cue reduced false openings across thresholds, but weakened some first words. Brightness alone shifted landmark-based timing estimates, so the next training decision needs independent annotated restarts. The most useful engineering lead is a bounded display adjustment for moderate exposure drift. The long-silence blackout is a separate generator failure. See [the recovery experiment](#recovery-protocol-1338) for the diagnostic.

[Trial ledger](AUTO14.tsv) · [Reproduction](AUTO14_REPLAY.md) · [Phase 1](PHASE1.md)

This study adapts the fixed-comparison loop from [Karpathy’s autoresearch](https://github.com/karpathy/autoresearch). It uses the existing avatar renderer and fixed replay tasks. The five predictors have equal update budgets. Later tests use equal inputs within each panel and include failures. All runs are offline on one existing H100. No benchmark submission, new recording collection or change to the demo.

## Protocol locked before fitting

- Reuse the Phase 1 worker, weights, 512 × 384 BF16, two solver evaluations, 25 Hz model clock and 24 FPS presentation cap. One pass means one full two-step render. Use the same seven ticks of lookahead. Never replace the visible decoder context with a hypothetical one.
- Generate 32 seeded synthetic sound trajectories of 24 blocks. Save cued and uncued targets from identical state and RNG only when the bounded cue fires. Learn the uncued minus cued video residual. No real conversation clips enter fitting. Split by trajectory, with 24 fit and 4 validation on call03/04, then 4 reserved on call07/02. These are fixed demo images, not a sample of the population.
- Use a fixed number of optimizer updates per variant. Change features or mixing one at a time. Select on validation mean of per-block squared errors divided by the squared error of leaving history unchanged. Score after rounding to BF16. Report aggregate energy ratio as well. Both ratios must beat 1 to count as useful reconstruction on the reserved trajectories. Run the best variant as a diagnostic even if this fails. Never use the reserved set to select weights.
- Compare matched joint, bounded, full predicted repair and predicted repair outside the mouth. Start with the prior eight restarts and six short impulse responses. Check exact controls, first displayed block, decoder history, audio and RNG. Report propagation over four successors. Advance promising candidates to all 32 onset positions on two portraits. Treat repeated positions as correlated measurements on one recording. Report flagged sources separately.
- Use the [Phase 1 gates](PHASE1.md) including 100 ms median absolute opening error, no worse p95, no new misses, first-word losses, jumps or deadline misses and at most 5% extra p95 compute over joint. Compare quiet-mouth errors to the bounded cue. Use complete block times, not speech latency. No promotion on a pilot or on reconstruction alone.
- Preserve failed results. If the residual is unpredictable or fails behavioral checks, diagnose the source of error and compare a simpler one-render intervention. Keep synthetic targets, clips, weights and traces private. Stop these experiments by 14:00 Malaysia time.


## Progress log, Malaysia time

| Time | Trial | Observation and next decision |
| --- | --- | --- |
| 10:40 | Paired targets | 32 synthetic trajectories, 768 blocks. The cue fired on 670. Split 502 / 86 / 82. |
| 10:56 | Five predictors | 2,000 updates each, same batches. The current-block network won on validation. Relative squared error 0.9961 per block and 0.9834 pooled. Reserved results 1.0847 and 1.0147. Only 11/82 wins. Reject. Four larger models peaked on validation at the first update. |
| 10:57 | First replay | Halted by a checksum. The auxiliary portrait panel reused a recording key and overwrote a grid lookup. Restricted the archive to the original grid. Discarded that run and reran all controls. |
| 11:03 | Corrected replay | Both learned routes tied bounded on all eight opening times at 24 FPS, including the same weak first word. The reversed direction won one timing comparison. No support for the learned correction. |
| 11:09 | Cue placement | Applying the cue only on solver step two lowered median error to 80 ms but raised false openings to 19/96 and p95 to 292 ms. Keep both steps. |
| 11:10 | Continuous release | Compare four PCM envelopes with both controls over all shifts. No portrait ID, labels or lookahead extension in the policy. |
| 11:11 | Exposure follow-up | Plan a separate long diagnostic. Center low-frequency generator state against its own silent warm-up. Test global, 3 × 4 and token means separately. Keep the mouth mask and actual decoder history fixed. No assumption that this addresses speech timing. |

### Matched pilot

Eight offsets across two portraits of one recording, four offsets each. Error is absolute mouth opening timing against the recorded reference at the 24 FPS presentation mask. The last two columns report mean RGB difference outside the mouth to the joint control within each block, median over six different one-cue trajectories. Differences do not measure quality or naturalness.

| Arm | Median / p95 ms | False-open ticks / 96 | First-word losses | Compute p95 ms | Successor 1 | Successor 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint, repair run | 180 / 292 | 36 | 0 | 547 | 0 | 0 |
| Bounded | 100 / 160 | 9 | 1 | 556 | 1.085 | 2.214 |
| Predicted history | 100 / 160 | 9 | 1 | 568 | 1.108 | 2.290 |
| Protect mouth | 100 / 160 | 10 | 1 | 550 | 1.150 | 2.304 |
| Reverse prediction | 100 / 160 | 8 | 1 | 550 | 1.041 | 2.598 |
| Joint, placement run | 180 / 292 | 36 | 0 | 555 | 0 | 0 |
| Step 1 only | 160 / 306 | 24 | 1 | 555 | 0.798 | 2.140 |
| Step 2 only | 80 / 292 | 19 | 1 | 564 | 0.760 | 2.107 |
| Layers 16–23 | 240 / 320 | 39 | 0 | 556 | 0.706 | 2.116 |
| Layers 24–31 | 100 / 200 | 13 | 1 | 558 | 1.074 | 2.320 |
| Internal audio stream only | 160 / 320 | 34 | 0 | 555 | 0.685 | 1.771 |


### Cue release, 11:29

For a cell with no speech, measure how far away the next active tick is within the seven available ticks. Release maps distances 0–6 to a linear gain starting at 0.25. Hold keeps full strength if no speech is visible. Ramp combines these. Overlap additionally assigns partial weight in a mixed cell only where at least five ticks belong to a sustained pause and are clear of speech for the following three ticks. Power threshold remains −46 dBFS.

| Method | Median / p95 ms | False opens / 768 | Losses / jumps | p95 compute ms | Better / tied / worse vs bounded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 180 / 320 | 333 | 0 / 0 | 556 | 7 / 21 / 36 |
| Bounded | 120 / 240 | 82 | 1 / 1 | 558 | 0 / 64 / 0 |
| Release | 120 / 240 | 84 | 2 / 2 | 560 | 8 / 42 / 14 |
| Hold | 120 / 240 | 82 | 2 / 1 | 558 | 1 / 63 / 0 |
| Ramp | 120 / 240 | 84 | 3 / 2 | 558 | 9 / 41 / 14 |
| Overlap | 120 / 234 | 78 | 3 / 2 | 561 | 9 / 42 / 13 |

Reject all four. Under the bounded policy, call02 had 79 false-open ticks and median signed error −60 ms. Call07 had three and +120 ms. Each used a different seed, so cross both portraits with both seeds before attributing this to appearance.

### Long replay design

Same Brick room recording and 480 consecutive blocks as the [scale study](SCALE_RESULTS.md), scoring every fourth native tick. Each history correction adds one eighth of the warm-up minus current mean, clipped to ±0.25 before scaling. Temporal averaging is over the entire completed block. Spatial averaging is global, bilinearly expanded from 3 × 4 tiles, or one average per token. All three protect the fixed mouth region. The displayed video and decoder history are untouched. Compare maximum and p95 absolute shift of cycle brightness, shirt RGB and chroma to the matched bounded run. Check silence, head/torso motion and aligned crop correlation alongside drift. A shirt patch can move in and out of view. Inspect the worst cycles visually. Repeat a promising setting on a new seed before making any judgment.


### Crossed seeds, 11:56

Fill the two missing combinations using the same 32 shifts. At 24 FPS the cue produced the following results.

| Portrait | Seed | Median signed error | Median absolute error | False-open ticks / 384 | First-word losses | Jump flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| call02 | 12029 | +80 ms | 80 ms | 20 | 4 | 1 |
| call02 | 12030 | −60 ms | 120 ms | 79 | 1 | 1 |
| call07 | 12029 | +120 ms | 120 ms | 3 | 0 | 0 |
| call07 | 12030 | +40 ms | 80 ms | 58 | 1 | 0 |

The same seed change added 59 false opens for call02 and 55 for call07. Both inputs matter. Two seeds do not estimate population effects. Next split the RNG stream into warm-up, earlier continuation, block before restart and restart onward, testing all 16 combinations at all even offsets on each portrait. Each branch uses a real prerecorded restart label to locate the swap. This is for diagnosis only.

### First long tests, 11:49 and 12:11

| Seed | Method | Peak brightness shift | Peak shirt chroma | Quiet openings / 400 | Median head / torso | Final face correlation | Block p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 170910 | Bounded | 20.70 | 31.46 | 0 | 0.662 / 0.213 | 0.897 | 557 |
| 170910 | Global | 5.67 | 4.65 | 0 | 0.712 / 0.234 | 0.866 | 553 |
| 170910 | Tile | 4.12 | 30.65 | 1 | 0.715 / 0.278 | 0.884 | 555 |
| 170910 | Token | 5.59 | 4.04 | 28 | 0.706 / 0.259 | 0.879 | 551 |
| 170911 | Joint | 19.32 | 4.40 | 8 | 0.579 / 0.194 | 0.888 | 547 |
| 170911 | Bounded | 24.08 | 6.64 | 1 | 0.537 / 0.200 | 0.858 | 549 |
| 170911 | Global | 8.90 | 7.80 | 1 | 0.581 / 0.198 | 0.892 | 549 |

Every track had 3,840 valid samples. Head and torso are flow proxies in pixels per 160 ms. Final face correlation uses the last nine cycles and the first generated crop. All 480 sampled bounded blocks matched the archive on seed 170910. Zero missed block deadlines.

**Reject global centering.** A small sampled shirt patch missed obvious color changes elsewhere on the clothing. A wider post hoc screen measured the peak absolute change in percentage of high-chroma pixels in the lower central rectangle. It reached 15.08 and 12.13 percentage points under global correction, compared with 6.19 and 0.07 for bounded. This proxy includes skin and moving background. The private contact sheets show pink and orange streaks. Tile also changed garment colors, while token reopened the mouth in silence.

Next isolate the face from token centering by dilating the protected area around the lips, with full gain, half gain, or gain attenuated by within-block motion. Inspect private samples regardless of scores.


### Face protection, 12:31

Extend the static mask three cells to each side of the mouth, five up and two down. On 170910, full gain had the best compromise on brightness and color. Its peak brightness shift was 9.44 levels and the shirt patch’s maximum chroma shift was 4.85. The larger torso region showed no measurable rise in the cycle median proportion of strongly colored pixels. However, the lips crossed the threshold on 8/400 quiet samples, in blocks 210 and 248. Torso motion reached 0.270 versus 0.213 for the control and final face correlation was 0.878 versus 0.897. Greater motion does not by itself mean better motion.

Half gain had peak brightness shift 22.46 and shirt chroma shift 53.63. Motion attenuation gave 11.62 and 4.33, with final face correlation 0.821. Drop both. Check full gain on 170911 and compare to applying it only when at least one of the current 32 ticks is active. This uses the existing −46 dBFS threshold. The fixed face mask is portrait-specific and can miss a moving head.

### Noise intervention, 12:45

One recording, two portraits, 16 even offsets each, 16 combinations per cell, 512 clips. All 64 uniform-seed controls matched their archived outputs exactly. The harness rendered 1,448 unique continuation branches, sharing identical prefixes. RNG advancement was checked against separate unmodified trajectories. The anatomical results are phase-sensitive. A measurement window can start with the lips already parted.

| Changed noise source | Mean absolute change to signed opening time | Fraction changed | Share of timing variation from main effect |
| --- | ---: | ---: | ---: |
| 89-tick warm-up | 118.9 ms | 75.4% | 18.8% |
| Continuation before previous block | 93.9 ms | 71.1% | 7.7% |
| Block immediately before restart | 112.7 ms | 80.9% | 12.9% |
| Restart block onward | 87.3 ms | 66.0% | 13.5% |

The first column averages absolute differences from toggling one factor in 256 matched pairs, with the other three fixed. It measures sensitivity, not error reduction. Orthogonal contrasts within portrait and offset attribute the remaining 47.1% to interactions across factors. The denominator is within-cell timing variance on this finite grid only. No population inference. The first-word excursion main effects were largest for the restart and previous blocks, at 17.5% and 16.8%.

Next split the warm-up state into the first persistent reference block and the last video block. Exchange each or both between seeds after warm-up, holding continuation noise fixed. Include a cheap candidate averaging the three non-reference cells of the initial block. After the swap, a minimum 60 ticks of padding precede the measured clip. The oracle swaps cannot be used as a live policy.


### Second seed, 13:00

**Reject the face-protected and speech-only variants.** On seed 170911 full face protection turned the scene nearly black during silence. Peak brightness shift reached 101.62 levels and 75 of 3,840 face measurements were missing. The 26 observed quiet openings therefore understate possible failures. Restricting the correction to blocks with speech still gave 32.65 levels and 11 quiet openings. The repeated unmodified bounded control had 24.08 levels and one opening. The same intensity correction can behave very differently inside a recurrent generator from one seed to another.

### Display-only screen, 13:03

Instead of writing to the generator, apply a bounded, monotonic RGB lookup table to each final frame. Initialize from the first usable frame. Ignore changes below 1.5 luma levels. Limit the correction to 18 levels, slew the internal offset at 12 levels/s and filter with a 700 ms time constant. The operation waits for no future frames. For an extreme change over 42 levels, bypass correction. This cannot repair a failed generator. Reset on a scene switch.

At 6.25 samples/s, the peak cycle shifts fell from 12.57 to 2.91 and 19.32 to 8.82 on the two joint controls. On bounded they fell from 20.70 to 6.12 and 24.08 to 10.73. On the failing near-black track the shift remained over 100. Local illumination was still unstable. Display processing used about 0.23–0.27 ms per sampled frame at p95 on the host CPU. This retrospective test uses the same tracks that motivated the method.

For a full-cadence check, compare the same method with a smoother tone curve (eighth-level offsets, parabolic roll-off, attenuated near bypass). Replay the original joint renderer on call07/170911, call07/170912 and call02/170912. Only the first is a repeat. Evaluate every presented frame, consecutive-frame brightness changes and compute alongside peak drift. Wall, lamp and garment patches are meaningful only on call07.


### Persistent vs recent warm-up, 13:22

16 even shifts, two portraits, two seeds and 64 restart pairs per arm. Matched all 192 checksums for the original, bounded and double-swap controls. The source audio, sink audio, listening state and continuation RNG were kept fixed.

| Method | Median / p95 ms | False openings | First-word losses at 24 FPS | Motion flags |
| --- | ---: | ---: | ---: | ---: |
| Joint | 160 / 320 | 292 | 0 | 0 |
| Bounded | 120 / 314 | 91 | 4 | 2 |
| Swap first block only | 100 / 320 | 117 | 9 | 4 |
| Swap recent block only | 80 / 314 | 85 | 7 | 11 |
| Swap both | 120 / 320 | 130 | 11 | 4 |
| Average the three generated cells of the first block | 120 / 200 | 79 | 12 | 3 |

Average absolute timing changes were 87.5 ms for the persistent state and 91.25 ms for the recent state. Each comparison toggles one factor at both values of the other across all 64 cases. Neither field can be ignored. The 80 ms swap fails on articulation and jumps. Averaging compromises articulation despite the better tail. Each loss compares to the joint control using the original seed, so a deliberately swapped state changing expression can count as a loss.

### Verification plan, 13:23

Replay 32 new-seed positions across call07/02, 16 positions across call03/04 and 24 flagged positions across the three other recorded inputs. The latter have nonrelaxed silent mouths or large head motion, so score separately. Score joint and bounded with and without both display adjustments on exactly the same generated frames. Compare the 24 FPS measurements for each adjustment against its own unadjusted footage. The other 1 in 25 frames never enter the filter.


### Full-cadence display results, 13:35

Three 614.4-second joint runs, 14,746 presented frames each. The original call07/170911 control matched all 480 stored block samples. Both adjustments saw identical full-rate RGB input, with one out of 25 native frames dropped. The GPU work was shared. Jitter here means the 99th percentile of the absolute change of mean luma between adjacent displayed frames. It cannot measure network jitter or stalling.

| Portrait / seed | Peak drift, raw / simple / smooth | Frame change p99, raw / simple / smooth | Smooth filter p95 per frame / block |
| --- | ---: | ---: | ---: |
| call07 / 170911 | 19.20 / 8.71 / 10.72 | 1.23 / 1.25 / 1.16 | 0.21 / 6.29 ms |
| call07 / 170912 | 19.28 / 4.21 / 6.75 | 1.08 / 1.13 / 1.05 | 0.21 / 6.33 ms |
| call02 / 170912 | 105.63 / 105.63 / 105.63 | 0.88 / 1.00 / 0.86 | 0.20 / 6.11 ms |

The smoother curve is the stronger candidate for further comparison on Brick room. Its peak drift fell 44% and 65% and its p99 consecutive change fell slightly on both seeds. The largest single-frame change still rose in two of three runs. The lamp on the first run still shifted by 116.6 levels. Mean image brightness can hide spatial failures. These are compute-only results. This filter has not passed a human or live evaluation.

**The original unmodified joint renderer also blacked out.** On call02/170912 the extreme-change guard bypassed correction for 155 presented frames. The frame near 304 seconds was black in raw RGB. This happened on the GPU without FaceTime, display adjustment or a modified latent. It is a separate failure from ordinary exposure drift. The experiment does not establish that the same thing happened on any specific phone call.

### Recovery protocol, 13:38

Rerun the two observed failures through block 259 with the same inputs, seeds, RNG, sampler and base history policy. Start branches before the 64-second silence. The control must reproduce all 260 full blocks on call02 and 260 sampled blocks on call07. Score only blocks 200–259. The detector sees no future inputs beyond ordinary conditioning. If the 39-tick PCM window is zero and mean luma falls by more than five levels between the first and last four native frames, modify the generator input for the next block. Never rewrite committed frames or substitute decoder history.

Test keeping the last history, mixing it at half strength with the new latent, resetting to the silent warm-up, or negating the next block's fresh video noise. Include a faster last-history trigger using the final two frames, motivated by the visible late fall at block 234. The thresholds were set after inspecting both failures. Report counts below 32 and 64 luma, seams, missing face measurements, quiet mouth openings, motion and resumed speech. Treat this as a replay of known failures.


### Short paired display check and metric sensitivity, 13:47

**The display filter cannot establish better lip-sync.** Across 144 raw clips, the simple and smooth curves produced zero measured changes to the first visible opening and no new losses or jumps. That result is weak. Only five simple crops and eleven smooth crops changed at all. With frame assembly included the smooth version increased p95 compute by 0.7–1.5% depending on the panel. All 696 raw blocks plus their paired processing stayed within 1,280 ms.

To force a visible shift, subtract 15 from each RGB channel after tick four on 56 crops. This is a synthetic step in exposure. It cannot change the underlying motion. After smooth correction, mean pixel errors dropped from 13.38 to 7.23 on new seeds, 13.72 to 8.51 on the two extra portraits and 13.49 to 6.90 on the flagged sources. Yet the landmark detector moved the estimated opening on 5/56 corrected clips, with one apparent excursion loss and a maximum change of 280 ms. Without correction the detector moved on 3/56, by up to 360 ms. This is evidence of measurement sensitivity. There was no temporal resampling of the face.

A post hoc threshold sweep on 128 paired positions at 24 FPS gives the following. The primary 0.08 threshold remains fixed. These counts use only retained ticks, so they differ from the earlier native 25 Hz pause counts.

| Lip gap / width | Joint median / p95 ms | Bounded median / p95 ms | Joint / bounded false opens out of 1,476 | Changed times under dimming + correction / 56 |
| --- | ---: | ---: | ---: | ---: |
| 0.06 | 220 / 320 | 80 / 320 | 689 / 237 | 6 |
| 0.08 | 160 / 320 | 80 / 266 | 587 / 158 | 5 |
| 0.10 | 140 / 320 | 120 / 200 | 443 / 88 | 4 |
| 0.12 | 160 / 320 | 120 / 160 | 316 / 49 | 5 |

Across the 128 paired shifts and seeds, the bounded cue improved absolute opening timing at 24 FPS on 69 pairs, tied on 45 and worsened on 14. On the native 25 Hz grid it reduced false-open counts on 79 pairs, tied on 49 and worsened none. There were two motion flags versus zero for joint. The original was already open at the beginning of measurement in 44 cases, versus six for the cue, so the timing estimates include censored crossings.

Fewer silent openings is directionally consistent on this recording. Whether the pooled median clears 100 ms is sensitive to the threshold. The two-seed grid produced six first-word loss flags under bounded conditioning at 24 FPS. It still fails. Score motion before postprocessing and use independent, blinded human annotations of onset and excursion on real restarts before treating timing as a perceptual result.


### Recovery results, 13:54

All 520 control comparisons passed. The branch runs used the same video decoder context as the displayed sequence. Across 720 branch blocks there were no misses of the 1,280 ms deadline. Measure darkness by counting presented frames whose spatially subsampled mean luma falls below 32 or 64 in the 64-second interval. Count quiet landmarks every fourth native tick. Missing landmarks are excluded.

| Intervention | call02 frames below 32 / 64 | call07 frames below 32 / 64 | call02 quiet open / valid | call07 quiet open / valid |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 79 / 124 | 1,075 / 1,157 | 3 / 394 | 26 / 325 |
| Last history | 16 / 152 | 38 / 1,095 | 3 / 400 | 2 / 400 |
| Half mix | 412 / 441 | 571 / 661 | 3 / 376 | 2 / 363 |
| Warm reset | 0 / 18 | 0 / 20 | 100 / 400 | 17 / 400 |
| Opposite noise | 429 / 448 | 148 / 229 | 15 / 318 | 12 / 391 |
| Earlier trigger | 0 / 0 | 38 / 1,095 | 3 / 400 | 2 / 400 |

On the original call02 failure, the earlier trigger fired once at block 234, one block ahead of the slower rule. Minimum estimated mean brightness rose from 0 to 123.95. The ordinary last-history rule instead fired fourteen times and oscillated. On the intentionally failed call07 variant both triggers first fired at 212 and produced the same result. The early version still spent about 45.6 seconds below 64. Treat the second case as failed even though the count below 32 improved dramatically. Resetting to the warm-up avoided near-black frames but produced abrupt visible changes. Its largest mean RGB change across one boundary on call02 was 88.88 levels versus 18.63 for control. The early arm was 5.27. For call07 the same three numbers were 41.53, 30.20 and 11.83.

The earlier trigger's p95 compute was 550 ms per block on both cases. The original control cost 548 ms and the face-protected control cost 549 ms. No playout was measured. Both early branches resumed mouth motion after the quiet interval, with 48 and 55 above-threshold samples of 80. That count cannot verify synchronization. A green cast was still visible on call02. The current rule assumes exact digital silence, a known static scene and no camera cuts. It is unsuitable for live deployment on this evidence.

**Next experiment.** Keep the generator and decoder histories separate. Compare a slowly refreshed last-good state against the earlier trigger under long silence. Test stable lighting, gradual dimming, real head turns and interrupted speech with previously unseen inputs, using prospectively fixed thresholds. Require zero newly created dark intervals, no hard seam and no first-word regressions. Score mouth motion on the unadjusted frames, then review the displayed clips separately.


### Prospective check and closeout, 13:58

Freeze the earlier trigger and use the unchanged joint renderer with call02 and previously unused seed 170913. This 260-block run required no fork. Minimum estimated brightness during the 64-second silence was 126.52, with zero alerts and zero frames below 64. Block p95 was 542.38 ms and none missed the deadline. This is one negative control. It provides no new positive evidence of recovery because no blackout occurred.

The locally packaged summary includes measurements, figures and selected contact sheets. The full private outputs remain in the study scratch area on the existing GPU host, about 101 GiB. The only failed launcher jobs were the discarded initial replay and its paired scorer. Their corrected replacements completed successfully. No serving changes, publication, benchmark submission or production weight update.
