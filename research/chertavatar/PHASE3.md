# Faster, steadier interruptible avatars

Keep the trained AvatarForever weights and the checkpoint halfway through each 32-tick block. **Replacing unplayed listening frames no longer has to double the GPU cost.** At 640 × 480 the [latest matched test](phase3/notes/compute.md#how-much-does-the-combined-exact-path-save) cut median render time from 1,346 to 744 ms with the same pixels. The previous midpoint version missed 159 of 316 half-window deadlines. This one missed none. With the shorter decoder and lighting correction the median fell to 690 ms. These are render times. [The reply experiment](PHASE4.md) measures waiting and playback separately.

[Run the experiment](phase3/README.md) · [Architecture](phase3/renderer.svg) · [Numeric evidence](evidence/phase3) · [Previous scheduler](PHASE2.md)

## Which version to try

* **Start with `exact` for speed.** It keeps the original decode and matches the previous checkpoint across all 32 full-video hashes. This is the control for changing attention or audio.
* **Compare `joint` for appearance.** It changes the features at each join, stabilizes global lighting, and estimates a local correction from the warm-up. Both `joint` and the simpler `balance` preserve the same generated motion and sound latents. They change the pixels. Check detail, body movement and mouth timing before considering a release.
* **The working demo is unchanged.** This is an offline, warmed H100 test at 512 × 384. The worker still needs real speech timing, usable interruptions and device playback tests. The 25 Hz model clock, 24 FPS publication cap and 4:3 framing have separate roles.

## First combined test

The [second comparison](evidence/phase3/stack/design.json) combines graph replay, shared positions, grouped conditioning rows, modulation fusion, checkpoint transfer reuse and fused decoder normalization. The unmodified full block ran in the same randomized panel. The three methods repeated from the first experiment (`native`, `exact` and `balance`) reproduced their respective full images in all 96 comparisons. The 66 new normalization layouts were checked against the original implementation. Unsupported calls still used it.

| Renderer | Median / 32 ticks | p95 | Front p95 | Back p95 | Late windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original full block, `native` | 560 ms | 580 ms | Full block | n/a | 0 / 158 |
| Saved midpoint, full decoder, `exact` | 547 ms | 558 ms | 333 ms | 231 ms | 0 / 316 |
| Join and channel correction, `balance` | 512 ms | 525 ms | 323 ms | 207 ms | 0 / 316 |
| With tracked face lighting, `tracked` | 513 ms | 529 ms | 326 ms | 208 ms | 0 / 316 |
| With combined local correction, **`joint`** | **513 ms** | **527 ms** | **325 ms** | **208 ms** | **0 / 316** |

Each method rendered 158 full blocks. The paired p95 for `joint` was 9.2% below `native`, between 8.5% and 10.7% below when omitting any one recording or either portrait. These times are for rendering, including normal readback. They exclude graph preparation, the initial portrait setup, voice generation and delivery. [Raw window timings](evidence/phase3/stack/packets.csv)

The p95 brightness step fell in **all 32** clips with `joint` versus `exact`. The median fell from 0.284 to 0.075 on a 0–255 scale. The largest change across nine transitions dropped at 58 of 64 joins. Some of that change moved later. The peak over the six transitions *following* the join rose from 1.32 to 1.51. Median measured head motion changed from 0.451 to 0.445, shoulder motion from 0.080 to 0.080 and mouth excursion from 0.216 to 0.210. The mean MUSIQ score rose from 61.76 to 62.08 on a 512-wide display. That small gain cannot establish that people prefer the new images. [Motion](evidence/phase3/stack/clips.csv) · [Join measurements](evidence/phase3/stack/seams.csv)

## Can the speed and brightness results be repeated?

Change diffusion noise, shuffle execution order and include the previous interruptible checkpoint in the same run. Keep the same two portraits, four recordings, four start offsets and 158 blocks per renderer. [Design](evidence/phase3/repeat/design.json) · [Timings](evidence/phase3/repeat/packets.csv) · [Images and motion](evidence/phase3/repeat/clips.csv)

| Renderer | Median / 32 ticks | p95 | Front p95 | Back p95 | Late windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original full block, `native` | 559 ms | 571 ms | Full block | n/a | 0 / 158 |
| Previous midpoint, `checkpoint` | 1,025 ms | 1,069 ms | 577 ms | 494 ms | 1 / 316 |
| Same images, `exact` | 545 ms | 558 ms | 332 ms | 230 ms | 0 / 316 |
| Join and channel correction, `balance` | 511 ms | 524 ms | 323 ms | 206 ms | 0 / 316 |
| Combined local correction, `joint` | 513 ms | 525 ms | 323 ms | 207 ms | 0 / 316 |

**The full decoder saved 47.8% at p95 with identical RGB across 32 clips.** The `joint` path saved 50.9% at p95. Its p95 stayed 7.7% to 9.6% below `native` when dropping individual recordings or either portrait. The previous checkpoint missed one 640 ms deadline at 677 ms. The longest `joint` half took 327 ms.

For `joint` the median p95 brightness change fell from 0.273 to 0.077 and decreased on all 32 clips. The [local peak](evidence/phase3/repeat/seams.csv) fell at **59 of 64** joins. The median peak over the six steps after a join rose again, from 1.316 to 1.473. Median head, shoulder and mouth movement changed by −1.8%, +1.1% and −1.9% respectively. The count of closed mouth samples where the reference was open rose from four to five on the measured speech windows. This supports lower flicker on the same inputs with new noise. Speech and motion quality still need review.

![Render time and the change around each of 64 matched joins](evidence/phase3/results.svg)

## Which ideas transferred?

These are adaptations of mechanisms in the papers, tested against the same frozen AvatarForever renderer. We did not train or reproduce the papers' systems.

| Starting point | Change here | Decision |
| --- | --- | --- |
| [Avatar-Forever](https://arxiv.org/html/2608.12107v1) and [UnStep](https://arxiv.org/html/2609.32518v1) | Keep the history cache. Reuse only invariant projections, schedule rows, graph buffers and verified normalization work. | Keep the exact full-decoder path as a control. [Compute](phase3/notes/compute.md) |
| [LiveVAE](https://arxiv.org/abs/2611.34912) | Bound computation by the receptive field of the loaded decoder. Preserve its bidirectional temporal convolutions. | Useful with a small pixel difference. [Continuity](phase3/notes/continuity.md) |
| [SAGA](https://arxiv.org/html/2607.08020v1) and [AdaIN](https://arxiv.org/abs/1703.06868) | Correct the feature mismatch at a join and calibrate channels against the warm-up. Keep the generated motion state intact. | Brightness improved. Check motion after the join and skin detail on a new scene. [Lighting](phase3/notes/lighting.md) |
| [AvatarForcing](https://arxiv.org/html/2603.14331v1) and [LiveAnimate](https://arxiv.org/html/2608.11745v1) | Precompute the reference stream once and let new queries read it. | Saved about 45 ms per block but lost shoulder motion and increased false mouth openings. [Conditioning](phase3/notes/conditioning.md) |
| [TokenFlow](https://diffusion-tokenflow.github.io/) | Match local hidden features to a recent quiet pose during extended silence. | Rejected after a doubled lip outline appeared, even where the landmarks looked better. [Motion](phase3/notes/motion.md) |

## First comparison before combining the optimizations

One paired H100 run used 32 input combinations, six methods in shuffled order and 158 full blocks per method. Every method processed 5,056 model ticks. A 16-tick half covers 640 ms. Timing includes both model evaluations, decoding and normal readback. The p95 is taken **after** adding the halves for each block. The two half-window p95 values describe their separate deadlines.

| Renderer | Median per 32 ticks | p95 | Front p95 | Back p95 | Late windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 32 + 7, `native` | 559 ms | 582 ms | Full block | n/a | 0 / 158 |
| Previous 16 + 7, `checkpoint` | 1,030 ms | 1,086 ms | 580 ms | 513 ms | 0 / 316 |
| Full decoder, `exact` | 631 ms | 645 ms | 383 ms | 265 ms | 0 / 316 |
| Trimmed decoder with a five-tick correction, `match` | 579 ms | 596 ms | 368 ms | 233 ms | 0 / 316 |
| Frequency split, `band` | 579 ms | 595 ms | 368 ms | 232 ms | 0 / 316 |
| Correction and per-call lighting, **`balance`** | **579 ms** | **594 ms** | **368 ms** | **232 ms** | **0 / 316** |

The first version of `balance` saved 43.8% of median render time and 45.3% at p95 versus `checkpoint`. Its worst half took 371 ms. The threshold was at most 5% above the full-block p95. Removing any one recording or either portrait left `balance` between 1.2% and 3.8% above `native`. These are repeated positions on fixed inputs. The trial does not measure arbitrary deployments or cold startup. [Packet timings](evidence/phase3/packets.csv) · [Design](evidence/phase3/design.json) · [Sensitivity calculation](phase3/report.py)

## Isolating the effect of the decoder

| Median measure | Checkpoint | Join correction | Correction and lighting |
| --- | ---: | ---: | ---: |
| Luma change at a 32-tick join | 2.420 | 1.360 | **1.388** |
| Absolute mean brightness change at that join | 0.357 | 0.097 | **0.062** |
| Largest step over the join and the next eight | 2.451 | 1.584 | **1.609** |
| Largest step in the following six transitions | **1.321** | 1.504 | 1.502 |
| Largest step around the 16-tick midpoint | 1.698 | 1.604 | 1.658 |
| Within-clip standard deviation of mean luma | 0.515 | 0.500 | **0.141** |
| Within-clip p95 absolute brightness step | 0.284 | 0.307 | **0.147** |
| Head / shoulder motion | 0.451 / 0.080 | 0.454 / 0.082 | 0.456 / 0.080 |
| Mouth excursion | 0.216 | 0.214 | 0.208 |
| First-word mouth-gap error | 0.0892 | 0.0890 | 0.0893 |

The luma scale runs from 0 to 255. The table takes medians over 64 full-block joins or 32 clips, as appropriate. At 58 of the 64 joins the largest step over nine transitions fell with `balance`. The largest step during the six transitions *after* the join rose, so the correction redistributes some motion. The five-tick correction by itself even raised the p95 brightness step. Keeping those separate exposed a trade-off that a single seam score would have missed.

**Speech remains a limit.** In the screened recording, `balance` crossed the open-mouth threshold on 26 of 98 reference-closed ticks versus 25 previously. At the two additional start offsets on both portraits, the mean absolute opening error was 80 ms versus 70 ms. Both are below 100 ms on that small subset. Only one of the other four timing positions had a comparable initial crossing across all six arms. The three flagged recordings remain separate in [the scoring code](phase3/report.py). These measurements do not establish better articulation, gaze or response timing.

## What these results mean for a call

The first word in a recording and the first frame from the GPU use different clocks. In the [latest playback comparison](phase3/notes/playout.md), median compute for the first spoken packet fell from **504 to 199 ms** across three repeated recordings. Six starts advanced a full 640 ms and 18 stayed put. The median of the paired differences is zero. The comparison also changes cue selection and video encoding. The renderer has to finish early enough to replace a whole pending segment. In the same three recordings at 512 and 640, 23 out of 24 starts stayed in their original slots. One search reply was 640 ms later on the larger grid.

Only a private replay client ran on the H100 host. The new worker reduced stalls after cancellation but the maximum time allocated to already issued talking video increased. The saved recordings cover two portraits and four utterances for the controlled restarts. One utterance has a screened mouth trajectory. The longer studies use eight demo portraits. Repeated starts, crops and samples are matched comparisons within these inputs. They are not independent people or evidence of a listener's preference. The reference decoder has access to future latents and is used for scoring only.

## Before switching a worker

1. Rerun the [short protocol](phase3/README.md#reproduce-one-comparison) with the pinned checkpoints. Reject changed controls, nonidentical retained prefixes, thermal slowdown or missed deadlines.
2. Check the held-back prompts and portraits for unnatural motion, blinks, mouth openings, skin color and fine detail. Review the actual coded receiver output. Automatic measurements alone cannot make this decision.
3. Record end-of-question, first audible answer, onset alignment and first interruption on the target device. Keep the previous worker and its publication policy available. All experiments in this directory are opt-in.

## Detailed results

| Study | Question |
| --- | --- |
| [Reusing transformer and decoder work](phase3/notes/compute.md) | How to keep the checkpointed sampler and remove duplicate work |
| [Temporal continuity across windows](phase3/notes/continuity.md) | Which decoder fixes reduce reconstruction error at fixed motion |
| [Light, color and local detail](phase3/notes/lighting.md) | Where the lighting correction helps and where detail suffers |
| [Portrait consistency across a conversation](phase3/notes/motion.md) | How the head, shoulders and silent mouth change in longer recordings |
| [Reference and history conditioning](phase3/notes/conditioning.md) | Which visual and temporal reference changes altered the motion |
| [Audio conditioning and articulation](phase3/notes/speech.md) | Why the first mouth opening and the rest of the speech disagree |
| [Render size and compression](phase3/notes/resolution.md) | How the native grid, an output filter and a byte limit affect detail |
| [Answer timing and interruption recovery](phase3/notes/playout.md) | How much time the changes saved in offline replays |
