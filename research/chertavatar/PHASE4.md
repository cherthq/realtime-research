# What still delays a visible reply?

Can the same frozen two-step AvatarForever checkpoint begin a synchronized reply earlier, keep the first words clear and close its mouth during real pauses? [The previous work](PHASE3.md) recovered most of the cost of checkpointing. A second of saved compute does not necessarily remove a second of playback.

[Reproduce](phase4/README.md) · [Decisions before testing](PHASE4_RUN.md) · [Published comparisons](phase4/notes/comparison.md) · [One-page report](evidence/phase4/results.md) · [Raw numbers](evidence/phase4) · [All experiments](#research-notes)

**Keep the exact computation reuse. Hold the movement and playback changes.** On one H100, the split renderer used 45% less time than our whole four-step renderer. It also lost shoulder motion and missed more speech near word endings. We did these tests offline. We made no deployment or weight changes. The shared backend now has a callable hook for timing the GPU copy. Its default still copies every frame to CPU memory.

![Render time per 32 ticks and movement for eight portraits](evidence/phase4/comparison.svg)

## What changed inside the renderer

The four-step reference and the two-step renderer use the same AvatarForever backbone. The two-step path uses an existing trained adapter. We held its weights fixed throughout this phase. The model advances at 25 ticks per second. The display drops one tick in 25 to stay below the 24 FPS cap.

* **A replaceable second half.** The first 16 ticks read 23 ticks of real audio. Keep the noise, committed video and sound codes, state and attention projections at that point. An unsent second half can be redrawn from that state. Timing, prompt, motion and decoder overlap must match the boundary. A previously sent frame cannot be recalled.
* **Reuse with equality tests.** On the [same 32 short starts](evidence/phase4/blocks.csv), reducing repeated projections and unnecessary decoding cut the median per 32 ticks from 1,027 to 498 ms. The exact variant reproduced the earlier checkpoint renderer's pixels and ending state. The 465 ms variant adds appearance changes and has its own baseline. See [where the work went](phase3/notes/compute.md).
* **Separate visual control.** When speech ends inside a packet, read the already encoded listening text a second time for selected mouth positions. Restrict that change to layers 28–31. Speech onset has a separate guard. A long-run noise repeat tests how much the next turn inherits.

![Attention, committed state and the listening cue](phase4/architecture.svg)

## Where speed and quality diverge

We replayed four short recordings at two start times on eight portraits outside development. In each of those 64 comparisons we measured five blocks. At 512 × 384, the four-step renderer took **897 ms** per 32 ticks at the median. Using the two-step adapter brought this to **549 ms**. Splitting the work brought it to **494 ms**. Each version finished within its own deadline. The split could deliver the first 16 ticks separately.

How much of that difference came from the adapter? Removing both optional diffusion evaluations without the adapter already took the median to 551 ms. With the adapter attached, we measured two fewer milliseconds and eight fewer missed samples near word endings. Seven of the eight came from the same recording. [Step-by-step controls](phase4/notes/motion.md#experiment-112-what-did-distillation-change-besides-the-number-of-steps)

Compared with four steps, the split retained 82% of shoulder displacement, increased head movement by 12% and missed 51 samples near word endings versus 42. Most of the extra misses came from a single recording. Adding the quiet cue reduced prolonged mouth openings from 11.44 to 7.48 seconds without fixing the ending errors. [Matched recordings](phase4/notes/motion.md#experiment-107-do-the-long-run-results-transfer-across-four-recordings)

![Paired speed, articulation, head and shoulder changes](evidence/phase4/contrasts.svg)

### Could the caller hear the first word sooner?

The shorter-packet renderer commits eight frames at a time. It refreshes the estimate of future movement without showing that estimate to the caller. Starting each block with 19 audio ticks instead of 23 reduced the input required from 920 to 760 ms. It also increased the median cost per 32 video ticks from 495 to 827 ms. The [short-window screen](phase4/notes/reply.md#experiment-114-does-the-extra-audio-in-the-middle-restore-motion) found a possible gain of 347 ms under optimistic scheduling. [A second seed and different starts](phase4/notes/reply.md#experiment-121-do-we-keep-the-same-speech-and-motion-on-new-starts) reproduced all 16 rollback checks. Misses near word endings rose from 5 to 9 of 138 active samples. The four extra misses concentrated on one recording and portrait. We rejected the change before paced playback. Neither latency estimate is a measured user benefit.

There was little unused sound at request time. In [two sets of 24 paced turns](phase4/notes/reply.md#experiment-118-do-we-have-spare-audio-at-the-current-dispatch-time) the median amount of additional speech available was zero ticks and the maximum was two. [Adding 80 ms](phase4/notes/motion.md#experiment-119-how-much-additional-real-speech-restores-body-movement) changed shoulder displacement by less than 1% at both time spans. The only tested extension that cleared the movement threshold required 640 ms of additional sound and hurt articulation.

### How does it compare at 768 × 512?

At [the resolution used in Avatar Forever](phase4/notes/resolution.md#experiment-117-how-fast-is-the-renderer-at-the-dimensions-reported-by-avatar-forever), active render capacity reached **39.36 ticks/s**, compared with 32.71 for our two-step whole renderer and 20.77 for our four-step control. We excluded waits between blocks. Both faster versions missed five additional ending samples across 32 starts. On [the native pixels](phase4/notes/resolution.md#experiment-122-is-the-motion-deficit-an-artifact-of-resizing), the split retained 53% of shoulder displacement over 320 ms. Neither met the quality criteria. The cap in the demo remains 24 FPS.

During [continuous rendering](phase4/notes/resolution.md#experiment-120-can-the-renderer-hold-the-model-clock-without-extra-rest), all 128 requests per size met the 640 ms deadline. At 768 × 512 the p95 was 547 ms and the slowest packet had 55 ms to spare. The other two sizes were 512 × 384 and 640 × 480. These were 81.92-second streams with a repeated recording. The test ended at RGB output.

## What the measurements support

| Question | Paired observation | Decision |
| --- | --- | --- |
| Can we reuse listening video? | [24 matched starts](evidence/phase4/lookup_turns.csv) with an exact precomputed opening. First listening packet 414.30 → 0.92 ms median. First voiced sample unchanged on every pair. | Reuse for an identical opening only. Include [construction cost](phase4/notes/cache.md) for one-off characters. |
| Does the user get an answer earlier? | On [48 paced pairs](evidence/phase4/idle_turns.csv), removing two ticks of quiet video when the change was small moved first sound from 3.26 to 3.18 s median and 4.10 to 4.02 s p95. It advanced the marked answer by 80 ms on 18/32 timed turns. | Withhold. Visible transitions and interruptions failed. These are scheduled at a VM receiver. A phone was not timed. |
| Can we cut off an interruption? | Cancelled audio stopped at the test sink. Old mouth motion could persist for about 700 ms. [Boundary tests](phase4/notes/transport.md) reduced pose jumps at some cuts but made other transitions worse. | Keep the audio and picture tests separate. Require both to pass. |
| Is the shoulder loss a measurement artifact? | With calibrated foreground masks, split generation retained [84% over short intervals and 77% over longer intervals](evidence/phase4/shoulder_path.csv), compared with four steps. Whole-block two-step rendering also lost movement. | Below the 90% floor. The ratio measures displacement. Naturalness still needs human judgment. |
| Does the local prompt close the mouth? | The guarded read reduced total sustained openings by [33.7% on eight transfer portraits](phase4/notes/motion.md) over two seed sets. The reflected landmark pass added one missed sample near a word ending. | No release. The effect on long quiet intervals partly carries into other intervals. |
| Does more resolution help? | [At a common display size](evidence/phase4/sizes.svg), increasing resolution improved some portraits while weakening motion or articulation on others. | Use 512 × 384 for timing comparisons. Keep a separate budget per output size. |

![Which time savings reach the simulated receiver](evidence/phase4/timing.svg)

**Limits.** Replays use known replies and recorded arrival times. We could mark answer content on two of the three responses. The third uses retrieval and lacks a marked answer. The short screening set has four recordings and the multi-turn trajectory repeats one recording. Eight portraits were separate from the two development portraits. More offsets and seeds test robustness on the same recordings. We have no blinded human preference or common external benchmark result. [What it would take to establish a leading result](phase4/notes/comparison.md).

[Opening reuse](evidence/phase4/reuse.svg) · [Resolution](evidence/phase4/sizes.svg) · [Articulation](evidence/phase4/articulation.svg) · [Closure](evidence/phase4/closure.svg) · [Transfer](evidence/phase4/transfer.svg) · [History](evidence/phase4/history.svg)

## A bound from the recorded turns

On the [combined renderer](evidence/phase3/packed_turns.csv), the median time from the marked end of the question to scheduled first sound was **3,260 ms**. The median to the recorded start of the voice response was **1,344 ms**. Even if every operation after voice start took zero time and the first audio sample were immediately audible, the ratio of these medians would be only **2.43×**. A hundredfold reduction would require 32.6 ms. All 24 recorded voice events came later than 1,289 ms. This bound applies to this input schedule and a system that waits for the response. It says nothing about new upstream voice models, conversational prediction or the complexity of an individual kernel.

| Recording, 8 arrival phases each | First sound | Start of voice | Collect context | Render | Hold until release | Receiver queue | First content landmark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 3,160 | 1,344 | 801 | 195 | 511 | 154 | 3,420–3,540 |
| Explanation | 3,040 | 1,291 | 800 | 199 | 434 | 156 | 4,060–4,180 |
| Search | 3,860 | 2,119 | 802 | 195 | 410 | 153 | unmarked |

Numbers are separate medians in milliseconds on a paced VM replay. They need not add up. The complete record includes dispatch, waiting for the GPU, encoding and any leading silence. Voice start comes from the recorded packet schedule and our audio gate. The receiver is a VM clock. Only the first content landmarks on two of the three recordings have manual bounds. A search acknowledgement is particularly easy to mistake for the answer. No new API, microphone, FaceTime bridge or handset time is measured here.

## Research notes

| Topic | Tests | Experiments |
| --- | --- | --- |
| [Reusing the opening safely](phase4/notes/cache.md) | Prefix equivalence, checkpoint placement and the cost of the first branch | 3, 29, 43, 48, 50, 67, 79, 86 |
| [What delays an answer?](phase4/notes/reply.md) | Turn boundaries, shorter input, alternative schedules and runtime stalls | 1, 4, 13, 37, 49, 52, 88, 97, 98, 100, 103, 111, 113, 114, 118, 121 |
| [Interruptions and picture continuity](phase4/notes/transport.md) | Repeated encodes, decoder state at a cut, stale motion and keyframes | 6, 7, 63, 64, 65, 68, 83, 93, 10, 20, 44 |
| [Where the GPU time goes](phase4/notes/compute.md) | Reusable reference features, mixed precision, graph routing and query shape | 5, 9, 19, 40, 57, 60, 99, 104, 108 |
| [More pixels on one GPU](phase4/notes/resolution.md) | Profiling, memory layout and matched 512, 640 and 768 trials | 17, 21, 27, 32, 39, 41, 45, 69, 75, 76, 80, 101, 117, 120, 122 |
| [How much detail survives compression?](phase4/notes/detail.md) | Decoder changes, upscaling and tests on images with known targets | 8, 12, 15, 18 |
| [Long-run appearance](phase4/notes/light.md) | Color shifts, motion tracking, local correction and five-minute stability | 11, 16, 22, 23, 24, 25, 26, 35, 38, 54 |
| [Audio timing and articulation](phase4/notes/speech.md) | Right context, relative position, spatial timing, onset and closure | 14, 28, 53, 77, 2, 36, 55, 56, 61, 62, 66, 73, 78, 81, 82, 84, 85, 87 |
| [Pose, expression and natural pauses](phase4/notes/motion.md) | Eye measurement, expression readout, audio landmarks and closed-loop listening | 30, 31, 34, 42, 58, 59, 70, 71, 72, 74, 89, 90, 91, 92, 94, 95, 96, 102, 105, 106, 107, 109, 110, 112, 115, 116, 119 |
| [Changing motion without training](phase4/notes/generation.md) | Portrait-guided noise and controls for quality, speech and transfer | 33, 46, 47, 51 |
