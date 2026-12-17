# How close is this to a leading result?

[Phase 4](../../PHASE4.md) · [Replay guide](../README.md) · [Raw measurements without media](../../evidence/phase4)

**The defensible result is a better streaming implementation on the same inputs.** We have a paired improvement in a rendering deadline, a smaller improvement in scheduled conversation timing, and a trade-off in movement. We have no result on a common external test set or on an iPhone for these variants.

## Which clock is running?

| Test | What starts the clock | What stops it | Result |
| --- | --- | --- | --- |
| [High-resolution confirmation](../../evidence/phase4/more_times.csv) | Warm render request at 768 × 576 | Return of two 16-tick renders | Mean 954.6 → 928.2 ms for 32 ticks with the layout change. Releasing the midpoint later took 918.8 ms. |
| [Deadline](../../evidence/phase4/more_times.csv) | Each of those half requests | Return of its 16 images | Over 640 ms on 63, 1 and 1 of 320 halves respectively. All [paired outputs](../../evidence/phase4/more_agreement.csv) agreed. |
| [Handoff](../../evidence/phase4/lookup_turns.csv) | Recorded voice response becomes available to our worker | First speech packet reaches the VM sink | Mean 1,541 ms for `joint7` across 24 ordinary trials at 512 × 384. This excludes the earlier wait for the voice agent. |
| [Playout](../../evidence/phase4/lookup_turns.csv) | Same voice event | First voiced sample scheduled on the VM | Mean 1,769 ms. The extra 228 ms come from the queue and leading silence. |
| [Question to first sound](../../evidence/phase4/chain_turns.csv) | Marked end of the question | First voiced sample scheduled on the VM | On 48 pairs the medians were 3,260 and 3,120 ms. Nine trials gained 320 ms, 39 tied. The median paired saving was zero. |
| [Question to answer content](../../evidence/phase4/chain_turns.csv) | Same question marker | Human-marked interval containing answer content | Seven of 32 timed pairs gained 320 ms. Sixteen search pairs lack a content mark and are excluded. |

To reproduce the timing arithmetic, group the high-resolution rows by portrait-recording key, shift and integer tick divided by 32. Sum `ms` inside each group. Divide 32,000 by the mean time over all 160 groups for a steady-state compute equivalent of **33.52, 34.47 and 34.83 ticks/s**, in the table order. The model timeline runs at 25 Hz with a 24 FPS display cap. For the handoff add `context`, `slot`, `render`, `overhead` and `hold` on each row before averaging. For playout add `queue` and `leading`. Voice availability and first answer content are different events.

## Can the worker sustain these rates?

For a separate [continuous run](resolution.md#experiment-120-can-the-renderer-hold-the-model-clock-without-extra-rest), the source released 16 model ticks every 640 ms through 81.92 seconds of media. All 128 requests finished within their intervals at each of three shapes. At 768 × 512, the active compute rate was 39.60 ticks/s, the input rate was 25 ticks/s and the slowest request finished 54.6 ms ahead of its deadline. Only the renderer ran. This leaves the display rate and caller experience unmeasured.

## What other systems measure

* [Avatar Forever](https://arxiv.org/html/2608.12107v1) reports 27.2 FPS for diffusion and VAE decoding on one H100 at **768 × 512**. Its quality protocol uses paired 5 s and 30 s sets of 40 samples drawn from TalkVid, EMTD and HDTF. We also repeated our own [timing test at those same dimensions](resolution.md#experiment-117-how-fast-is-the-renderer-at-the-dimensions-reported-by-avatar-forever). We measured 20.77 active ticks/s for our local four-step control, 32.71 with the two-step adapter and 39.36 when split. The lower number on our own four-step control illustrates how much the protocol can matter. The split changed the step count and available speech. We spaced blocks apart and tested motion, articulation and proxy scores on different inputs. Both faster arms lost motion. A higher numerical rate here cannot establish a win over the paper.
* [AVTR-1, Table 3](https://arxiv.org/html/2609.22913v1) reports mean streamer contributions of 390.4 ms for reply and 362.7 ms for interruption with OpenAI Realtime, ten turns. Its reply clock begins with the marker and first audio fragment and ends at handoff to transport. Our closest boundary is the VM sink. Our **800.9 ms** mean collection time alone exceeds its reported reply contribution. The next latency experiment should reduce the amount of real future speech needed before the first useful image. Accelerating matrix products cannot remove that dependency.
* [AvatarForcing](https://arxiv.org/html/2603.14331v1) gives 34 ms per frame for a one-step student. [AURA](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_00124.html) reports 20.7 FPS at 576p with 16 Hz playback for its 1.3B version. [Hallo-Live](https://arxiv.org/html/2604.23632v1) reports 20.38 FPS with 0.94 s latency on two H200s. These cover different models, output clocks and hardware. The relevant follow-up is to run one compatible baseline under the very same caller, waveform and delivery conditions.

## What would establish the claim?

1. Freeze the candidate before seeing a separate evaluation set. Use licensed, synchronized human clips with speaking, genuine listening, interruptions and return to listening. Keep complete identities and conversations out of development. Match cached state, sampler budget, aspect ratio, resolution, seeds, arrival cadence and available future audio across controls. Report one-GPU memory, time to first output and sustained deadlines separately.
2. Test against the unchanged four-step release, the unchanged two-step worker and a contemporary external baseline. Use the same Sync-C/D implementation and independent technical, identity and human motion assessments. Verify metric sensitivity to known time shifts, frozen motion and brightness changes. Group uncertainty by independent conversation and identity. A threshold on how far a mouth opens is not a lip-sync or preference score.
3. Play through the native bridge and record a synchronized endpoint. Measure first **meaningful** sound and matched mouth motion, cancellation and resumption including stalls. Predefine a meaningful gain and non-inferiority limits for the rest. Have blinded raters compare the full exchanges with a tie option. Report failures alongside successful trials.
4. For the whole agent, [NVIDIA VideoFDB](https://research.nvidia.com/labs/amri/projects/video-fdb/) covers 11 nonverbal dynamics across 237 conversation clips. [AV-DuplexBench](https://arxiv.org/html/2612.11004v1) also tests when speaking or silence should continue. Replaying a fixed response bypasses those decisions. A benchmark result needs the agent to make them.
