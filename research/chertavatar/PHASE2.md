# ChertAvatar Phase 2 | Speaking sooner without replaying the listening queue

14 December 2026 · [Reproduce the study](phase2/README.md) · [Numeric evidence](evidence/phase2/) · [Playground](playground/README.md)

**Keep the current demo.** The checkpoint renderer answered sooner on two recorded questions. It preserved the bytes of the earlier split renderer in all 32 matched visual comparisons. It still exceeded the GPU budget, missed the mouth timing target and sometimes held a frame after an interruption. The new path is available in the research playground. The model weights, production worker, FaceTime bridge and live configuration are unchanged.

![How a saved midpoint replaces a listening segment, with mean latency broken down by stage](evidence/phase2/timing.svg)

## What the caller would wait for on the VM

The test replayed saved GPT-Live audio and packet arrival times into the real response buffer. An H100 rendered each turn in real time. The receiver scheduled H.264 and 24 kHz audio on the same VM. The clock starts at the recorded end of the question and ends at the first audible 20 ms reply window above −46 dBFS. Each row repeats **one** recording at multiple positions in the listening cycle.

| Recording | Playback policy | Starts | Median | p95 | Approximate median time to the answer word |
| --- | --- | ---: | ---: | ---: | ---: |
| Arithmetic | Original 32 + 7 | 32 | 4.10 s | 4.66 s | 4.36–4.48 s |
| Arithmetic | 16 + 7, keep queued listening | 32 | 3.66 s | 4.22 s | 3.92–4.04 s |
| Arithmetic | 16 + 7, replace unsent listening | 32 | **3.26 s** | **3.58 s** | **3.52–3.64 s** |
| Sunset | Original 32 + 7 | 20 | 4.52 s | 5.04 s | 5.54–5.66 s |
| Sunset | 16 + 7, replace unsent listening | 20 | **3.24 s** | **3.52 s** | **4.26–4.38 s** |
| Sunset | 16 + 7 with a short listening lead-in | 20 | 3.16 s | 3.28 s | 4.18–4.30 s |

On arithmetic, replacement beat the original at 31 of 32 starts and tied once. The median **paired** saving was 640 ms. The difference between the two medians was 840 ms. On sunset the corresponding values were both 1,280 ms, with 20 faster starts. The figure uses **means** because the durations of the stages must add up.

The answer words were “five” after “that's” and “sunlight” after “sure, at sunset.” We bracketed them by listening to the recordings and included a 20 ms margin on each side. A VM audio onset is easier to measure than the first useful information. The sunset replay excludes an earlier false start during a pause. These runs cannot evaluate premature turn detection.

The remaining voice delay to the first buffered response was about 1.3 s on each recording. That interval includes the original provider path. This study replayed it unchanged. We did not rerun the microphone uplink, contact a voice provider, send a FaceTime call or measure a phone speaker. Startup, MP4 packaging, the download and browser controls are outside the measurement. The p95 describes the tested scheduling positions only.

## How a turn changes direction

1. **Separate generation from delivery.** At 25 model ticks per second, 16 ticks cover 640 ms. The first 25-tick startup remains intact. After startup an ongoing response needs 16 ticks plus seven ticks of real lookahead, or 920 ms of available PCM, down from 1,560 ms. A finished short reply can start sooner. Audio often arrives in bursts, so the reduction in collection time varies.
2. **Save the state that actually produced the visible prefix.** The GPU stores the block entry, sampler and random state, PCM, committed latent slices, cue state and per-step attention keys and values. Temporary history can depend on the allowed prefix and its lookahead. Strict history computes only earlier tokens. They are separate experiments.
3. **Rewind only while there is time.** The scheduler keeps the old listening frames as a fallback. It tries the earliest viable unsent boundary after any valid speech. If the original frames leave first, the late alternative loses and the same unconsumed audio can be tried again. Session and branch identities distinguish two states with the same timestamp.
4. **Commit sound and picture together.** Playback progress, sent frames and generated frames have separate cursors. The irreversible point is the call to deliver the packet. It normally occurs within four ticks of the reported playhead. The receiver cannot retract a packet already sent. The speech offset advances only for real samples. The resampler carries its filter across packet joins and resets on a changed response.
5. **Cancel from the last sent state.** On a confirmed interruption the receiver mutes the old response, invalidates its generation identifier and retires unsent speech and all its descendants. A cooperative stop signal can interrupt the next attention call. Previously dispatched GPU work can still finish.

The optional lead-in fills up to eight ticks of the first packet with listening time that would otherwise precede speech. It keeps all seven lookahead ticks and never inserts padding mid-reply. Its smaller p95 on a single question needs a separate confirmation. It stays offline.

### What happened to the queue?

For the longer reply, mean audio collection fell from 1,500 to 800 ms. Waiting to dispatch work fell from 260 to 110 ms. The VM player queue shrank from 809 to 156 ms, but the scheduler held finished packets for another 276 ms before handoff. Counting both waiting periods gives about **377 ms** of mean savings at that stage. A shorter player queue alone would overstate the benefit.

The scheduler retired 320 unsent listening ticks across the 32 arithmetic positions and 192 across the 20 sunset positions. Only the arithmetic study includes a matched short-window control that keeps the queue.

| Change on the arithmetic question | Positions that improved | Time saved when it worked | Mean saving across all 32 |
| --- | ---: | ---: | ---: |
| Change to shorter windows and keep queued listening | 11 / 32 | 1,280 ms | 440 ms |
| Then replace eligible listening frames | 20 / 32 | 640 ms | 400 ms |

No position improved at both steps. At 12 positions there was no unsent packet to replace. The saving from replacement equalled the duration removed in all 32 pairs and again at eight repeated positions. This explains why clearing the queue cannot save a fixed second on every turn.

### Did joining the halves cause the wait?

An eight-position repeat included the previous split renderer that returns all 32 frames together. The same recorded question ran in shuffled order at each position.

| Delivery | Median to first sound | Faster than the joined split |
| --- | ---: | ---: |
| Previous split, returned together | 4.52 s | Reference |
| Native two-step renderer | 4.20 s | 2 / 8 |
| Separate halves, preserve queue | 3.72 s | 5 / 8 |
| Separate halves, replace unsent listening | **3.32 s** | **8 / 8** |

The earlier split still needed all 39 audio ticks and two rendering passes before publishing. It took a median 1,017 ms to render its first speaking block. The new path delivered a first segment after 481 ms of rendering. It also shortened the audio window and changed the listening schedule. Only the two separate-half rows isolate the effect of replacement.

The input PCM and packet arrival schedule matched within each group. The same 24 kHz recording was converted anew for each job. The converter varied by up to two PCM16 units between conversions, so each job validated the rounding and reused one conversion across its own methods. The two separate-half methods repeated the same first sounds at all eight shared positions. The native method repeated seven. At the eighth, its first speech moved from tick 185 to 217. Waiting to request the render increased from less than 1 ms to 797 ms and player wait increased by 477 ms. A single run can be off by a whole 1.28 s block.

### Secondary checks

- A search acknowledgment reached the VM in a median 4.02 s versus 5.30 s at four starts. The actual search result was outside this recording. Two separate requests to speak had medians of 2.86 vs 3.98 s and 3.18 vs 4.30 s from a software trigger. Neither trigger is a spoken question.
- The first three playback jobs produced 204 uninterrupted turns from five recordings. The response sample sequence was intact and none showed added silence, overlap or a playback gap. Independent packet resampling in the control changed some output samples at joins, by up to 1,249 PCM16 units. Carrying the filter across 16 + 7 segments matched one continuous filter on these turns. That check precedes lossy AAC encoding.

## How short can the audio window be?

These are paired restarts from the one unflagged source, with two portraits and four timing shifts. A tick is 40 ms. A late evaluation took longer than the span of video it generated. A playback reserve can mask a late evaluation.

| Ticks + lookahead | Available input | Median absolute opening error | Missed render deadlines | Computed frames/s |
| --- | ---: | ---: | ---: | ---: |
| 16 + 7 | 920 ms | 120 ms | 0 / 88 | 31.2 |
| 16 + 3 | 760 ms | 200 ms | 0 / 88 | 31.3 |
| 16 + 0 | 640 ms | 220 ms | 1 / 88 | 31.2 |
| 8 + 7 | 600 ms | 120 ms | 176 / 176 | 16.3 |
| 8 + 3 | 440 ms | 200 ms | 176 / 176 | 16.2 |
| 8 + 0 | 320 ms | 320 ms | 176 / 176 | 16.2 |

The repeated 16 + 7 run used the **same fixed prompt** for the native two-step model, the previous split implementation that joins both halves, and the new independent halves. Four sources × two portraits × four shifts gave 32 matched sets. Three of those sources have prior quality flags. The generated RGB and final noise state matched the joined split in all 32 cases for the same input. This comparison tests the computation at fixed boundaries. A live branch that replaces listening time changes the input timeline.

| Restart measure | Two-step joint | Independent 16 + 7 |
| --- | ---: | ---: |
| Unflagged median absolute error | 160 ms | 120 ms |
| Unflagged open ticks during a closed pause | 24 / 90 | 21 / 90 |
| Flagged median absolute error | 120 ms | 120 ms |
| Flagged open ticks during a closed pause | 129 / 572 | 157 / 572 |
| Flagged first-word motion losses above 20% vs joint | control | 3 / 24 |
| Unflagged p95 compute per 32 frames | 554 ms | 1,029 ms |
| Flagged p95 compute per 32 frames | 555 ms | 1,035 ms |

Only three unflagged opening times improved. Four worsened and one tied. The scoring window began with the mouth already open in one case for each method. The 16 + 7 stress run missed one deadline at 651 ms. Median head / shoulder movement on the unflagged material was 0.53 / 0.08 pixels per tick versus 0.41 / 0.08 for joint rendering. Movement magnitude cannot establish naturalness. The restart scorer applies the existing 24 FPS selection. The VM movies retain the native 25 Hz clock.

**Counterexample.** At the original alignment of case 1 on portrait 07, joint generation matched the recorded opening exactly. The 16 + 7 version opened 280 ms early. A separate 32-clip trial that selected the existing listening and onset cues on each segment gave 140 ms median error in each group and 22 / 90 and 180 / 572 false-open ticks. Leave that combination off. Its unshifted example was already open at the start of the scoring interval.

## Cache economics

- Changing the uncommitted future and restoring a saved prefix reproduced the retained frames, the regenerated suffix and the final state in 16 of 16 branch tests. This covers working history with 7, 3 and 0 lookahead ticks and strict history with 7. Each test has an explicit cutoff for available PCM.
- One working midpoint retained about 2.62 GiB, including 888 MiB of prefix keys and values. Median restore took 0.81 ms. Peak PyTorch allocation in the main replays was 44.16 GiB versus 40.38 GiB for the original.
- Caching the fixed text projections preserved RGB and noise in eight paired checks. The cache took 2.25 GiB and saved about 4.6 ms per half or 10.3 ms per native block in these small trials. Leave it off by default.
- For 158 first halves and 158 second halves, median wall time was 552 and 454 ms, with p95 of 564 and 475 ms. Median denoising took 445 and 344 ms. The decoder still spent about 95 ms on **each** half. Saving a checkpoint is cheap. Generating two half-blocks repeats expensive work.

| History used at a fresh block | Advance work | First half | Second half | Total |
| --- | ---: | ---: | ---: | ---: |
| Working copy | 0 ms | 545 ms | 448 ms | 996 ms |
| Strict, computed on demand | 0 ms | 651 ms | 448 ms | 1,098 ms |
| Strict, prepared early | 198 ms | 452 ms | 448 ms | 1,098 ms |

These are independent medians from 16 paired contexts. Preparing history requires about 1,204 MiB of retained GPU storage and an unchanged prompt. It reproduced strict history frames exactly in 16 / 16 contexts. Forced stops inside attention reproduced the expected output after retry in 64 / 64 checks across the two halves. Only the strict arms are expected to match each other.

Advance preparation moves computation off the response path only if there is spare time. At the observed speaking boundaries, 12 / 32 arithmetic replies and 8 / 20 sunset replies began on the first half of a block. The other replies began on a second half that already had a cached prefix. Even a faster initial render can end up waiting for the same playback slot.

### How much time does earlier preparation save in the player?

Using the measured median budgets above on a virtual clock, **112 of 128** ordinary starts played at the same time whether strict history was prepared in advance or on demand. The other 16 started one slot (640 ms) sooner. The average saving was 80 ms and the median paired saving was zero. This optimistic simulation assumes all 198 ms of preparation fit into otherwise unused time. Against working history it saved 40 ms on average, again with a zero paired median.

The [CPU simulator](phase2/simulate.py) exercises the actual scheduling code with placeholder pixels. It starts the clock on the first generated audio packet. Its times exclude the caller, turn detector and voice provider.

| Scheduling check | Trials | Result |
| --- | ---: | --- |
| Reserve search | 3,584 | 83 underruns across the grid. The selected 300 ms active reserve and 140 ms replacement reserve had none in 256 starts. |
| Original, split and replacement policies | 3,072 | Eight replacements missed their deadlines during a 120 ms GPU delay. The old video played, the audio retried and none of the runs stalled. |
| Listening lead-in and standby | 2,048 | No underruns in these uninterrupted responses. |
| Strict history comparison | 1,536 | One 16 ms underrun with inline preparation, a 120 ms playback receipt interval and 40 ms transit. |

All 10,240 trials preserved the input samples in order. These initial stress tests vary one condition at a time, including a 300 ms delay in audio delivery. A playback underrun and a missed replacement deadline are different events. We test simultaneous delays below.

## Interruption behavior

The same longer reply was cut 35–1,265 ms after its first sound. Each of 16 cut times used a specified listening position. The control here is the private diagnostic player that deliberately keeps old video and mutes its audio. Production cancellation has different semantics.

| After cancellation | Old speech video, median | First new listening frame, median | Visible holds | Longest hold |
| --- | ---: | ---: | ---: | ---: |
| Diagnostic mute only | 2,020 ms | 2,020 ms | 0 / 16 | 0 ms |
| Roll back, finish the stale render | 502 ms | 721 ms | 12 / 16 | 669 ms |
| Roll back, abort the stale render | 501 ms | 585 ms | 10 / 16 | 299 ms |

The VM mix had no old voice samples after the mute. The interruptible path handed off no newly stale speech packets. The diagnostic control handed off seven after the mute. A listening packet identifies the input used to generate it. Its arrival does not prove the mouth has closed. These cuts start with cancellation already confirmed and omit caller detection and remote transport.

### What still takes half a second?

On the abort path, the **mean** time back to listening was 591 ms. The following pieces add up on the same playback clock.

| Where time went | Mean | Implication |
| --- | ---: | --- |
| Remainder of the packet already playing | 290 ms | An earlier switch needs an earlier valid visual checkpoint. |
| Another speech packet waiting to start | 200 ms | Five of 16 cuts had a full 640 ms continuation already sent. |
| Waiting without a new frame | 101 ms | The renderer can sometimes use idle GPU time to prepare a fallback. |

The second and third delays trade off. If we hold a packet longer and cancellation arrives, the renderer may have less time to produce listening motion before the old packet ends.

### Preparing a listening alternative

The experimental standby policy computes a listening alternative from the same sent state when a valid speech continuation is already buffered. Only a confirmed cancellation can select that alternative. On the first 16-cut run, six preparations were used. Median wait to listening went from 585 to 564 ms. The number of holds stayed at 10 / 16. All 16 pairs sent identical H.264 packet contents and response samples. This comparison excludes presentation timestamps, which can change when a packet arrives late.

In one control run, a requested cut 80 ms after voice onset arrived 96 ms late. The original replay driver could be asleep awaiting the next source packet when the reply began. We kept that observation in the table, made the feeder wake on the first playout announcement, and repeated the full comparison. The cut ledger records actual trigger error separately from the time taken to mute.

Four uninterrupted sunset trials and four generated tone trials preserved the entire sent response and the H.264 bytes in every pair. Preparing alternatives added an average 1.04 s of accumulated renderer requests over the longer reply and 0.26 s over the tone. These are differences in time spent waiting for completed or cooperatively aborted renders. They exclude unfinished work when a replay ends and are not measurements of device utilization. First voice timing did not change.

### Can we send the next speech packet later?

After the first word, the normal scheduler sends a continuation once at most 160 ms remains on the last playback receipt. Reducing that reserve makes additional cancellations possible, but a late receipt can leave the player empty. We tested a second rule. Wait until the usual receipt arrives. Then allow a short extra wait, bounded by the earliest possible end of the previously sent media on the sender clock. Cancel the wait if the packet becomes stale. A timer alone can never push media beyond the normal receipt limit.

| Reserve on speech continuations | Gaps over 1,024 simulated starts | With an extra 120 ms transfer spike on packet two |
| --- | ---: | ---: |
| 160 ms from receipts | 0 | 6 / 128 |
| 120 ms from receipts | 62 | Untested |
| 80 ms from receipts | 195 | Untested |
| 40 ms from receipts | 392 | Untested |
| 80 ms with timer | 0 | 128 / 128 |
| 120 ms with timer | 0 | 6 / 128 |

The spike tests use a 40 ms path and add one delay to the second speech packet. The first audible reply time stayed fixed. A smooth fixed-delay run missed the strongest failure, where an additional 120 ms made the 80 ms timer stall on every start. With a smaller 80 ms spike, the original reserve and both timers stalled in 2 / 128 runs. At a 40 ms spike all three had zero gaps. These 7,680 additional runs include a repeat of the standby reference. The interactive code keeps the normal 160 ms policy.

### What if the delays happen together?

We delayed the first speech render by 120 ms, held incoming audio for 300 ms, sent playback receipts once every 120 ms and used a 40 ms path. A 120 ms spike on the second speech packet caused gaps in **80 of 128** starts with replacement. These were exactly the 80 runs in which the scheduler replaced a listening packet. Keeping all short packets gave eight gaps. The original 32-frame schedule gave zero. Their median delays from first provider packet to playout were 1.98, 2.38 and 3.24 seconds respectively.

Two decisions matter. The renderer requires enough time on top of predicted render cost to replace a listening packet. The sender uses a separate reserve when delivering subsequent speech. Increasing the second reserve sends more speech early, so it also makes more video impossible to recall.

| Extra time required for replacement | Reserve for later packets | Median start | Gaps with 120 ms spike | Mean time with a successor already sent |
| ---: | ---: | ---: | ---: | ---: |
| 140 ms | 160 ms | 1.98 s | 80 / 128 | 490 ms |
| 140 ms | 240 ms | 1.98 s | 8 / 128 | 776 ms |
| 260 ms | 160 ms | 2.16 s | 38 / 128 | 506 ms |
| 260 ms | 240 ms | 2.16 s | 0 / 128 | 781 ms |
| 260 ms | 280 ms | 2.16 s | 0 / 128 | 985 ms |
| 380 ms | 240 ms | 2.36 s | 0 / 128 | 764 ms |

The last column sums intervals across a 3.01 s response when the current packet was playing and the next speech packet had already left the sender. A cancellation in one of those intervals can leave another 640 ms of committed motion. It is an exposure measure. It does not measure how long an interruption took.

With **260 ms extra time and 240 ms for continuations**, the sender replaced 38 of 128 packets instead of 80, kept the first-word send rule and eliminated gaps in 512 simulated turns spanning four spike sizes. Changing the receipt interval to 100 ms and moving the 120 ms spike to packet three, four or five gave zero gaps in another 384 trials, versus 312 on the original short policy. The median first sound moved from 1.96 to 2.02 s in that comparison. An earlier send alone still failed eight times on packet four.

These 9,984 additional trials bring the [virtual-clock total](evidence/phase2/schedules.csv) to 27,904. The cases deliberately concentrate failures. Their proportions are unsuitable for estimating real network reliability. The conservative option remains in the simulator. Test it against actual receiver traces and cancellations before changing a live policy.

### Did the timer help on the H100?

We repeated all 16 cut points with three policies. The audio stopped within 0.09 ms of dispatch on the VM mixer in all 48 attempts, and no new stale speech packets were sent. The player could still show speech video after muting.

| Policy | Old speech video, median | First listening packet, median | Holds | Longest hold |
| --- | ---: | ---: | ---: | ---: |
| Abort and restore | 502 ms | 583 ms | 10 / 16 | 434 ms |
| Also prepare listening | 502 ms | 560 ms | 9 / 16 | 240 ms |
| Also time the continuation at 120 ms | 472 ms | 556 ms | 10 / 16 | 255 ms |

In 47 runs, cancellation was dispatched within 2 ms of its target. In the remaining control run, a requested cut at 1,015 ms arrived **135 ms late**. The replay clock fix removed a known wait but could not guarantee prompt execution on the host. Dropping the entire affected trio as a sensitivity check changes the median time to listening to 584, 575 and 559 ms. The timer reduced the number of already committed continuations from five to four. It did not reliably prevent holds.

Two runs explain why timing is sensitive to scheduling. At the 420 ms cut, the timer avoided committing the next 640 ms of video and restored listening in 138 ms versus 779 ms. At a different start with a 500 ms cut, the timer trial lost a replacement opportunity **before** the timer could apply. The first reply landed 640 ms later. The timer and ordinary rollback produced the same packet plan in only 14 of 16 runs. Preparing listening without changing the send time preserved the ordinary plan and compressed video in all 16.

The timer replay without interruptions preserved the first audible time, the H.264 bytes and the entire sent waveform in all eight pairs. None stalled. Preparing those alternatives added a mean 957 ms of accumulated render requests for the longer reply and 237 ms for the tone. Keep standby and the timer disabled.

### Can the next reply survive a cancellation?

Two long-lived sessions each handled eight cuts and new replies. Four new answers arrived immediately and four arrived after a 120 or 480 ms pause in each session. Distinct generated tones made replaying old samples detectable. The receiver rejected all 16 injected late chunks and played all 16 new signals sample for sample. There were no gaps **within** the new audio. During transitions each policy held video twice, for up to 284 ms with rollback and 188 ms with standby.

The median time from the new 48 kHz signal to the start of its VM packet was 1,845 ms with rollback and 1,729 ms with standby. This timing excludes any question, voice generation or network. The checkpoint bank held at most four snapshots after a completed request and released them at session end. Peak PyTorch allocation was 44.16 GiB. The resident model still occupied 36.92 GiB afterwards.

## Is the visible change at the cut a model error?

Across the original 31 compressed VM clips, the mean absolute grayscale change on entry into the first speech packet was 5.69 times the local median step, using 12 steps on each side. Ordinary listening packets had the same effect. We matched 105 listening boundaries to the same position in the 32-tick cycle, skipped startup and took the median change within each clip. The speech boundary was a median **0.98 times** that control, ranging from 0.94 to 1.11. A large change relative to the neighbouring frames alone is weak evidence against rollback.

To isolate compression, we re-encoded 64 stored RGB clips with exactly the same pixels and three H.264 layouts. The table gives median change at the midpoint and original boundary, each divided by the median of six steps on either side. Each row contains 58 measurements.

| Renderer and location | Raw pixels | Reset every 16 | Reset every 32 | One encoder per crop |
| --- | ---: | ---: | ---: | ---: |
| 16 + 7, midpoint | 1.19 | 2.77 | 1.15 | 1.15 |
| 16 + 7, original boundary | 2.58 | 3.75 | 3.78 | 2.09 |
| Joint, midpoint | 1.03 | 2.80 | 1.04 | 1.04 |
| Joint, original boundary | 2.41 | 3.39 | 3.46 | 1.96 |

With 16 + 7, opening the encoder at the midpoint raised the **absolute** change in 58 of 58 comparisons against the 32-frame layout. It added 20.5% to total encoded bytes across those 32 cropped clips. The raw frames also changed more at the original boundaries. Changing compression can address the extra midpoint effect. It cannot fix the model's own motion or prove a perceptual improvement.

The optional **Paired H.264** encoder emits the first 16 frames immediately and retains the encoder state. If a discarded suffix already consumed that state, it encodes the retained prefix again, checks the exact bytes and then encodes its replacement. If the bytes differ, the suffix starts with a new keyframe. The extra state is bounded to one prefix per session. This option requires a continuous decoder, as in the private Prompt movie. The live browser socket still requires independent packets.

For all 84 complete 32-frame groups in these crops, we deliberately encoded the wrong suffix first, dropped it and encoded the correct replacement. Both versions reproduced the exact bytes of an uninterrupted encode of their own 32 frames. The 232 boundary measurements were identical before and after moving the original encoder into its own module.

### What did the encoder cost during playback?

We repeated four start positions on each of two recordings. In all eight pairs the first audible window stayed on the same tick. The amount of video sent through the last speech packet fell by **19.9%** over the same frame counts. Both versions kept the response audio intact.

| Recording | First sound, both medians | Independent bytes | Paired bytes | Median time after render until encoded, independent → paired |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 3.32 s | 2,861,664 | 2,294,539 | 27.8 → 37.2 ms |
| Sunset | 3.20 s | 4,592,316 | 3,676,157 | 25.6 → 43.2 ms |

The last column includes scheduling and CPU encoding of the first packet containing voice. This time fit within the existing send reserve in these trials. The byte counts cover video packets at the VM, excluding MP4 packaging, voice and transport overhead. No conclusion about FaceTime bandwidth follows from those counts.

Eight additional cut positions gave 5,617,141 bytes with independent packets and 4,501,909 bytes with paired encoding for matched durations. In both conditions six of eight cuts held a frame. The median wait for the next listening packet was 584 and 583 ms respectively. The longest hold grew from 307 to 316 ms. The codec reduced bytes without resolving the interruption delay.

### What survived the MP4 export?

We saved the first prespecified position in each recorded comparison. This produced 30 ordinary movies and seven with interruptions. The [decoded results](evidence/phase2/movies.csv) cover 9,697 frames. The largest timestamp difference from the VM schedule was under 0.001 ms. The audio onset fell in the original 20 ms bin for all 37 clips. All uncut movies kept 40 ms between frames. The largest interval on a cut was 708.5 ms, including the hold already present on the VM.

Across 20 audio comparisons aligned on the scheduled first sound, 1,149 windows of 40 ms exceeded −46 dBFS in at least one version. None was completely silent on the other side. One window 5.48 s into the sunset response had a waveform cosine similarity of 0.79. Every other active window reached 0.95. In the seven interrupted movies the decoded AAC had a small residual immediately after the mute, at most 112 PCM16 units. No 20 ms window after the mute exceeded the same level threshold and all samples after 100 ms were zero. The [audio ledger](evidence/phase2/sound.csv) separates this lossy export check from the exact sent-sample checks.

Correct timestamps alone cannot establish lip-sync. The tracker found landmarks on every frame, but its geometric mouth gap exceeded 0.08 in 3,024 of 3,135 waiting frames on this portrait. A resting smile can cross the threshold. We use the aligned restart examples above to evaluate movement timing and keep the actual videos for private review.

### What can delay cancellation on the host?

During one arithmetic replay, a Python garbage collection took 155 ms. The longest interval between playback checks in the same turn was 158 ms, despite a 10 ms polling target. Playback continued without a gap. That observation led to a separate CPU test of the cancellation timer with the playback modules imported, no model loaded and no voice connection.

| Condition, eight repetitions each | Median timer lateness | Median cost before starting the timer |
| --- | ---: | ---: |
| Normal | 0.17 ms | 0 ms |
| Collect young objects 10 ms before deadline | 0.24 ms | 0 ms |
| Run a full collection 10 ms before deadline | 73.63 ms | 0 ms |
| Run a full collection before the test | 0.19 ms | 82.18 ms |

A full collection took a median 83.44 ms when it interrupted the 35 ms timer. Moving the work earlier charged the cost at startup. This tests what happens under a forced pause. The original 135 ms late cut predates the collection logs, so its cause remains unknown. The playback process keeps normal garbage collection enabled.

All 16 instrumented cut dispatches in the paired encoder experiment were within 1.55 ms of the target. No collection overlapped a requested cut. One turn did include a 139 ms collection and a 144 ms interval between polls at another time.

## Decision and integration handoff

Keep **Two steps** as the default. The private **Checkpoint 16 + 7** choice is useful for testing queue replacement. The seven ticks refer to future audio the renderer may actually see. A checkpoint is safe to reuse only under the same already committed prefix and lookahead contract. The working implementation makes no claim of zero future context.

| Question | Result | Decision |
| --- | --- | --- |
| Can we send the first half independently? | A saved midpoint survived changes to later input. Fixed-boundary outputs matched the previous split in 32 / 32 cases. | Keep this implementation for research. |
| Can we shorten audio collection further? | Removing lookahead worsened opening time. All 528 eight-tick evaluations ran over budget. | Preserve seven ticks. |
| Does playback start sooner? | Both recorded questions improved at nearly every tested position. | Verify the same boundary at the remote receiver. |
| Is it cheap enough? | The matched p95 for 32 ticks increased about 86%. The target allowed 5%. | Do not promote. |
| Is the mouth timing reliable? | Median unflagged error was 120 ms against a 100 ms target. One example opened 280 ms early. | Do not claim better lip-sync. |
| Can a cancellation always return to smooth listening? | Some old speech frames remain committed and some transitions stall. | Keep a hard distinction between a muted track and a corrected image. |

For integration, the renderer owns the branch identity, saved state, permitted audio and paired samples. The publisher owns the last irrevocably sent media time and the most recent real playback receipt. It must report both in the same media clock. An older render cannot make either clock move backwards. Send a cancellation with the response identifier, mute the matching audio at the receiver and reject late packets from that response. Preserve the already sent prefix and remove only its replaceable descendants. A missing receipt must never be treated as proof of playback.

The next production measurement needs the receiver's actual audio and video times, plus a recording of phone output on the same question. A local render timestamp cannot tell us how long FaceTime queues media. For model work, the repeated denoising and second decoder pass are the largest measured extra costs. Before changing weights, collect permissioned, aligned speaking and listening clips with pauses, partial words, interruptions and restarts, and split them by person. The current material cannot establish identity retention or human preference.

To roll back a playground trial, end it and select **Two steps**. No checkpoint file, service setting, default model or user account needs to change.
