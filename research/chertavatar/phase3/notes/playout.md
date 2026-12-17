# Answer timing and interruption recovery

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## How much of the speedup reaches the caller?

The [playback replays](../../evidence/phase3/turns.csv) use saved provider packet arrivals and a receiver on the GPU host. Each row measures time from the recorded question-end marker to the first scheduled non-silent speech. The answer interval brackets the first informative word in that same recording, with a margin for the 20 ms audio bins. All branches use the same waveform and buffer contract. No live microphone, Apple bridge, network path to a phone or phone speaker enters this clock.

| Recorded question | Previous checkpoint | Faster checkpoint with join correction | First informative word, faster version | Earlier / same / later |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 3.32 s | 3.16 s | 3.42–3.54 s | 2 / 6 / 0 |
| Sunset | 3.20 s | 3.20 s | 4.22–4.34 s | 0 / 8 / 0 |

**The median paired change was zero on each question.** Two cases won one 640 ms slot. Both the one-packet and two-packet H.264 configurations showed the same timing. The difference between the arithmetic medians is 160 ms, which is a different statistic. There are eight positions per input and arm, too few to report a tail percentile.

On the sunset question, the first speech render dropped from 487 to 232 ms at the median. The wait after encoding rose from 243 to 537 ms. The first audio arrived about 1.29 s after the question and collecting context took another 800 ms. Faster computation cannot move a boundary already handed off to the receiver. These are medians of separate stages and need not sum to the median of the total.

Across all 64 regular replays, the waveform reached the scheduler without sample loss, insertion, overlap or a playback gap. The [decoded movie check](../../evidence/phase3/sound.csv) found no mismatched silence in 468 active windows. It covers one position per input. Saved MP4s expose all 25 model ticks per second for diagnosis. The regular publication cap stays at 24.

**Interruptions are still a blocker.** In [eight matched cuts](../../evidence/phase3/cuts.csv), holds fell from seven to three, with the longest falling from 525 to 103 ms. Median time back to listening fell from 582 to 502 ms. However the median committed speech motion after mute rose from 426 to 502 ms. At the 500 ms interruption, an extra 16-tick continuation had already left the sender. Stale movement lasted 700 ms versus 59 ms. No stale audio passed the VM mute. The two compressed cut movies had low AAC tails of at most 91 PCM16 units and zero samples after 100 ms. A hold is time waiting for the next image. A stale frame is old motion playing after the mute. Those failures need separate measures.

### Replaying real cue changes

I repeated the study using the listen, onset and speaking cues. There were [60 normal turns](../../evidence/phase3/cue_turns.csv), three saved inputs, four timings and five renderers. The 12 comparisons per method use matched audio. All delivered their exact scheduled PCM with no gap, overlap or insertion. On the exported movies the [sound check](../../evidence/phase3/cue_sound.csv) found no mismatched silence in 928 active windows. The accelerated calibrated renderer (`balance7`) started one arithmetic response 640 ms earlier than the original dynamic cue renderer (`cue7`). The remaining eleven starts tied. On the search input, 4.02 seconds is the median to the first sound. There is no annotated first informative word for that trace.

Keeping four packets on a shared encoder (`carry7`) cut the total video payload from 12,296,734 to 8,464,903 bytes across the 12 turns without changing scheduled starts. Only the first timing per question was also decoded into a movie. In those clips [waiting mouth gaps](../../evidence/phase3/cue_movies.csv) exceeded 0.08 on 250 of 250 sampled ticks with a fixed speaking cue, 136 with dynamic cues, 143 with global lighting, and 126 after switching the encoder too. The large difference between identical renderer settings under different compression is a warning about the landmark threshold. The cases reuse the same portrait.

The [cut repeat](../../evidence/phase3/cue_cuts.csv) included eight cuts for each of `stream7`, `balance7` and `carry7`. Holds affected six, three and three cuts. All three arms continued old speech motion for about 700 ms at the difficult 500 ms cut. Even the unchanged arm did so in this repeat. That extra packet depends on when the sender commits relative to the cancellation. It cannot be attributed to the faster renderer alone.

### Can we choose an earlier slot safely?

[Virtual replay](../../evidence/phase3/virtual.csv) reuses the actual queue with simulated render, transport and receipt timing. It starts at synthetic speech arrival, so its delays cannot be compared to question-to-sound measurements. I screened seven choices across 6,272 scheduled turns. An aggressive budget with a partial first packet (`lead7`) started 79 of 128 ordinary turns earlier but introduced two gaps. Reject that shortcut.

The guarded version (`recent7`) watches the last 16 receipt ticks, falls back after batched, stale or missing progress, and reserves time to receive and render the continuation. On [2,688 further simulated turns](../../phase3/schedule.py) across two modes, changed render times and 20, 120 or 240 ms source packets, ordinary waiting p95 fell from 2,160 to 1,920 ms. Of 192 ordinary pairs, **54 started earlier, 54 later and 84 tied**. There were no new gaps. In three combined stress conditions, the fallback left 136, 176 and 192 gaps per 192 cases respectively. This exposes insufficient transport headroom. The median paired gain was zero.

### Does the latest scheduling rule help on a replay?

I used three existing provider traces again at four different starting positions, 36 turns. [The rule](../../phase3/deadline.py) uses recent receiver acknowledgements before considering a different starting slot. It also estimates whether the next packet can arrive in time. No receiver gap appeared in these 36 replays.

| Median component in milliseconds | Previous checkpoint | Faster checkpoint with encoder continuity | Same renderer with receipt rule |
| --- | ---: | ---: | ---: |
| First response render | 523 | 234 | 230 |
| Waiting for audio context | 801 | 801 | 662 |
| Leading silence | 80 | 80 | 220 |
| Question end to first non-silent sound | 3,360 | 3,340 | 3,180 |

Each component has its own median and they do not add to the median total. With the receipt rule, only 5 of 12 matches began earlier than the previous checkpoint. Three tied and four started later. Against the faster renderer alone, four started earlier and five later. **The median paired difference was zero for both comparisons.** The arithmetic answer began around 3.42–3.54 s and the sunset answer around 4.10–4.22 s with the receipt rule. Retrieval has no annotated first informative word. [Turn data](../../evidence/phase3/recent_turns.csv) · [Audio checks](../../evidence/phase3/recent_sound.csv)

Eight additional interruption positions show the tradeoff. The simulated receiver held the last image in 7/8 previous runs, 3/8 with encoder continuity and 4/8 with the receipt rule. Worst holds were 533, 120 and 166 ms. No method sent a late speech packet or played nonzero samples after muting. Previously issued speaking video could still remain for up to 573, 700 and 734 ms respectively. That is time assigned to old video, not a measurement of visible lip movement on a phone. **Keep the simpler timing rule.** [All 24 cuts](../../evidence/phase3/recent_cuts.csv)

## Does the combined renderer change the timing?

The [four-arm replay](../../evidence/phase3/packed_turns.csv) compares the earlier fixed-cue `stream7` checkpoint with a faster renderer, dynamic cues, four-packet encoding and three lighting treatments. `carry7` keeps global calibration, `tracked7` adds local exposure and `joint7` also limits color cast. They share the 45-layer reuse, prompt slots, audio preparation and decoder kernels. Three recorded questions each start at eight offsets. The voice provider timing, PCM, output cadence and seven ticks of lookahead stay fixed. The comparison with `stream7` includes the prompt policy, encoder and scheduler. It cannot isolate any one kernel.

| Median time, ms | Earlier checkpoint | Combined lighting | Change |
| --- | ---: | ---: | ---: |
| First speech render | 504 | 199 | −305 |
| Delivery after render | 257 | 483 | +226 |
| Question end to first arithmetic sound | 3,320 | 3,160 | −160 |
| Question end to first sunset sound | 3,200 | 3,040 | −160 |
| Question end to first search sound | 4,020 | 3,860 | −160 |

**Six earlier, eighteen equal, none later.** Two starts per recording advanced 640 ms with each optimized arm. The median of paired changes is zero. Pooling all 24 setups, the median fell from 3.42 to 3.26 s and p95 fell from 4.18 to 4.02 s. These are descriptive timings for the first nonzero speech, which may be a filler or an acknowledgment. Only the arithmetic answer had an informative word marked here. Its median interval moved from 3.58–3.70 to 3.42–3.54 s. In all 24 cases the new lighting paths kept the same start as `carry7`. Receiver gaps reached 16.46 ms on one search playback with the earlier checkpoint. No optimized turn had a gap.

Allowing for startup shapes is important. Over the 72 accelerated normal replies, the transformer replayed its graphs 1,794 times and used the eager path 144 times. The audio cache served 315 silent requests and bypassed 72 calls. The measured stage medians have different orderings across starts and cannot be added together.

**Did the packed caches change the image?** Beside this four-way experiment, compare `carry7` with its earlier [512 implementation](../../evidence/phase3/accelerated_packets.csv). With exactly the same input and returned PCM on all 24 turns, three began 640 ms earlier and 21 tied. The 19 with both a matching speech schedule and matching count of samples issued at replacement reproduced 346/346 coded packet hashes. Across the common prefixes of all 24 matches the count was 402/413. Two turns with the same schedule replaced listening video one packet earlier and had 11 changed hashes. Each of those coded streams matched a *different* start offset of the old worker with the same issuance count and schedule. Replaying an earlier decision can change which speculative encoder survives. The primary comparison remains the same-offset pair. Unlike the uncompressed `exact` comparison, this is **not** a byte-identical playback result. [Three decoded audio comparisons](../../evidence/phase3/accelerated_audio.csv)

[On eight interruptions per method](../../evidence/phase3/packed_cuts.csv), the receiver held a picture on seven earlier cuts and two with each faster worker. The longest hold fell from 538 to 40 ms for `joint7`. But already issued speaking video could remain for up to **699 ms**, versus **574 ms** previously. PCM stayed prefix-exact with no late speech packets or nonzero samples after mute. The encoded soundtrack of the saved cut still had a small tail (peak 83 out of 32,768 for `joint7`), zero past 100 ms. A shorter hold is not the same as a shorter visible interruption. [Saved soundtracks](../../evidence/phase3/packed_sound.csv)

## Can an overlap change the video before dispatch?

An unissued 16-tick speech packet can sometimes benefit from the latent context of the next one. The [optional join](../../phase3/stitch.py) replaces the last eight pictures in the first packet and the first six pictures in the second. Both must be adjacent speech from the same response and epoch with continuous sample offsets. The second packet must have been rendered from the first packet's exact checkpoint. A separate H.264 keyframe protects the original encoder. Immediately before dispatch, compare audio bytes and timing, confirm that the pair is still in the queue, and take both changes together or send the original. The sender never waits for this second encoder.

[Across 24 normal replies](../../evidence/phase3/join_stats.csv), 71 adjacent speech pairs crossed a block boundary. That count ignores whether the next packet was already available. Just 18 pairs received an offer and 15 used it. Three expired. The selected encodes averaged 25.9 ms. The closest finished 12.6 ms before dispatch. The normal stream used 17.66 MB of video versus 17.52 MB for `carry7`. The byte difference across whole streams also includes changes in predicted frames and dispatch decisions.

All 24 starts matched `carry7`, with median 3.26 s and p95 4.02 s. Both methods recovered every source sample and had no receiver gaps on [full replies](../../evidence/phase3/stitched_turns.csv). [Eight cuts](../../evidence/phase3/stitched_cuts.csv) gave one more accepted join. No late speech packet or nonzero sample escaped the mute. Two holds reached a maximum of 39 ms, versus 37 ms without the alternate encode. Both allowed about 700 ms of already issued motion. The saved AAC track had a small transient after mute, with a peak of 105 out of 32,768 and zero beyond 100 ms.

**Leave off.** Only 15 of 71 potential joins changed. The decoder-only test needed much more frequent replacements to lower both spatial and temporal error. A positive result under the assumption of constant availability would overstate the likely benefit on a call.

## How much is the renderer alone worth?

Replay three recorded turns at eight offsets and eight interruptions at 512 × 384. Use the same input bank for complete turns. Keep the first 16-tick boundary, 7-tick audio lookahead, cue changes and H.264 grouping fixed for `source7`, `exact7` and `joint7`. The first uses the Phase 2 renderer, the second adds the combined optimizations with the full decoder, the third also changes the image. `stream7` keeps its earlier fixed prompt and independent H.264 packets, for continuity only.

Require the exact path to preserve every full motion sequence on fixed schedules in the separate renderer trials. For actual delivery, compare the H.264 bytes through the last common scheduled packet, and record the count of issued frames when the replacement starts. Check source PCM recovery, no active words after mute, any growth in issued talking video after cancellation, gaps and p95 playout latency. A faster first render counts as a conversation timing improvement only when the first sound also moves forward. A phone and native bridge are outside this replay.

## Keeping the gain through compression

A change in the receiver can hide an improvement in the renderer. With `balance`, the median visible step at the 16-tick midpoint was 1.17 before compression, 2.27 after restarting H.264 for every half and 1.00 when the two halves shared a bitstream. Joining the two halves for encoding still left a step of 2.33 at the next 32-tick reset. [Raw and encoded boundaries](../../evidence/phase3/delivery.csv)

I tested a [continuous encoder with bounded references](../../phase3/cadence.py). It hands off 16 frames immediately. A new group starts after a fixed number of packets, on reset or when a previously attempted continuation lost its place in the queue. Retrying a consumed encoder creates a keyframe. No output references a discarded branch. This is limited to a receiver that keeps its decoder and guarantees ordered delivery. Independent packets are still needed when the client decodes each packet from scratch.

| Packets per group | Median error at joins | Median encode per packet | Total bytes | Median luma PSNR |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.758 | 23.3 ms | 20,738,764 | 40.39 dB |
| 2 | 1.233 | 22.2 ms | 16,786,096 | 40.32 dB |
| **4** | **1.022** | **20.4 ms** | **15,009,909** | **40.32 dB** |
| 8 | 0.939 | 20.5 ms | 14,107,861 | 40.32 dB |

These [same-source comparisons](../../evidence/phase3/cadence.csv) use all 32 `balance` clips. Error measures the difference between encoded and uncompressed *changes* in luma at every packet boundary. The table shows the median of per-clip mean errors. All 32 improved with four packets versus two. At four packets the median of each clip's worst error still increased from 1.855 to 1.881 compared with one. Eight saved a further 6% of bytes, but a missing reference could then affect up to 5.12 seconds versus 2.56 seconds for four. I picked four for the VM interruption test. No packet loss, network or FaceTime transport is simulated here.

### Same audio, prompts and encoder

On [24 matched starts](../../evidence/phase3/isolated_turns.csv) per path, application-side optimization reduced work by substantially more than the first-sound clock. Input comprises three existing recordings shifted to eight phases each. First sound is the first local 20 ms bin over −46 dBFS on the VM playout clock. The voice sends small packets. It took roughly 800 ms after the voice event to have enough context for the usual 16 + 7 window.

| 512 × 384 path | First render | Hold after encode | First sound p50 / p95 | GPU worker time over the turn | Earlier / equal / later |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier checkpoint, `source7` | 483 | 257 | 3,480 / 4,316 | 8,291 | reference |
| Reuse, `exact7` | 203 | 471 | 3,260 / 4,020 | 4,620 | 8 / 16 / 0 |
| Reuse and appearance, `joint7` | 179 | 498 | 3,260 / 4,156 | 4,417 | 7 / 17 / 0 |

Times are milliseconds. Column medians are calculated separately. Worker time includes all dispatches during one turn, including listening, ahead of playback. Earlier, equal and later use the corresponding input and phase in `source7`. Every earlier start moved by exactly 640 ms. Mean paired savings were 213 ms for `exact7`, 187 ms for `joint7`. Both paired medians were zero. Rendering can finish earlier while the scheduled start remains fixed. Faster rendering has little effect on the voice service, waveform collection and a committed media timeline.

For `exact7` the two manually located answer intervals moved from 3.58–3.70 to 3.42–3.54 s on arithmetic and 4.30–4.42 to 4.06–4.18 s on explanation. Search first sound moved from 4.10 to 3.86 s. The answer after its acknowledgement has no marker. All 96 complete replays, including `stream7`, delivered the same input PCM without gaps, overlapping or inserted samples. No half was late.

**Codec history.** [Packet checks](../../evidence/phase3/isolated_packets.csv) found 319 identical compressed payloads among 355 comparable packets. Comparing identical delivered schedules accounts for 13 pairs. In eight of those pairs the encoder replacement started with the same number of pictures already sent, and all 144 payloads matched. The other five pairs account for all 36 differences, beginning at the first speech packet. On the slower run the old listening continuation could already have consumed the encoder. The safety fallback then starts a fresh keyframe. The model's fixed-input pixel equivalence test cannot establish compressed equality on a different encoder history. See the [idle encoding experiment](../../phase4/notes/transport.md#experiment-6-wasted-video-encodes).

**Interruption check.** Eight cut offsets per renderer produced no samples of speech after mute in the VM, late speech packets or wrong sent PCM. The largest hold fell from 545 ms on `source7` (seven holds) to 50 ms on `exact7` and 29 ms on `joint7` (two holds each). At phase 8, cutting 500 ms into playback exposed 59 ms of already issued speaking motion on `source7` and 699 ms on both faster paths. The original sender held the picture for 545 ms on this cut. The faster runs met the next deadline and committed another 640 ms of motion. The other seven offsets differed by under 2 ms. A lower hold time can therefore hide a harder cancellation problem. The movies at phase 16 cover one offset. The other offsets use the VM packet trace.
