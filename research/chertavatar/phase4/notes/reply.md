# What delays an answer?

[Results](../../PHASE4.md) · [Reproduction](../README.md) · [Measurements](../../evidence/phase4)

## Experiment 1. Keep the earlier speaking slot available

[AVTR-1](https://arxiv.org/html/2609.22913v1) distinguishes the start of speech from continuing speech and aligns the first partial audio window with preceding silence. [Runway Characters](https://arxiv.org/html/2611.05642v1) separately times work on the model and delivery of smaller packets. [TeleServe](https://arxiv.org/html/2612.08979v1) studies the delay from an action to visible feedback. These suggest measuring the first packet that can actually change, separately from render throughput.

Use the same [model and queue](../../phase4/pace.py) in all three arms. An [admission rule](../../phase4/onset.py) tries to replace an **unsent** listening interval using a saved checkpoint. It can keep zero to eight already quiet 40 ms ticks before the first source sample. No part of an active word is trimmed, extrapolated or sent ahead of its video. The renderer still sees 16 current ticks plus seven lookahead ticks. The rule checks 16 fresh playback receipts, budgets the next render as well as the current one, and reserves time against the first 40 ms of audio. It briefly defers new idle work if that work would block the slot. Already sent media is irrevocable in this test.

* `joint7` uses the previous planner. `paced7` and `pacedb7` budget 1.48 and 1.60 seconds respectively from first arrival for continuing speech, with a 270 ms allowance at the first deadline.
* In simulation compare all 32 phases, packet sizes, profiles and adverse traces **within each matched condition**. Reject a new or longer stall. Ordinary phases and stresses are separate. The confirmation grid changes the packet sizes and service times. It is a deterministic challenge set with repeated sources.
* On the H100 compare eight offsets on three recorded turns and eight interruptions per arm. Require exact normal PCM, no insertions, overlap or gaps, no cancelled sound after mute, no extra old speech sent, no increased worst hold, and no more late branches. Compare median, p95, paired earlier/equal/later counts, delay to the two known content landmarks and changes in the actual playback boundary. Require a lower mean wait and no higher p95 or slower case median. Treat an earlier start with worse interruption behavior as a trade-off. Inspect the resulting movies for discontinuities before proposing any change to the demo.

### Where the first rule goes wrong

On the H100, all 72 complete turns kept their source PCM, with no inserted or repeated samples, delivery gaps or late branches. First sound includes any filler. Compare each phase with its own control before interpreting the differences between medians.

| Policy | First sound median / p95 (ms) | Earlier / tied / later out of 24 | Mean paired gain | Worse cancelled motion by >40 ms, out of 8 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 3,260 / 4,020 | 0 / 24 / 0 | 0 ms | 0 |
| Earlier slot | 3,040 / 3,860 | 7 / 14 / 3 | 102 ms | 2 |
| Conservative | 3,100 / 3,996 | 5 / 17 / 2 | 53 ms | 0 |

The median paired gain was **zero for both**. With the first rule, the arithmetic landmark shifted to 3,240–3,360 ms and the explanation landmark to 3,920–4,040 ms. The median hold after render fell from 486 to 303 ms. The roughly 800 ms of context collection barely moved. No extra speech followed the mute command in the PCM. On the saved movies, all cut tails were silent 100 ms after mute. One low-correlation decoded audio window occurred at 5.48 s on the earlier-slot explanation. The PCM check alone cannot guarantee identical compressed playout.

Two interruptions left an extra 320 and 360 ms of old mouth motion on screen with the earlier-slot rule. **Reject that rule.** The conservative rule was slower on two turns. The turning point is whether the first speaking packet wins a *different* release boundary. If both would fit the same one, all retained quiet time is paid for. The three earlier-slot regressions used exactly three, four or five extra ticks there (120, 160 or 200 ms). See [the paired decomposition](../../phase4/waiting.py).

### A guard at the last dispatch opportunity

Before sending a partly quiet packet, veto it if a full packet could plausibly fit the same slot. Use the smaller of the observed shortage and the remaining time on the 800 ms estimate. A 40 ms margin favors waiting. This estimate cannot authorize speech or read future packets. Check it at the final dispatch decision so the usual planner does not launch an idle job while we wait.

* The first 768 simulated conditions gave 111 earlier, no later and no added stalls at 40 ms. The 1,728 changed conditions gave 225 earlier and no later. Existing stalls totaled 3.08 and 22.28 seconds respectively across the grids. The 20 ms setting had one late branch on the first grid and was rejected.
* With the [actual order of tick availability](../../phase4/shadow.py) on three traces, eight offsets and three simulated service profiles, 15 of 72 cases gained time, none lost time, and there were no late branches or stalls. These are dummy audio replays. They establish a scheduling counterexample and a prediction for the H100.
* Test on two separate H100 grids before drawing a conclusion. Repeat the original 24 timings, then shift each by two ticks for 24 new ones. Include the eight interruptions. Compare the same speech and cancellation criteria and count individual regressions, including any increase over 40 ms in cancelled motion.

## Experiment 4. Give the last picture its own deadline

The old [two-sided readout](../../phase3/notes/continuity.md) can only replace a picture while the whole packet is still mutable. It succeeded at 15 of 71 speech joins. The [split receiver](../../phase4/separate.py) sends the full PCM and first eight frames immediately. It always has the last eight pictures encoded. It can change those **unsent pictures only** if it has a four-tick receiver reserve, the matching continuation is ready, and the recompressed correction finishes within 310 ms. Otherwise it sends the original. With punctual receipts the first deferred frame is needed about 480 ms from sending the head. Record the actual margin. Decoder context and speech samples are immutable. These edits can depend on the following packet in the same already available reply. Do not use this path as evidence of strict visual causality.

Compare the old regular path (`carry7`), a split that always sends the original (`chunks7`), the whole-packet opportunity (`stitch7`) and a split with optional replacement (`split7`). Require the split control to retain all encoded bytes on matched timelines. Compare all shared speech transitions after H.264 decoding with the same 24-of-25 display cadence. Include failures to replace. Measure luma step at the join, 8 ticks earlier and 6 ticks later, the worst step in a ±9 tick neighbourhood, face crop and average motion. Require a lower median join and no median step or peak increase above 5% at the other locations. Allow up to 5% additional bytes. Require exact uninterrupted PCM, timely deferred frames, no stalls, no post-mute audio, no new late speech, no worse interruption hold, and no increase in p95 first sound. The sink is a local VM with ordered delivery. It cannot establish the reliability of a real transport with loss or jitter.

**Measured on the local sink.** All 71 speech joins per method had the same positions. Both split policies retained at least 158 ms before the deferred picture was due. Splitting without changing a picture kept 24/24 complete streams byte identical but had one 6.46 ms gap on the VM. PCM matched on all 96 normal turns. All four first-sound times matched exactly at every start (3,260 / 4,020 ms median / p95 per arm). The 32 cuts muted correctly, but the worst old movement still lasted about 700 ms.

| Treatment | Adjustments / 71 | Join | 8 ticks before | Local peak | Brightness step | Face step | Total video bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary and split control | 0 | 0.792 | 0.808 | 1.501 | 0.130 | 1.869 | 16,855,750 |
| Whole-packet correction | 17 | 0.727 | 0.793 | 1.465 | 0.127 | 1.801 | 17,014,256 |
| Late correction | 41 | 1.581 | 1.690 | 1.808 | 0.185 | 2.330 | 18,248,813 |

These are medians of the decoded transitions including fallbacks. The extra time made 24 more changes possible, but the changed encode cannot rely on an abandoned prediction history. The late path increased bytes 8.3% and made the join and split worse. Reject it. The same delivered frames and changed prediction groups are examined separately in experiment 52. [Delivery times](../../evidence/phase4/lane_turns.csv) · [Joins](../../evidence/phase4/lane_edges.csv)

## Experiment 13. What constrains the first uninterrupted reply?

[ShowNow](https://arxiv.org/html/2611.34693v1) and [FastFrames](https://arxiv.org/html/2611.23226v1) motivate evaluating the streaming service at playback time. [AURA](https://arxiv.org/html/2611.26540v1) studies a trained streaming avatar. The question here is narrower. How much would a smaller block or fewer future samples buy with our current arrivals and measured service times?

**Method.** Recover the [arrival of each of 308 ticks](../../evidence/phase4/availability.csv) from the three voice events. Require the assembled waveform to match all eight original replays per recording. For each candidate and position on the native timeline, assume no outstanding listening work, a single serial GPU, a fixed cost per packet from the [actual 32, 16 or 8 tick runs](../../evidence/phase4/service.csv) and a constant transport allowance. A final partial packet can be padded when the last real audio arrives. The [offline search](../../phase4/frontier.py) knows every arrival in advance. For each packet we compute the later of the previous completion and the necessary input arrival, then add service time. For uninterrupted playout, every packet must be ready by its presentation time. Subtract its media offset from its completion time and take the maximum over the **whole reply**. Also require a feasible boundary after the 25-tick opening. A quiet prefix of up to eight ticks can move the speech inside the next 16-tick packet. No word is removed.

**Illustrative sensitivity.** Use each position's p95 service time as a constant and add 160 ms delivery. The table gives medians across the same 24 placements, in milliseconds from the marked question end to first non-silent sound. The first two columns ignore the boundary grid. The final column is the mean of paired shifts relative to the 16+7 control on the grid. None of these is a p95 conversation latency or a phone result.

| Schedule | First alone | Uninterrupted | With grid | Earlier by |
| --- | ---: | ---: | ---: | ---: |
| 16 ticks, 7 future | 2,522 | 2,693 | 3,100 | 0 |
| First 8, resume 16 at the next half | 2,235 | 2,693 | 2,960 | 107 |
| Skip future audio on the first half only | 2,222 | 2,693 | 2,960 | 107 |
| 16+7 with quiet prefix | 2,502 | 2,673 | 2,800 | 200 |
| 16+3 with quiet prefix | 2,342 | 2,532 | 2,700 | 328 |
| 16+0 with quiet prefix | 2,222 | 2,412 | 2,620 | 437 |
| 8+7 throughout, quarter boundaries | 2,214 | 2,373 | 2,540 | 467 |

**Why the first packet overstates the benefit.** A subsequent packet constrained 20/24 chosen split schedules. Only 4/24 placements actually started sooner. Keeping eight-tick generation throughout helped all 24 in this model but median total busy time rose from 1,931 to 3,252 ms, and the earlier motion test failed. Moving from seven to three future ticks throughout with the same quiet-prefix allowance saved **128–165 ms on average** across the six service and delivery assumptions. This estimate holds the renderer cost fixed. It motivates testing whether the audio features survive the shorter context. [All 72 sensitivities](../../evidence/phase4/frontier.csv)

### If the whole GPU path cost a hundredth as much

[Hold every recorded audio arrival fixed](../../evidence/phase4/availability.csv). Recompute the admissible start time for **every** possible cut with the same input and 0%, 1%, 10%, 50% and 100% of the service time. Check that reducing service cannot make the best legal time worse for any paired placement. The unlimited case removes renderer work, including all subsequent packets. It still respects waiting for audio and the 160 ms delivery assumption below. The values come from a schedule with foresight. They are deliberately optimistic. The analysis varies service time on three recordings. We did not observe these speedups on a device.

| Fraction of measured p95 service | Median sound (ms) | Earlier starts out of 24 | Median first answer word bracket (ms), 16 placements |
| --- | ---: | ---: | ---: |
| 100% | 3,100 | 0 | 3,580–3,700 |
| 50% | 2,940 | 6 | 3,420–3,540 |
| 10% | 2,940 | 7 | 3,420–3,540 |
| 1% | 2,860 | 9 | 3,340–3,460 |
| 0% | 2,860 | 9 | 3,340–3,460 |

This is the 16+7 control. The word intervals reuse the two marked recordings checked against the intact `joint7` replay. They omit search because only the acknowledgement was available. At 1%, a later packet still determines the smooth start in 16/24 chosen schedules. The 24 grid outcomes match zero render cost, although their continuous bounds differ. With the spare quiet prefix, the median moves from 2,800 to 2,620 ms. [Across six service and transit assumptions](../../evidence/phase4/acceleration.csv), the mean saving for the 16+7 control ranges from 187 to 293 ms. A render-time ratio alone cannot predict user response time.

## Experiment 37. Why did a faster reply leave more movement after mute?

[Matched source events](../../phase4/waiting.py) isolate a cost of the mixed listening and speaking packet. The second guard (`choose40`) improved 10/48 turns. Three moved by 320 ms, three by 360 and four by 440. The other 38 tied. Median paired improvement was zero, mean 79 ms, and the two marginal medians were 3,260 and 3,120 ms. The mean gains for arithmetic, explanation and retrieval were 100, 70 and 67.5 ms. This is the replay's first sound, which can be a retrieval acknowledgment. The handset is outside the test.

The recording muted correctly, yet two of the eight cuts left **an extra packet** in flight. At 347 ms into speech, the original had issued one full packet. With eight quiet ticks at the front, the first packet held 320 ms of speech and the next packet had already left. The old movement left at mute increased from 212 to 532 ms. At a 1,015 ms cut, the analogous seven-tick offset increased it from about 185 to 545 ms. Issuing one extra packet adds 640 ms less the original silent prefix. This matches both regressions. Reject the mixed packet as a general solution.

### Move a listening boundary and leave speech intact

[Split](../../phase4/rebase.py) one still-revocable silent interval at tick 8 or 24 of a silent block. Retain the original quiet ending as a fallback. [Construct](../../phase4/rebase_state.py) the decoder context and visual and audio history for this earlier tick. A new speaking block starts there only after receiving the ordinary 16 + 7 ticks. It must keep all 16 ticks of speech. The first and all later speech packets use the same length and A/V timing. The interior is a cut in an all-silence continuation. This experiment does not demonstrate the ability to undo an arbitrary talking pose.

Before inspecting H100 outcomes, require exact continuation replay after another state writer, unchanged original branch, exact delivered PCM, zero speech deadline misses, gaps, overlaps or added silence, positive mean savings, no slower case median or overall p95, and at most one tick of extra motion per cut. Save all encoded pictures and [check](../../phase4/clock_score.py) the decoded join on the changed turns as well as all turns. Use a 10% relative allowance plus floors of 0.05 pixel for head and shoulder movement, 0.10 luma level for change and 0.05 for flicker, at median and p95. Require at least 90% of control median head and torso motion after the join and mouth range. The small subset p95 is a warning about outliers. Track peak opening and individual differences. A technically smooth cut cannot establish preference or correct visemes.

[Simulation](../../phase4/simulate.py) gave the first rule 125/288 earlier starts on saved arrivals but a 120 ms compute spike caused deadline failures. Require stable receive reports and 700 ms of reserve or last idle cost plus 340 ms, whichever is larger. While speech is arriving require at least 1.50 s from the first audio arrival to the proposed slot. The revised rule advanced 87/288 recorded placements and 349/2,496 synthetic ones. A further 1,728 challenges at 15, 70 and 110 ms transport with different render and packet times advanced 261. Each gain was 320 ms. No extra deadline misses, delay or stalls were observed in these three simulated panels. One scheduler replays the same few recordings to test the thresholds.

### What changed on the H100

All 16 model forks survived the repeated branch and original-history checks. The only eager dispatches were the two expected startup calls per clip. Earlier probes wrongly expected zero and then counted a 25-tick startup with the 32-tick operation it precedes. Fix the bookkeeping without accepting an uncaptured steady-state call.

Across **48 matched replays** (three recordings, 16 arrivals apiece), the original renderer and `shiftD` had median VM first sound at 3,260 and 3,100 ms. Their p95 values were 4,152 and 3,940 ms. Thirteen turns gained 320 ms, one gained 640 ms and 34 tied. The median paired gain was **zero**, mean 100 ms. The marked interval for the first meaningful arithmetic answer moved from 3,380–3,500 to 3,260–3,380 ms at the median. The explanation moved from 4,100–4,220 to 3,980–4,100 ms. Search has no such label. These phases are not 48 different questions.

No late sound, gaps or lost samples on the ordinary replies. Across eight cuts the largest increase in old motion was under 2 ms. One interruption still had a 29.5 ms gap. Old motion still reached 699.6 ms even when cancellation muted all old sound. No phone was in this replay. [Turns](../../evidence/phase4/shift_turns.csv) · [Interruptions](../../evidence/phase4/shift_cuts.csv)

**Reject this version on the decoded video.** On the 14 changed turns the median absolute change in luma between the last listening and first response pictures went from 0.326 to 1.653 levels. The torso and mean-light limits also failed on those joins. Median mouth excursion went from 0.251 to 0.254. A changed packet position can change the encoded stream even if the new model motion is continuous. [Onsets](../../evidence/phase4/origin_motion.csv)

## Experiment 49. Why does the playback loop occasionally stop?

Across the 892 completed normal replays with both counters at the time of this investigation, 107 recorded a cyclic garbage collection lasting at least 100 ms. Of those, 106 had a playback polling interval that long. Of the remaining 785 only one did. Three of the 107 and one of the 785 had a local delivery gap (range 2.46–40.83 ms). This association is useful for locating stalls. A delayed 10 ms control-loop poll is different from a gap in queued audio and neither measures phone playback. The sample pools different renderers and repeated recordings. [Frozen sample](../../evidence/phase4/heap_history.csv)

[CPython](https://docs.python.org/3.11/library/gc.html#gc.freeze) can put currently tracked objects into a permanent generation outside the normal cycle detector. The [vLLM utility](https://docs.vllm.ai/en/stable/api/vllm/utils/gc_utils/) also isolates heap operations during expensive inference setup. Here the [test](../../phase4/heap_trial.py) keeps automatic collection active and only operates inside an isolated research process. It never changes the demo. Compare like-for-like full collections between 24 paired turns and eight paired interruptions. During this stress test, collect and optionally freeze outside each measurement, run a full scan 250 ms after first local sound or 25 ms before the planned cut, check an unreachable cycle created after startup and restore the original policy in a finally block. Count absolute delays in handling the cut separately from time to mute after dispatch. Do not charge lost scheduling time to the model.

Also run two 24-turn processes, one ordinary and one frozen once immediately after graph preparation, without requesting collections during calls. Use the identical receipt capture, PCM bank, portrait, phases, model, scheduling and codec in both. Report forced and natural cases separately. Check exact samples, gaps and deadlines even in failures. A test for stationary allocation excludes cycles from reclamation and can leak references in an arbitrary shared service. Deployment would require an isolated worker lifecycle, no user sessions at freeze time and a longer host memory test.

**Result.** Pair every phase with the same source and cut. With an explicit full collection, the [scan itself](../../evidence/phase4/heap_forced.csv) took 158.0 ms at the median ordinarily and 0.60 ms after isolating the long-lived objects. All 24 ordinary trials recorded a poll gap of 100 ms or more, versus none under the change. The p95 of the longest polling interval fell from 174.5 to 13.8 ms. In the [ordinary pair of processes](../../evidence/phase4/heap_ambient.csv), counts were 3 versus 0 and p95 fell from 152.3 to 14.2 ms. Median and p95 first sound were unchanged at 3,260 and 4,020 ms in each arm. All 96 ordinary and stressed replies delivered exact PCM with no gaps or late branches. Peak GPU allocation was unchanged.

For [eight forced cuts](../../evidence/phase4/heap_cuts.csv), median dispatch error fell from 122.77 to 0.62 ms. The largest hold fell from 165.0 to 29.4 ms. The p50 and maximum time from the **scheduled** interruption to the end of already sent speech video remained 502.5 and 700 ms in both arms. All eight pairs ended that motion on the same tick. Looking only at time from dispatch would make the faster worker look worse by 122 ms because it noticed the cut earlier. The controlled experiment supports a cause of control-loop stalls. It cannot explain the ordinary 3.26-second reply time. Leave the process-wide setting off in shared workers.

## Experiment 52. What changes when the faster pieces run together?

On [one offline worker](../../phase4/stacked.py) pair joint7 with a decoder using contiguous convolution inputs, a reusable readback buffer and lazy midpoint copies. Of 204 checkpoint opportunities in normal playback, 67 expired without a copy and 137 required materialization before overwrite. One uninterrupted branch per window is an optimistic memory model.

Across 24 paired [paced turns](../../evidence/phase4/stacked_turns.csv), renderer work fell on 21, by a paired median 134 ms (4.05%). Peak allocation fell from 54.35 to 51.62 GiB. First speaking render medians were 185.28 and 171.75 ms. First sound was unchanged at 3,260 / 4,156 ms median / p95. Twenty-two pairs tied, one search turn gained 640 ms and one lost 640 ms. All 48 delivered exact audio without gaps. Among eight interruptions per arm, two per arm held old frames across a gap. Worst hold fell from 171.42 ms to 18.75 ms, while old motion still reached about 700 ms. Neither path leaked cancelled audio into the local sink.

Coded pictures matched through the entire turn in 21/24 cases. Two search turns changed schedules. The math turn at phase zero had the same packet starts and three different compressed payloads, beginning with speech at tick 169. Do not assume a changed decoded image means a change inside the denoiser. [Retry one speculative encode](../../phase4/coded_test.py) at the disputed packet after a new replay, then compare every packet hash of both possible versions with the archived streams. This is a retrospective reproduction check, separate from new runs where the same opportunity may not recur.

**Counterfactual result.** All six replays that spoke at tick 169 reproduced the same raw pictures across the two renderers. For each, compressing those pictures without a speculative retry reproduced the optimized stream's 13 packet hashes. Making the linear encoder consume the preceding state before retrying reproduced all 13 control hashes, with an independent keyframe on the first speech packet. Two more started at 185 so they did not target the discrepancy. This isolates a sufficient codec mechanism on that exact turn. The changed speech schedules in the other two pairs remain separate. [Checks](../../evidence/phase4/fork_recode.csv) · [Dispatch](../../evidence/phase4/stacked_paths.csv)

## Experiment 88. Spend two ticks of listening time

Instead of changing the latent history or speech packing, shorten one still-unpublished silent interval after hearing the first audio packet. Keep all 16 ticks in GPU state and send 14 to the encoder. Preserve the first and last motion samples, only omit interior positions, and map playback receipts back to the original timeline. Every active frame and all speech samples are retained at their original relative times. Compare fixed and lower-motion edits under the [same criteria](../../PHASE4_RUN.md). This is a sender-side experiment in the research player.

The [virtual scheduling check](../../phase4/idle_sim.py) uses actual sender decisions on a simulated clock. Use dummy samples released on all three recorded schedules, every phase, three service profiles and 0, 40 or 100 ms transport. Across 864 pairs, 501 first sounds advanced 80 ms, the rest tied, and no late branch, stall or exposure increased. Mean saving was 46.39 ms. The two possible edits have the same length and the virtual frames are blank, so there is no simulated difference between the fixed and motion-aware choices. This test cannot clear the decoded motion or hardware checks. [Timing evidence](../../evidence/phase4/idle_virtual.csv)

**Real paced test.** Only the unsent listening interval changed. The three arms delivered 144 ordinary responses with exact PCM, no insertions, overlap, gaps or late branches. The first four columns below are milliseconds from the question marker. Each arm uses the same 48 inputs. The paired counts compare against ordinary playback.

| Presentation | Mean | Median | p95 | Mean saved | Earlier / tied / later | Earlier marked content |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 3366.7 | 3260 | 4100 | 0 | 0 / 48 / 0 | 0/32 |
| Two fixed drops | 3335.0 | 3180 | 4072 | 31.7 | 26 / 21 / 1 | 18/32 |
| Low-change drops | 3323.3 | 3180 | 4020 | 43.3 | 26 / 22 / 0 | 18/32 |

Low-change removal advanced each improved trial by 80 ms. The first speaking block's model position and full RGB digest agreed with the ordinary arm on 48/48 normal and 8/8 cut trials. Search at phase 4 exposed a separate scheduling miss with fixed drops. It started at model tick 201 instead of 185, costing 560 ms net. There the fixed arm edited listening where both other arms were already speaking. Treat that comparison as unmatched for the pictured interval. Of the 31 accepted low-motion edits, five were on cuts. Fifteen additional attempts did not reach delivery. Renderer logs use original time. The ledger separately checks the shorter VM timeline against the omitted positions and every individual tagged speech send.

The median worst step in decoded luma across the union of edits rose from 0.624 to 0.689 (10.4%) in the frame and 1.496 to 1.599 (6.9%) in the face. The two p95 values stayed at 1.839 and 2.711. **Reject under the 5% rule.** All 24 cut tests were silent after mute. At the 347/1015 ms cuts, the held picture lasted an extra 83.7/38.0 ms in ordinary playback and 79.7/40.2 ms in low-change playback. At the 500 ms cut the receiver already held another whole 640 ms packet. Old motion continued for up to 699.3 ms with the low-change policy. [Mapping](../../evidence/phase4/idle_ledger.csv) · [Timings](../../evidence/phase4/idle_turns.csv) · [Cuts](../../evidence/phase4/idle_cuts.csv)

## Experiment 97. Will a shorter first packet leave enough time to continue?

Keep only the first 16-tick render eligible for a shorter lookahead. [Simulate](../../phase4/opening_sim.py) transport and render time with dummy audio, preserving the packet schedule from three archived replies. No model is involved. The question is whether waiting for the next 16+7 packet consumes the apparent saving.

**A fast start alone induced stalls.** On the ordinary grid, the minimum of 3 future ticks advanced 144/864 starts by 640 ms, none later, but prolonged gaps in 16 cases by up to 84.4 ms. Minimum 4 produced the same timing because of delivery boundaries. Minimum 0 advanced 357 starts but increased stalls in 94. The primary increased stalls in 66/288 disrupted trials, up to 135 ms more. All original PCM samples arrived exactly once in order. This leaves a continuation deadline problem even if a future model could animate the shorter window perfectly. These are simulated starts and gaps. [Timings](../../evidence/phase4/first_look.csv)

## Experiment 98. Can a continuation deadline save the short opening?

The second packet can start only after enough audio has arrived and after the first render finishes. [Guard the earlier decision](../../phase4/opening_sim.py) using only received times and a predeclared service budget.

**The forecast helped but failed the safety test.** Across 864 ordinary pairs the guard kept 72 advances (8.3%, 53.3 ms average saving, zero median) and eliminated the 16 extra stalls. All combined disruptions fell back to the unchanged scheduler because progress receipts had become sparse. The guard declined a risky edit. The stress run still failed. On three separate 288-pair checks the guard advanced 57 starts per condition. There were no slower starts or late replacements. A surprise 120 ms continuation delay still produced two longer gaps, up to 35 ms. Keep seven ticks. The opening and the following packet require a common delivery guarantee. [Paired test](../../evidence/phase4/first_guard.csv)

## Experiment 100. Can the receiver choose a safer edit after decoding?

The sender in experiment 88 estimated which frames looked similar before H.264 and the 24 FPS cap. The listener evaluated a different sequence. Try selecting from the final pictures using a [bounded search](../../phase4/decimate.py) during true silence. Keep the full compressed stream. This still requires control of the last publisher before transport.

**A safer skip was available less than half the time on the second seed.** The selector accepted 43/80 windows on the first recording set and 35/80 on the second. On eligible windows, median luma path length stayed above 98% for all three regions. Face p95 peak change went from 7.08 to 6.80 and 7.84 to 7.08. The p95 search took 1.01 and 0.98 ms after decoding. This retains image differences, which can include changes in exposure. It does not establish anatomical motion or an improvement in response time. The second panel missed the 40/80 coverage threshold. Stop before a paced integration. [Constrained selection](../../evidence/phase4/idle_selection.csv)

## Experiment 103. Can a fresh estimate of future motion rescue eight-tick generation?

[Rolling Diffusion](https://proceedings.mlr.press/v235/ruhe24a.html) advances a denoising window over time. Our inference-only test keeps the existing two noise levels. The [older quarter renderer](../../phase3/notes/compute.md#how-much-does-the-combined-exact-path-save) has a useful estimate for the first eight pictures but an outdated guess for the next ones. [Extend the middle attention queries](../../phase2/windows.py) through the remainder of the current block while committing only the next eight ticks. Future rows can help the current code and the symmetric decoder. Discard their projections and redraw the uncommitted ones on the next call. All arms see the same seven real ticks of right context. This buys 320 ms less input accumulation per packet but doubles the number of denoising calls per 32 ticks from four to eight. Measure cumulative cost separately from each deadline.

**The advance was real inside the model. The movement and speech checks failed.** All 12 [rollback checks](../../evidence/phase4/preview_restore.csv) agreed at the three possible positions. The largest saved state occupied 3.00 GiB. The two 8-tick variants returned the same initial eight pictures in all 32 paired starts. Each received 600 ms of sound per call, versus 920 ms for the 16-tick control. Compare 160 warmed blocks for each method.

| Metric | 16+7 | 8+7 cached estimate | 8+7 refreshed estimate |
| --- | ---: | ---: | ---: |
| Block median / p95, ms | 495.4 / 507.9 | 798.9 / 807.9 | 825.7 / 836.4 |
| Front p95 / max over all calls, ms | 318.7 / 427.2 | 296.1 / 346.3 | 291.5 / 295.4 |
| Deadline misses | 0 / 320 | 1 / 640 | 0 / 640 |
| Peak allocated GiB | 53.5 | 57.6 | 57.7 |
| Head / shoulder / active mouth relative to control | 1 / 1 / 1 | 1.015 / 1.083 / 1.033 | 0.944 / 0.891 / 0.975 |
| Relative brightness step / new join / old join | 1 / 1 / 1 | 1.227 / 1.023 / 0.871 | 0.986 / 0.837 / 0.816 |
| Technical score difference, native / enlarged | 0 / 0 | −0.696 / −0.235 | +0.131 / +0.267 |
| Sustained quiet openings, ms | 4,560 | 6,440 | 2,800 |
| Missed active samples | 8 | 13 | 11 |
| Mean absolute shift, ms | 27.5 | 33.75 | 26.25 |

The refreshed version fixed the brightness step and met every 320 ms deadline. Its shoulder ratio fell below 0.90. Normalized flow across eight ticks was **0.814** of control, down in 23 of 32 starts. All three additional active misses were at offset 20. It required 67% more render time per block than 16+7. This is not an observed 320 ms saving in a conversation. **Withhold the interactive trial.** [Speed](../../evidence/phase4/preview_speed.csv) · [Visual measures](../../evidence/phase4/preview_images.csv) · [Flow](../../evidence/phase4/preview_flow.csv) · [Words](../../evidence/phase4/preview_pauses.csv) · [Joins](../../evidence/phase4/preview_boundaries.csv)

## Experiment 111. Was the shorter packet also shortening the speaking cue?

The default onset cue lasts two committed packets. Four 8-tick decisions give it the same maximum duration as two 16-tick ones (1.28 seconds). Compare that [time control](../../phase4/prompt_length.py) with an earlier, grouped decision from the first 15 available ticks. Retain both controls from experiment 103.

**A longer speaking cue restored the total number of detected endings, at the cost of more visible mouth movement in pauses.** All 32 starts used the same noise. Each quarter lasted 320 ms. None of the measured quarters overran that budget in either new run.

| Decisions | Median / p95 per block, ms | Missed endings | Sustained opening | Shoulder ratio 40 / 320 ms |
| --- | ---: | ---: | ---: | ---: |
| Original 16 ticks | 495 / 508 | 8 | 4.56 s | 1.000 / 1.000 |
| Refresh at 8 ticks | 826 / 836 | 11 | 2.80 s | 0.891 / 0.814 |
| Refresh, double speaking duration | 831 / 839 | 8 | 7.08 s | 0.972 / 0.864 |
| Refresh, share the decision | 829 / 836 | 11 | 6.88 s | 0.941 / 0.825 |

Matching the count hid changes in *which* words were affected. At +20 the primary arm still missed four instead of one, with compensating gains at +13 and +29. At +4 alone, sustained opening rose from 1.84 to 3.64 seconds. Both new arms missed the longer shoulder displacement floor of 0.90 and increased quiet motion. Stop before a playback trial. [Prompt decisions](../../evidence/phase4/preview_cues.csv) · [Speech](../../evidence/phase4/preview_pauses.csv) · [Motion](../../evidence/phase4/preview_flow.csv) · [Cost](../../evidence/phase4/preview_speed.csv)

## Experiment 113. Which audio ticks could the eight-frame renderer afford?

An 8-frame render at the start of each 32-frame interval costs more than either middle render. That leaves some time in the middle to receive more real input. Use [the measured schedule](../../phase4/quarter_budget.py) on the exact voice arrivals from experiment 13. Hold the first and last limits fixed and offer two more ticks to each middle decision. Also check how strongly the result depends on adding four ticks at the first decision, then throughout. These are time allowances. Actual quality needs a separate GPU comparison.

**The budget fits the central comparison.** The respective p95 costs are 291.5, 208.0, 187.7 and 158.3 ms in 160 complete 32-tick intervals. The last quarter cannot use further input past tick 39. Keep the measured costs constant when extending the audio fed into the same encoder shape.

| Actual audio edge from the start of the block | Earliest first | Continuous | On the display grid | Earlier / later vs halves | Mean gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 23, 39 (halves) | 2,537 | 2,708 | 3,160 | 0 / 0 | 0 |
| 15, 23, 31, 39 (eight-tick control) | 2,201 | 2,361 | 2,540 | 24 / 0 | 507 |
| 15, 25, 33, 39 | 2,201 | 2,361 | 2,540 | 24 / 0 | 507 |
| 19, 23, 31, 39 | 2,201 | 2,520 | 2,720 | 21 / 0 | 360 |
| 19, 29, 37, 39 | 2,201 | 2,520 | 2,720 | 17 / 0 | 280 |
| 23, 23, 39, 39 | 2,201 | 2,681 | 2,860 | 14 / 0 | 213 |

Times in ms, medians on 24 schedules with p95 service plus 160 ms transport, except final column. The optimizer can enter a block partway through it. Each column optimizes a different objective. The earliest number alone ignores stalls. Extra middle context matches the eight-tick control on all 24 grid times with 0 or 160 ms transport. At 240 ms it costs one slot (320 ms) on one of 24 trials, with either median or p95 service. Median busy time increases from 2,049 to 3,184 ms at the primary setting. These [optimistic schedules](../../evidence/phase4/quarter_limits.csv) exclude contention, listening backlog and interruptions. Do not subtract their gains from paced replay measurements.

## Experiment 114. Does the extra audio in the middle restore motion?

At the beginning of each eight-tick render, change only the [number of received ticks](../../phase4/quarter_input.py). For example the middle-only treatment sees 15, 25, 33 and 39 ticks by the first, second, third and last decisions. Playback always advances by eight ticks. The previous decision's provisional frames and noise never enter the delivered stream.

**The first decision mattered more than the middle ones.** Only `startMore` cleared the initial screen. We kept all arms in the [motion](../../evidence/phase4/preview_flow.csv), [word](../../evidence/phase4/preview_pauses.csv) and [elapsed time](../../evidence/phase4/preview_speed.csv) tables. Each row has 32 starts × 5 blocks. None of these 3,200 short packets or 320 control packets ran late.

| Received ticks | Median / p95 per block, ms | Missed endings | Sustained open, s | Shoulder at 40 / 320 ms | Optimistic mean gain, ms |
| --- | --- | --- | --- | --- | --- |
| 23, 39 (16-tick control) | 495 / 508 | 8 | 4.56 | 1 / 1 | 0 |
| 15, 23, 31, 39 | 826 / 836 | 11 | 2.80 | 0.891 / 0.814 | 507 |
| 15, 25, 33, 39 | 829 / 836 | 13 | 4.00 | 0.877 / 0.857 | 507 |
| **19, 23, 31, 39** | **827 / 832** | **8** | **3.40** | **0.942 / 0.911** | **347** |
| 19, 29, 37, 39 | 828 / 834 | 11 | 3.60 | 0.946 / 0.961 | 267 |
| 23, 23, 39, 39 | 828 / 835 | 10 | 2.52 | 0.997 / 0.986 | 213 |

The selected schedule gives up 160 ms of the theoretical early start to recover motion and word endings. Its first packet uses 760 ms instead of 920 ms of audio. It used about 67% more active compute over 32 ticks. At the measured p95 costs and 160 ms transit assumption the [playout calculation](../../phase4/quarter_budget.py) advances 21 of 24 cases with three ties and no later start. This calculation can plan with knowledge of the future. It cannot demonstrate a change in caller experience. The primary intervention (middle decisions only) failed. Carry the alternative into a fixed replication before interpreting its apparent advantage.

## Experiment 118. Do we have spare audio at the current dispatch time?

The gap between encoding and handoff is sometimes large. Does it already put more of the reply at the worker's disposal? Use [the saved arrivals](../../phase4/receipts.py) and align the requests for each candidate first half in [the playback audit](../../phase4/slack.py). Only count starts with more than 23 ticks of actual reply remaining. No layer is allowed to wait for new audio in the immediate comparison.

**Typically zero more ticks.** We matched the 160 speech packets in each replay against the actual packet lengths, send times, epochs and complete PCM hashes. Of the possible first halves, 62 still had enough response ahead to use extra sound. In the original 24 turns and again in the 24 earlier `pack` controls, only 27 of those requests could have used any extra sound at nominal arrival times. The median was zero, the mean 0.53 ticks and the maximum two. Shifting requests 20 ms later did not change the count. Moving them 20 ms earlier took it to zero. These are estimates from the recorded schedule. An arrival timestamp need not equal the time the renderer can read a byte.

Even granting the worker the future gap between finished encoding and send, and leaving 160 ms unused, only 37/62 and 36/62 requests could access four more ticks. Eighteen and seventeen could access eight. **None could have used the complete 16-tick tail** in experiment 105. This upper estimate holds encode cost and downstream timing fixed. The scheduler has no such future information. Waiting for sound may also delay a competing request or a cancellation. [Dispatch and remaining speech](../../evidence/phase4/input_slack.csv) · [Recorded arrivals](../../evidence/phase4/availability.csv)

## Experiment 121. Do we keep the same speech and motion on new starts?

The only successful input schedule in experiment 114 was a secondary option. On that panel the total ending count hid two extra misses across offsets 4 and 20 and two fewer at 29. Retest with the matched second seed and [new starts](../../phase4/quarter_input.py). At +2 the available data covers four full blocks. At +10, +19 and +30 it covers five, for 152 blocks over eight inputs, without padding. Use the original `joint` control from experiment 87. At each checkpoint restoration, derive how much audio is needed from the committed prefix. Reading 19 ticks at the beginning of a block and 15 elsewhere advances the right edge to 19, 23, 31 and 39.

**Rollback passed. The speech result did not repeat.** In [16 of 16 restorations](../../evidence/phase4/recheck_restore.csv), the next output agreed with an independent continuation after overwriting scratch. The next request correctly read 15 ticks after ticks 8, 16 and 24 and 19 at the next block. Checkpoint sizes rose from 2,182 to 3,070 MiB within a block and fell to 3.4 MiB on completing it.

| Matched starts, n = 32 | Commit 16 | Commit 8 with a longer first read |
| --- | ---: | ---: |
| Initial audio required | 920 ms | 760 ms |
| Median / p95 render per 32 ticks | 492 / 505 ms | 821 / 828 ms |
| p95 first packet | 320 ms | 285 ms |
| Late packets | 0 / 304 | 0 / 608 |
| Peak allocated memory | 53.46 GiB | 57.71 GiB |
| Normalized shoulder displacement at 40 / 320 ms | 100 / 100% | 99.1 / 93.4% |
| Pooled sustained open time in pauses | 6.12 s | 5.24 s |
| Missed active samples just before the pause | 5 / 138 | 9 / 138 |
| Mean absolute lag | 21.25 ms | 23.75 ms |

We held the reference labels fixed to the 138 active samples displayed in the final 400 ms before pauses. All five control misses remained. The four additional misses were on recording 3, portrait 02 at offsets +2, +19 and +30, with two on the last. These are four sample changes on one source pair. They do not establish four missing words or a population error rate.

**Sensitivity check after the failure.** Vary only the cutoff on the generated aperture, leaving the reference unchanged. At 0.050, 0.065, 0.080 (primary), 0.095 and 0.110 the counts were 2→7, 3→7, 5→9, 10→16 and 13→20. The sign holds across the range. The [generated-aperture check](../../evidence/phase4/recheck_ending.csv) is separate from the pause table, where the threshold varies only for the quiet interval. Neither changes the primary decision.

With measured p95 service and the same assumed 160 ms transit, the [optimistic calculation](../../phase4/quarter_budget.py) advanced 22/24 starts, tied two and delayed none, for a mean estimated gain of 387 ms. It has knowledge of future audio arrivals. We rejected this variant at the speech screen before a paced conversation test, as specified in [decision 46](../../PHASE4_RUN.md). **There is no measured 387 ms improvement in a call.** Keep the 16-tick renderer as control.

[Speech](../../evidence/phase4/recheck_pauses.csv) · [Timing](../../evidence/phase4/recheck_speed.csv) · [Movement](../../evidence/phase4/recheck_flow.csv) · [Joining the packets](../../evidence/phase4/recheck_boundaries.csv) · [Visual and alignment measures](../../evidence/phase4/recheck_images.csv)
