# Phase 4.5 · Where do the visible failures start?

**Keep the current four-step split renderer at 512 × 384.** The strongest new lead is the previous block’s visual state. Exchanging that state moved a color artifact between continuations in three matched tests. It also shifted the subject’s head abruptly. Treat the swaps as diagnostics. No weights, live worker, playback settings or deployment were changed.

[Predefined checks](REMAINING.md) · [Exploratory controls](FOLLOW_EXTRA.md) · [Evidence tables](../evidence/phase45/follow/) · [Earlier results](../evidence/phase45/results.md)

This study used one H100, BF16, four steps, 25 source ticks/s and a 24 fps display cap. Each split packet uses 16 ticks and seven ticks of lookahead. The whole-block control processes 32 ticks. Frame counts and repeated offsets describe the tests. Only the named portraits and recordings contribute independent examples. No new training data was used.

## Decisions at a glance

| Question | Evidence | Decision |
| --- | --- | --- |
| A · Can we play the answer eight ticks earlier? | 11 of 96 normal starts could benefit in simulation. Median saving was zero. | Reject this scheduling change. |
| B · Does a future word cause the silent mouth to move? | All 32 prefixes matched. Mouth reopenings and the selected low-eyelid case also occurred with whole blocks. | Prioritize recent visual history on 08. Preserve natural closures and blinks. |
| C · Can we remove a color error by replacing recent history? | The spatial component transferred a green artifact in three tests, with head jumps as large as 28.95 px. | Supported as a propagation mechanism on these cuts. Reject wholesale swaps. |
| C · Why does brightness vary? | Every tested portrait had its largest typical change at the 32-frame boundary. Some brightened and others darkened. | Trace that boundary. Long-term darkening and blackouts remain open. |
| D · Can we increase resolution? | At 1.28 s trimmed 512 retained 100.0% of shoulder displacement. Trimmed 640 retained 87.2% relative to trimmed 512. | Stay at 512. The 640 path missed the movement target. |
| E · Which looks more natural? | Five private review packs are ready. No independent votes. | Pending independent review. |
| F · Run the new switch at real speed? | A failed and the eight-tick state is unverified in this worker. | Skipped by design. No phone result. |

## A and F · Stop the earlier-switch proposal

**Rejected for the current worker.** I reconstructed the [108 local clocks](../evidence/phase45/follow/local_clock.csv) and verified the [simulated controls](../evidence/phase45/follow/offsets.csv) against the original sender. The 24 baseline starts reused three recordings at eight offsets each. From the recorded end marker to the first local sound, the median was **3.42 s** and p95 was **4.26 s**. For the eight arithmetic turns, the median first substantive word was between **3.50 and 3.62 s**, with p95 bounded by 3.764 and 3.884 s. Neither the direct answer nor search has first-word annotations. No microphone uplink, native bridge or phone playback was measured.

| Local stage | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| Provider to initial audio | 1,344 | 2,120 |
| Audio accumulation | 801 | 803 |
| Render slot | 0.09 | 414 |
| Rendering | 376 | 520 |
| Other preparation | 28 | 32 |
| Hold after encoding | 409 | 535 |
| Queue | 154 | 158 |
| Leading silence | 80 | 100 |

Each turn reconciles before aggregation. Adding independent medians or p95s would give a different total. The largest recurring delays were the provider and accumulation. Slot wait had a large tail.

| Recording | First local sound median / p95 | Provider median | Audio collection median | Render median |
| --- | ---: | ---: | ---: | ---: |
| Direct | 3.280 / 3.544 s | 1,290 ms | 800 ms | 376 ms |
| Arithmetic | 3.240 / 3.504 s | 1,344 ms | 801 ms | 375 ms |
| Retrieval | 4.100 / 4.364 s | 2,119 ms | 802 ms | 376 ms |

Each row reuses one recording. The retrieval trace takes longer before speech reaches the worker. It does not measure the average cost of search. The arithmetic answer also demonstrates why a greeting or acknowledgement cannot stand in for the first useful word.

In the [earlier slot simulation](../evidence/phase45/follow/slots.csv), a hypothetical checkpoint eight ticks earlier could save 320 ms in **11 of 96** normal starts (4 direct, 3 arithmetic, 4 search). At zero additional cost 18 were already committed, 20 lacked headroom and 47 hit the idle safety reserve. There were 85 ties and no slower starts. The paired median was **0 ms** and the mean was 36.7 ms. Adding 80 ms to the first replacement render left the outcome counts unchanged. These are assumptions, not measurements of checkpoint overhead.

There were 512 distinct control cases, each compared at both assumed costs. The 416 stress cases per cost include 260 starts with an existing stall. Neither version added stalls, missed deadlines or extra over-budget packets against the corresponding controls. These runs cannot establish that a real worker can restore a clean eight-tick state. The present path restores 16 ticks. With no verified eight-tick path and no median gain, the predeclared rule **skipped F**. There is no new measured conversation speedup.

An [earlier eight-tick worker](../phase3/notes/compute.md#can-eight-tick-windows-use-the-same-saved-checkpoint) did restore 12/12 branches in its own test. That worker saved checkpoints while generating eight ticks at a time. The [current four-step path](baseline.py) performs 16-tick requests and saves a different prefix. It has no verified eight-tick state corresponding to the first eight frames of the already committed 16. The old worker’s `qDraft` test also lost mouth movement and produced more quiet openings. Neither those restoration tests nor the hypothetical availability assumed in A pass the present gate.

A second caution comes from the [earlier physical replay](LEAD.md). Its `slot7` median across turns was 3.26 s versus 3.42 s for `base7`. Matched by the same recording and arrival offset, 18 starts tied, five improved and one became 68 ms slower with a 68 ms gap. The **median paired change was zero**. Similarly, on the shorter 12-turn set, `flow0` saved 640 ms on two starts and tied on ten. A lower median in a separate column does not imply a typical matched caller benefits.

## B · The silent mouth has more than one explanation

**Future input was isolated at the tested boundary.** The 64 continuations cross four portraits, four seeds, two histories and two futures. In all [32 matched forks](../evidence/phase45/follow/prefix.csv), the first request had 23 silent ticks. Its first 16 pictures and complete midpoint state, including the retained attention and generator state, matched exactly. Identical replays agreed and later frames differed. The table also contains four separate harness checks on 02 and 07. A word starts at tick 32 in one future. The second packet can legitimately use the seven-tick lookahead. No general claim about all future context follows.

The mouth measure is mean absolute lip-gap change over eight ticks (320 ms), in percentage points of mouth width. The first two columns use the first 1.28 s of a quiet continuation. The last two use the full 3.84 s after a quiet history. Each cell is a median over four seeds in the original view.

| Portrait | After quiet | After speaking | Split, all quiet | Whole, all quiet |
| --- | ---: | ---: | ---: | ---: |
| 05 | 0.046 | 2.150 | 0.051 | 0.055 |
| 06 | 0.166 | 2.866 | 0.128 | 0.145 |
| 08 | 5.918 | 1.948 | 6.179 | 6.230 |
| 10 | 0.856 | 2.443 | 0.945 | 0.902 |

* On 05 and 06, all four seeds in both orientations showed more initial movement after speaking. Closing motion accounted for 98.7% and 97.5% of their absolute change in the original view. Penalizing all early movement would penalize a necessary mouth closure.
* On 08, the mouth reopened **3, 2, 0 and 3 times** over the four silent seeds in both whole and split rendering, in both landmark orientations. One reopening requires at least four frames at or below 8% of mouth width followed by four above. The [frame notes](../evidence/phase45/follow/reopenings.csv) include two smiles. On 06, one later event was visible. The four orientation-specific 10 candidates showed no clear opening in the inspected frames.
* After the spoken history, 15/16 original and 14/16 reflected clips reached four consecutive low-gap samples within 1.28 s. Median times to the beginning of that span were 140 and 120 ms, including censored clips at the upper end. This tests closure after a forced ending. A low threshold does not establish a natural expression.
* The first-word window (ticks 34–41) had a larger average lip gap than silence in **32/32** pairs in each orientation. Median gains were 19.70 and 17.71 points. The response is visible. Articulation accuracy and sync still require separate checks.

[Paired measurements](../evidence/phase45/follow/fork_pairs.csv) · [All clip summaries](../evidence/phase45/follow/tracks.csv) · [Shoulder checks](../evidence/phase45/follow/fork_body.csv)

All 16 all-quiet body pairs passed the 95% coverage check. One other continuation, 08 seed 493103 with a speech history and a word, failed shoulder coverage in both clocks. It remains in the table with coverage. Matching head displacement is insufficient to establish perceived naturalness.

### Eyelids

The [review notes](../evidence/phase45/follow/eyelids.csv) use a fixed per-portrait reference in each orientation. The candidate threshold is a bilateral mean below 65% of reference for at least 400 ms. Orientation overlap occurred in 11/13 archived and 25/34 newly merged spans. Sixteen new spans touch a cut. The images include ordinary blinks, down-gaze behind glasses, asymmetric reopening, smiles and closed-lid texture artifacts. These are unblinded diagnostic notes on selected crops. A count of all low-lid frames cannot support a claim about defective eyes.

A repeatable case is portrait **10**, seed **870983**, following silence. The original and reflected measurements stayed below the threshold from tick 4 through 18 inclusive (600 ms). Whole silence, split silence and split with a later word all show that interval. In the inspection reel the eyelids close, briefly show uneven texture and reopen. Select *Whole vs split in silence* and *Eyelid opening* around 0.40 s. The same visible issue on the whole path means splitting is unnecessary for this occurrence. It does not mean every prolonged blink is defective.

For 10, the interaction between the previous visual block and the next random draw accounted for 59.6% of variation in the **fraction of low-lid frames** (58.0% reflected) in the exploratory grid below. Changing recent history alone accounted for 5.5% (11.9% reflected). These numbers cover all low samples, including normal blinks. The strong mouth effect on 08 is insufficient evidence that a mouth fix would also repair the eyes.

### Which part of the history affects a silent mouth?

On 08, crossing the four retained histories with four future draws assigned **71.4%** of the observed variation in idle mouth motion to retained history (74.4% reflected). That [first grid](../evidence/phase45/follow/variation.csv) kept both visual codes together. In a second test we varied the opening reference code, the latest visual block and the future random draw independently within each portrait. This yielded [256 silent continuations](../evidence/phase45/follow/sources.csv), each 3.84 seconds long. All 64 controls with matched opening and recent history reproduced the first grid's pictures and ending states exactly.

The [variance breakdown](../evidence/phase45/follow/source_effects.csv) describes this exact four-by-four-by-four grid. Motion is mean absolute change over 320 ms in points of mouth width. The last column gives a measurement check on the same images. Reflections do not add subjects. Percentages are rounded independently.

| Portrait | Mean motion | Opening | Recent | Next draw | Interactions | Recent, reflected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 05 | 0.3 | 18.5% | 6.1% | 2.8% | 72.5% | 6.4% |
| 06 | 0.9 | 8.3% | 13.2% | 19.8% | 58.7% | 12.6% |
| 08 | 5.3 | 3.5% | 59.2% | 13.0% | 24.3% | 60.7% |
| 10 | 1.1 | 0.4% | 61.5% | 1.5% | 36.5% | 35.7% |

On 08, comparing recent histories 493103 and 761887 after seeing the grid, the former produced more mouth motion in **16 of 16** matched opening/draw pairs in both orientations. Reopenings averaged 3.06 vs 0.50, with the same direction in 16 original and 14 reflected pairs. Head movement was higher in just nine pairs, low eyelids in four (three reflected). This separates the mouth signal from a simple increase in all movement. A fixed seed, a permanently closed mouth or a wholesale history swap would be poor remedies. The working hypothesis for this portrait is that recent visual history helps sustain idle motion. The test includes states that may never occur naturally. It does not establish a universal fix.

## C · The spatial pattern carries a color defect and the head pose

**Supported on three selected cuts in two portraits. Reject direct replacement.** A change to one retained visual block moved the green artifact into previously clean continuations. The effect survived removing the channel averages from the exchange. Replacing only the averages did not reproduce it. This is evidence for a propagation route. It does not explain how the first error arose or justify a blanket reset of attention history.

### Where the camera sees it

We verified 209 regular decoder blocks against the records, including extra frames around the cuts. There are 204 distinct blocks in the paired windows, with 6,528 matched source ticks per path. The regular split renderer triggered a full-frame or center green alarm in 29 of these blocks. The matching whole-block renderer triggered none. The shortened and regular decoders consumed identical latents. Their RGB hashes differed on all 209 comparisons, but **the raw full-frame and center decisions agreed tick for tick**. A local H.264 encode changed 04’s late center count from 612 to 639 ticks and 09’s full-frame count from 167 to 128. Compression can change the detected timing. Both artifacts exist before encoding. This says nothing about network delivery.

We reconstructed **349 missing blocks** against the old picture and state hashes. This gives the first 318 continuous split blocks for 04 and 235 for 09. Each trigger below requires more than 0.5 percentage points above the first 800 ticks’ maximum coverage in that region. The spatial grid uses one pixel in 16, with G ≥ 192 and G − R ≥ 96. Durations sum all positive ticks at 25 Hz.

| Portrait and region | First sampled green pixel | First regional trigger | Time over threshold | Unblinded check of earlier raw crops |
| --- | ---: | ---: | ---: | --- |
| 04 lower right | 4,469 | 4,816 | 12.80 s | A background item changes from beige to yellow-green between the samples at ticks 1,250 and 1,750. |
| 04 chair area | 8,949 | 8,960 | 40.44 s | Pale cyan is already visible beside the chair at 8,499. The center triggers at 9,269 and the full image at 9,716. |
| 09 left sleeve | 6,822 | 6,827 | 12.32 s | The sleeve edge has a pale tint by 6,372 and a clearer cyan rim at 6,622. The full image triggers at 6,893. |

These early crop observations are sparse bounds and the sleeve box is exploratory. The quantitative columns use every source tick. The original provisional 04 control at blocks 174–185 had 104 lower-right alarm ticks, so we also used first-cycle donors. In the 10 monitor check, the sampled green pixels at the archived JPEG peaks all lay in the monitor crop. The central box stayed clean. A full-frame green alarm alone would flag some legitimate content.

[Dense onset and durations](../evidence/phase45/follow/color_onset.csv) · [Matched paths](../evidence/phase45/follow/color_match.csv) · [RGB controls](../evidence/phase45/follow/color_verify.csv) · [Regional measurements](../evidence/phase45/follow/color_regions.csv) · [Monitor](../evidence/phase45/follow/monitor.csv)

### What crosses the boundary

Each trial keeps the same portrait, sound phase, decoder, random draws and opening reference, exchanging the previous block’s four visual codes only. Each code has 128 channels over 12 × 16 locations. Separate the mean of each channel from deviations across locations. Compute the two partial substitutions in FP32 before BF16 rounding. All nine repeated first-block checks for full exchanges matched. The table counts blocks that triggered anywhere on the full or center grid, out of 12 per continuation (15.36 seconds).

| Late ← early | Late restart | Replace all | Means only | Spatial pattern only | Reverse all | Reverse means | Reverse spatial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 · 290 ← 15 | 11 | 0 | 11 | 0 | 12 | 0 | 10 |
| 04 · 304 ← 4 | 8 | 0 | 12 | 0 | 12 | 0 | 12 |
| 09 · 216 ← 16 | 6 | 0 | 5 | 0 | 12 | 0 | 7 |

Early restarts and all early-to-early shams stayed clear. The original longer-lag 04 controls remain in the [43 trial rows](../evidence/phase45/follow/color_transfer.csv). In that table `first` is relative to the trial start. The dense onset table uses absolute ticks.

The spatial swap also changed head position immediately. In the same row order the first-frame jump grew from **1.79 to 28.95 px**, **3.42 to 10.53 px** and **0.77 to 6.54 px** at 512 × 384. Reflected tracking agreed on direction. Even a clean-to-clean full swap can jump. See [all transition measurements](../evidence/phase45/follow/transitions.csv). Do not ship a donor swap. A useful next test would change a small region of the recent state while protecting face position and comparing an equally sized control region. Keep lower-right, chair and sleeve events separate.

**Blackouts remain a separate problem.** For the earlier [07 block 107 test](AXIS.md), transferring spatial averages of the last *new noise code* caused dark events in six of six transfers. Its spatial deviations caused none. These [existing controls](../evidence/phase45/noise_axis.csv) use a different tensor and failure mode. This follow-up did not resolve the long split brightness failures on 01, 03 and 06.

### Distinguish color on the face from drift elsewhere

We followed two small cheek disks and a central region within the face outline. The first CPU reader counted extra cut-context records as duplicates and stopped. Restricting it to the actual 204 matched windows fixed the input. A strict 80% inner outline then rejected too many cheek disks. Allowing the outline to extend outside the frame recovered zero samples. Checking the same cheek disks against a 96% outline instead, with the central region still at 80%, preserved every previously valid value. All three [coverage checks](../evidence/phase45/follow/face_color.csv) are recorded. These are geometric probes. They can include shadows, expressions and some non-skin features.

* The final masks cover 6,455 / 6,528 common source ticks in the original orientation and 6,459 / 6,528 reflected. The weakest window is the provisional 04 control at 350 / 384. The two late windows cover 1,520 / 1,536 and 1,280 / 1,280. Missing samples are excluded across all three paths together.
* No matched cheek sample or central face region crossed the green threshold. No cheek average dropped below half its initial level. These results do **not** exclude subtler tint, changes at the face boundary, or other portraits.
* Comparing the late cheek luma with the **same point in the first 32-second audio loop**, 04 shifted by −9.34 levels in whole rendering, −9.16 in split and −9.15 with the short decoder. On 09 the corresponding medians were −5.76, −11.65 and −11.64. The median paired difference in change between normal split and whole on 09 was −3.72 (−4.37 reflected). Matching the words does not hold pose or expression fixed. [Same-phase comparisons](../evidence/phase45/follow/face_phase.csv) use a nominal 0–255 luma scale.

### New observation · brightness changes most at the block boundary

On 04 the regular split renderer's median absolute change in mean picture luma was **0.077** levels inside a packet, **0.076** at its 16-tick midpoint and **0.538** across the 32-tick boundary. On 09 it was **0.066, 0.066 and 0.439**. The full 32-tick jump also appeared in whole rendering (0.621 and 0.528) and with short decoding (0.536 and 0.438). This pattern holds on fixed areas and moving cheeks. See the [raw transitions](../evidence/phase45/follow/color_edges.csv). An isolated full-block jump occurs every 1.28 seconds on the source clock.

We checked B’s fully silent clips separately. For all four portraits, both whole and split, the 32-tick boundary ranked first by median absolute picture luma change across four seeds. Each clip includes just two such boundaries. Across portraits, the split renderer's median boundary change was 0.376 levels against 0.068 inside the packet. Small scene averages and moving subjects limit interpretation. A repeated brightness discontinuity is a testable lead. There is no measured perceptual improvement.

### How long does the brightness change last?

In the regular split windows on 04 and 09, **157 of 199** full-block transitions brightened the frame on average. The median signed change was +0.439 levels on 04 and +0.395 on 09. Of 148 changes of at least 0.25 levels, **one** returned to within half the initial jump one frame later, six at three frames and five at seven frames. These are [snapshots at each delay](../evidence/phase45/follow/light_returns.csv), so a return at one delay can be followed by another excursion. The same threshold picked up just 13 of the 199 preceding midpoints. Replacing one frame would leave most of these changes intact.

In each [signed brightness profile](../evidence/phase45/follow/light_profiles.csv), subtract the preceding block's last picture from every frame, then take medians at each position. On 04 and 09 the typical full-image difference grew to +0.726 and +0.545 levels at tick seven, then ended at −0.079 and +0.026. The fixed background patch on 09 started brighter than it ended in **88 of 90** blocks, comparing the first eight frames with the last eight. Whole rendering showed the same direction in 86 of 90 blocks. This repeated rise and fall is consistent with a block-level process shared by both paths. The data do not yet isolate the denoiser, a decoding boundary or a later correction. A fixed patch can include motion. This result does not explain long-run darkening or the bright green streaks.

### Does this recur outside the two selected windows?

**The timing repeated across eight portraits. The direction varied.** In the short 512 mixed-speech runs, tick 0 ranked first among 32 phases by median absolute luma change on **all eight** portraits, without ties. Each of the 32 portrait/seed clips had a larger median at the boundary than inside packets. Tick 0 also ranked first for all eight on the 24 fps grid. Median raw changes were 0.383 at the boundary, 0.082 at tick 16 and 0.072 inside. On the display grid they were 0.378, 0.085 and 0.072. The median of the eight raw boundary-to-interior ratios was **5.29×**. These are small absolute shifts on a 0–255 scale. This is a measurement of a defect candidate, not a quality gain.

| Portrait | Absolute jump at boundary | Signed jump | First eight minus last eight |
| --- | ---: | ---: | ---: |
| 01 | 0.259 | +0.099 | +0.215 |
| 03 | 0.854 | −0.854 | −0.957 |
| 04 | 0.374 | +0.355 | +0.662 |
| 05 | 0.373 | −0.164 | −0.079 |
| 06 | 0.948 | −0.948 | −0.717 |
| 08 | 0.235 | −0.088 | +0.0004 |
| 09 | 0.392 | +0.371 | +0.723 |
| 10 | 0.496 | −0.477 | −0.338 |

Each repeat contributed 23 complete transitions, then we took the median across four repeats. Of 736 observed transitions, 522 changed by at least 0.25 levels. Only five of those returned within half the initial step on the next frame. Only 358 of the 736 blocks were brighter over their first eight frames than their last eight. A uniform brightening or darkening rule would have the wrong sign on some portraits. The largest negative steps occurred on 03 and 06. That does not establish why their longer runs darkened. The measurement comes from raw generated frames, before encoding or transport.

[All profiles](../evidence/phase45/follow/light_profiles.csv) · [Phase ranks](../evidence/phase45/follow/light_ranks.csv) · [Repeat measurements](../evidence/phase45/follow/light_cycles.csv) · [Return counts](../evidence/phase45/follow/light_returns.csv)

## D · Decoder context and resolution

The missing control used short decoding at 512 × 384 with the original protocol, four seed offsets and eight portraits. Each portrait has 24 blocks of mixed speech and silence per seed. We compare it separately with the regular decoder at 512 and with the previously rendered short decoder at 640 × 480. Every motion tracker sees the same 512 × 384 evaluation size. Rendering at 640 also changes the noise grid, execution path and the need for resizing. This design can isolate decoder context at 512. It cannot isolate each change on the 640 path.

“Short” refers to [decoder work trimming](../phase3/decoder.py). It walks the convolution and upsampling operations backward to keep the features needed for the requested images. It does not shorten the utterance, change the 16-tick playback packet or intentionally remove valid history. The same latent input can still produce different rounded pixels along a different execution path.

### The larger render changed movement. Trimming at 512 barely changed it.

**Keep 512 × 384.** The [four matched repeats](../evidence/phase45/follow/size_manifest.csv) reproduced the same outgoing state digest in **768 of 768 blocks** at 512. Every RGB block hash differed between decoders. A changed hash can reflect a very small pixel difference. The minimum shoulder tracking coverage was 98.64%, and face tracking covered every frame in both orientations. The [32 matched portrait and seed pairs](../evidence/phase45/follow/size_tracks.csv) cover eight portraits, each repeated four times.

Each entry below measures shoulder displacement per elapsed time relative to the first configuration. For example, 87.2% means the second configuration retained 87.2% of the first configuration's measured movement. We take median log ratios within each portrait and then across portraits before converting back to percentages. Brackets give 95% intervals from 20,000 paired draws over the eight portraits. See [all estimates](../evidence/phase45/follow/scales.csv) and the [resizing control](../evidence/phase45/follow/display_effects.csv).

| Change under test, source clock | 320 ms | 1.28 s | 2.56 s |
| --- | ---: | ---: | ---: |
| Regular 512 → trimmed 512 | 99.9% [99.6, 100.2] | 100.0% [99.9, 100.9] | 100.0% [99.8, 100.4] |
| Trimmed 512 → trimmed 640 | 80.5% [72.0, 96.1] | **87.2% [72.0, 91.6]** | 83.4% [80.4, 108.4] |
| Trimmed 512 → resize to 640 and back | 100.0% [99.7, 100.3] | 99.5% [98.5, 100.3] | 99.7% [99.4, 100.1] |
| Resized control → trimmed 640 | 81.5% [72.0, 95.9] | 88.5% [71.7, 94.3] | 84.2% [80.5, 109.3] |

The [resizing control](follow_upscale.py) applied the same Lanczos filter in both directions. Its [tracked paths](../evidence/phase45/follow/display_tracks.csv) stayed close to the input. Investigate the 640 generation path, including its changed noise grid. We cannot attribute the effect to pixel count alone.

**Source time and display time differ.** The earlier 86.7% figure covers 32 displayed intervals. The 24 fps cap skips one source frame per second. The same counts of 8, 32 and 64 displayed intervals actually cover 320–360 ms, 1.32–1.36 s and 2.64–2.68 s of source time. Only the uncapped 25 Hz analysis above measures exactly 1.28 s.

| Change under test, display clock | 8 intervals | 32 intervals | 64 intervals |
| --- | ---: | ---: | ---: |
| Regular 512 → trimmed 512 | 100.0% | 100.1% | 99.9% |
| Trimmed 512 → trimmed 640 | 80.3% | **86.8% [71.5, 92.5]** | 82.5% |
| Regular 512 → trimmed 640 | 81.0% | 86.7% | 82.6% |

For trimmed 640 vs trimmed 512, the 32-interval effect held across all four seed medians (88.9%, 90.1%, 81.1%, 78.3%). Seven portrait medians fell below 95%. Portrait 04 went in the opposite direction at 127.4%. The other windows had less consistent evidence. All three central estimates missed the 95–115% target. At block boundaries the speed ratio was 73.9% [68.8, 93.5]. Away from 8-, 16- and 32-tick boundaries the estimate was 80.1% [64.4, 103.8]. The latter varied in direction across seeds. Independent viewers still need to judge whether the change looks like smoother transitions or missing body movement.

### Eyes, mouth and timing at the two sizes

Relative to trimmed 512, trimmed 640 changed sustained low-eyelid time by −90 ms [−800, +920] on the original images and +160 ms [−280, +900] after horizontal reflection. Half-lid time changed by −210 and +170 ms. Neither comparison supports an eye fix.

Time with a quiet mouth gap above 8% of mouth width changed by +70 ms [−80, +600] and +80 ms [−120, +540]. In [stricter pause interiors](../evidence/phase45/follow/size_aperture.csv) the changes were +30 and +20 ms. During speech, adjacent aperture changes increased by 0.25 and 0.27 percentage points of mouth width. A larger opening change can also indicate jitter. The shifts in correlation with audio energy (−0.015 and −0.018) had intervals spanning zero.

The [whole-clip lag check](../evidence/phase45/follow/display_proxy.csv) recovered both injected ±80 ms shifts on all 192 available series. Each of the 64 portrait, seed and orientation combinations gave the same best lag for regular 512, trimmed 512 and its resized control. Aperture led audio energy by 40 ms in 29 cases and by 80 ms in 35. The lip detail proxy retained 100.01% after trimming at 512 and 98.12% after resizing. These are coarse image and energy measurements. They cannot establish perceived sync, the timing of individual words or phone playback.

### What the earlier image scores can tell us

In the [original single-seed image comparison](../evidence/phase45/detail_metrics.csv), 640 vs short 512 raised the median MUSIQ score by +1.28 points at 512 and +1.14 at 640 against simple enlargement. Both intervals included gains below one point. The median similarity change was −0.0035, open-mouth time in silence rose by 340 ms in the original orientation and 300 ms reflected, and absolute segment timing error increased by 5 ms. Each of the latter intervals included zero. These observations come from **one different seed**. They cannot stand in for repeated perceptual and speech tests.

The earlier 640 runs retained summaries, hashes and aperture measurements, without the raw images or full landmark trajectories required for fresh MUSIQ, embedding, calibrated lag and SyncNet comparisons across all three arms. None of the visual runs measured real-time delivery. Keep the regular 512 configuration unless the quality and timing gates both pass.

## E · Independent review is pending

The private set has 32 comparisons covering eight portraits, early and late 2.56-second windows, and two contrasts (whole four vs split four, split four vs split two). Five independently ordered panels balance sides. Each clip keeps 64 pictures at 25 Hz and the source audio. Playback, saved choices, export and scoring were tested with temporary fixtures. **Zero of 160 human judgments have been collected.** There is no preference result. No clips were sent. Reviewers should receive only their own unlabeled panel and its clips, without this report or the diagnostic viewer.

All five separate ZIPs were extracted in temporary directories. Each contained exactly one offline page and 32 clips whose hashes matched the private assignments. The browser opened each pack with networking disabled. Its temporary test votes were excluded. See [review instructions](FOLLOW_RUN.md#independent-review).

## Verification and cost

The follow-up [job receipts](../evidence/phase45/follow/runs.csv) use the base revision `7a4adbb` plus isolated research modules. Host-side durations include loading and teardown. They exclude time between processes and cannot be used as an invoice or a rendering-speed comparison.

| H100 jobs | Elapsed | Limit |
| --- | ---: | ---: |
| B · Silent trajectories and state exchanges | 38 min 57 s | 45 min |
| C · Color and state controls | 41 min 40 s | 45 min |
| D · Decoder repeats | 22 min 07 s | 30 min |
| Total | **1 h 42 min 44 s** | 2 h |

All 13 GPU jobs exited successfully. The ledger also retains all 34 CPU attempts, including the failed cheek reader. The workers verified unchanged thermal counters. The additional conditional hour for F was unused. The CPU reader failure and its correction are described in C. A transfer timeout during repeat two was resolved by recreating the small transfer archive from the finished job. No rendering or measurement was repeated for that timeout. See [replay instructions](FOLLOW_RUN.md) for input requirements and checks.

For a repeatability check, a second Python environment read the private outputs into a temporary results directory. It reproduced the 35 derived tables byte for byte. The two visual notes and the job ledger were copied as inputs. The [offline audit](follow_audit.py) passed on both directories.

## What to test next

1. **Follow the brightness cycle through the renderer.** Start with a fixed silent sequence and 04/09 with the repeated speech. The current [decoder hook](follow_color.py) verifies matching inputs. Extend it to log the last four visual codes, the output before and after the decoder's final normalization, and unclipped and displayed luma. Use one identical latent stream in two decodes with different valid temporal context. Compare the same interior frames and repeat an unchanged decode first. A cycle that moves with the decode boundary implicates the decoder. A cycle tied to the original generated blocks warrants testing the denoiser and retained visual state. Reject any adjustment that causes gradual darkening or flattens real expressions.
2. **Test a localized history change.** Start with the three color cuts and an equally sized untouched control region. Keep head position fixed as a separate outcome. Reuse both transfer directions and the clean shams before designing a correction. For the mouth, replay 08 switches with both silence and a first word. Include the 10 eyelid case, 05/06 closure controls and the original four-step whole path. Require visible articulation, intact blinks and shoulder movement. A low motion score alone is a poor target.
3. **Keep latency on a separate track.** On the existing worker, record the provider, audio collection and encoded hold together. First verify that an earlier complete, synchronized packet can actually be played. Score paired time to the first useful word, interruptions and missed deadlines. Keep provider acknowledgements separate. Verify on a handset before claiming a device improvement.

Use new portraits, new speech and at least one uninterrupted 30-minute run before promoting a visual change. These are proposed tests. No fix, production readiness or leaderboard result follows from this diagnostic panel.
