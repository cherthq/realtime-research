# Audio conditioning and articulation

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## Does moving the audio clock fix mouth timing?

**One important timing correction.** The [media-clock check](../../phase3/media_clock.py) reads the original presentation timestamps and aligns each movie's audio with the provider-independent PCM using normalized cross-correlation. All four peak at zero samples of offset, with correlations 0.919–0.997. The video in the only screened recording starts at **40 ms**, whereas the other three start at zero. The original procedure placed every first picture at zero. I now score Phase 3 against timestamps and mark the missing initial picture as unobserved. This changes the first-opening estimate for `balance` on four additional starts from 120 to 80 ms **without changing a single rendered frame**. It also changes which quiet ticks count as reference-closed. Earlier phase reports retain their original convention. [Clock evidence](../../evidence/phase3/media_clock.csv) and [sensitivity to this choice](../../evidence/phase3/origin_check.csv).

[LTX-2](https://arxiv.org/abs/2601.03233) gives audio and video a common time axis for cross-attention. I changed just the audio cross-attention coordinates, in both directions between audio and video. PCM, self-attention positions, publication times and the solver schedule stayed fixed. The zero-offset control matched all eight `balance` movies.

**A short metric would have chosen the wrong setting.** On the first recording at four offsets and two portraits, +160 ms reduced the median central lip-gap error over the first 400 ms of resumed speech from 0.125 to 0.067. All eight improved. Average absolute reopening error after two closed ticks fell from 175 to 155 ms. But the first observed closure arrived a median of 40 ms later, and the longer trajectory reveals why.

[PVSync](https://arxiv.org/abs/2610.09223) separates timing and articulation. We measured [geometric proxies](../../phase3/score_shape.py) for each, without running that model. Over 800 ms at 24 FPS, the center gap error rose from 0.107 to 0.121 and side gap error from 0.102 to 0.118. On the 25 Hz model clock, zero-lag correlation with the reference gap fell from 0.874 to 0.476. The best matching motion changed from a median 40 ms early to **120 ms late**. Scanning ±6 ticks only diagnoses timing. The reported errors use unshifted frames. These measures cannot confirm that a viseme is correct or that someone would prefer the video.

This check also covers the unshifted renderers. On the screened recording and its eight positions in `final`, the 800 ms central error went from 0.1071 to 0.1068 with `balance`. Median zero-lag correlation changed from 0.873 to 0.874 and the mean absolute best lag stayed at 35 ms. The separate 640 test changed from 0.134 to 0.117, with median correlation 0.812 → 0.845 for `native` → `trimmed`. The 640 result compares different generated trajectories. It does not isolate a resolution effect.

I changed the noise seed and tested four new chunk positions, two portraits and all four recordings, 96 renders. The mean absolute lag at peak mouth-gap correlation rose **31.3 → 48.8 → 128.8 ms** at offsets of 0, +80 and +160 ms. On the screened recording the first 400 ms error fell from 0.168 to 0.085 at +160 ms, but zero-lag correlation over 800 ms fell from 0.840 to 0.422. The first-word error actually rose from 0.059 to 0.134 on the third recording. All shape tracks in this repeat were complete. Keep the clock unchanged.

### Change only silent video intervals

An early mouth opening might need a different fix than a global delay. I kept the same audio positions and moved a video interval's **cross-modal** position back only if all eight 40 ms ticks were below −48 dBFS and the following seven included at least one above −42 dBFS. All observations fit the current packet. This intervention can affect other frames through later attention layers, including the start of the next word.

In `hold` I varied the shift from zero to 80, 160 and 240 ms at eight positions in one recording, with two portraits. The 160 ms variant reduced false openings from **55 to 20 out of 196** reference-closed frames. Ten combinations improved, one got worse, and five were unchanged. Mean absolute reopening error fell from 157.5 to 92.5 ms. Median gap error fell slightly over the first 400 ms (0.115 to 0.110), but **rose** over 800 ms (0.106 to 0.107). The median shoulder motion proxy fell from 0.076 to 0.070. Render p95 was 585 ms vs 586 ms. This is a setting chosen on one recording.

On a different seed at four other positions, the same shift reduced false opens on the screened recording from **33 to 14 of 98**, and absolute reopening error from 190 to 100 ms. Center-gap error over 800 ms was 0.145 vs 0.144. Across all four recordings, missed active ticks increased from six to eight. No half missed its deadline. The second and fourth recordings improved on false openings, while the third was nearly unchanged (66 vs 65). These controls used the same fixed speaking cue for every packet.

**Switch the text cue as in the demo.** I repeated all 32 combinations with the normal cue policy. The schedule contained 112 listening, 64 onset and 128 speaking packets in each arm. It met the pre-onset criterion on 48 smaller intervals. On the screened recording, the change reduced 38 false opens to 32 of 98 closed ticks, with two starts improved and six unchanged. Absolute reopening error fell from 220 to 200 ms. Over 800 ms the central gap error went from 0.140 to 0.139 and zero-lag correlation from 0.854 to 0.853. See [the interval decisions](../../evidence/phase3/gates.csv).

Across all four recordings, closed-tick violations fell from 203 to 179 of 670. Fifteen pairs improved, four regressed, thirteen tied. Missed active ticks fell from eight to four, although failed closures rose from two to three. Median and p95 per block were 569 and 587 ms before, 569 and 585 ms after. No half missed 640 ms. The smaller gains when the prompt changes, ties and one added missed closure keep this intervention experimental.

### Can a single packet express both states?

[EmbodiedHead](https://arxiv.org/html/2604.17211v1) supplies a time-aligned listening state to motion tokens and audio features. [FantasyTalking](https://arxiv.org/html/2504.04842v1) learns separate controls for face and body motion. Our [inference probe](../../phase3/interval_cues.py) uses the existing two prompts and never learns new parameters. A packet with one quiet 320 ms interval and one spoken interval normally has one text cue for both. In blocks 16–31 of the 48-layer denoiser I let the visual queries in the quiet interval read the cached listening prompt. The active interval retains the original cue. This adds one 384-query text attention read per selected layer and step. It skips the projection and the denoiser replay. The copy of the listening key and value bank must stay immutable, so this probe disables the memory-saving slot swap.

The test compares zero, half and full replacement over eligible slots, plus full strength only next to an upcoming voice. The threshold is −48 dBFS per 40 ms tick, with the same pre-onset rule as above. Nothing changes when the whole packet already uses the quiet cue. The sampler, PCM and playback remain fixed. Inputs, orders, prompt traces and control hashes are checked against `voicehold`, with both portraits and all four recordings. The zero-gain arm also incurs the extra work. [Control and activation counts](../../evidence/phase3/interval_cues.csv)

### How much can the text cue change?

The [video value edit](../../phase3/values.py) moves each quiet text value halfway along the difference from the speaking value. It caps that change at 25% of the quiet vector norm, leaving text keys and the audio branch untouched. I tried the first, middle or last 16 blocks and all 48. All eight controls reproduced the earlier `listen7` renders exactly. This is the separate synthetic restart check with the preceding sound removed.

The middle 16 had the fewest false open frames (71 of 98 vs 83 for the control). Five of that arm's eight clips had no detected closure. Median zero-lag gap correlation also fell from 0.883 to 0.874. The full 48 led to 86 false openings. No arm missed its 640 ms half deadline. This experiment does **not** justify intensifying the prompt throughout the call.

### Can the mouth use a different audio window from the shoulders?

[Hallo](https://arxiv.org/html/2406.08801v1) separates the influence of audio on lips, expression and pose. [PAGE](https://arxiv.org/html/2610.13301v1) gives salient regions different weights during training. Here the model is frozen. [Nine spatial queries per latent](../../phase3/lip_attention.py) out of 192 receive an audio correction in 14 of the 48 layers. A landmark on the original still sets the center once. We taper at the edges. `lipSoft` and `lipFull` keep the eight nominal sound positions plus two on each side. `lipPast` retains the entire past and removes distant future tokens. `lipAbove` applies the same full-strength stencil three rows higher. That last comparison checks whether it actually matters where the correction lands. The mask never sees an evaluation label. A moving head can leave this fixed region. The original layer still computes its normal outputs and later layers can propagate the local change.

With a fixed speaking cue, the past-only variant (`lipPast`) reduced false openings from 26 to 20 of 98 closed reference frames and mean absolute reopening error from 175 to 150 ms. The softer local mask scored 23 and 145 ms. The full mask had 26 false opens and the control positioned above the mouth had 31. Median zero-offset shape correlation was 0.874 for the unmodified read, 0.890 for `lipPast` and 0.885 for `lipFull`. For the latter, movement fell from 0.347 to 0.319 and reopening error grew to 195 ms. All five block p95s were 586–588 ms and no packet missed its slot. These are **eight starts on one recording**. The mask is evaluated against a zero-gain control with the same extra local computation.

### Do the pixels and the waveform look like the same speech?

[Chung and Zisserman's SyncNet](https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16a/) compares speech features with five consecutive images around the mouth. The [independent CPU probe](../../phase3/score_phonetic.py) uses the published network with the original PCM downsampled to 16 kHz. Unlike [the standard pipeline](https://github.com/joonson/syncnet_python), it keeps a single face crop for each short excerpt. It compares the **same** voiced windows at every lag from −240 to +240 ms, never scoring edge padding. Windows overlap and are not independent. A negative offset means the mouth leads. Distances are unitless, lower is closer. The separation of the minimum from the median is specific to this search range.

**Calibration.** In the [original recordings](../../evidence/phase3/speech_controls.csv) the minima were at 0, 0, 0 and +40 ms on 28, 24, 20 and 25 eligible windows, respectively. Adding a 120 ms lead or lag to the image feature coordinates gave the correct change on **eight of eight** challenges. These are feature shifts before scoring. They validate the sign and sensitivity on these inputs. They do not test a muxer or a phone.

| Replayed study, 32 per arm | Average distance at zero | Average absolute best offset | Screened recording only, 8 starts |
| --- | ---: | ---: | ---: |
| Native 32 | 9.18 | 37.5 ms | 45 ms |
| Previous checkpoint | 8.21 | 27.5 ms | 45 ms |
| Faster checkpoint + calibration | 8.23 | 26.3 ms | 45 ms |
| Unadjusted clock on new starts | 8.02 | 27.5 ms | 35 ms |
| Global +80 ms | 10.47 | 56.3 ms | 65 ms |
| Global +160 ms | 15.87 | 135.0 ms | 125 ms |
| Dynamic cues | 7.89 | 25.0 ms | 25 ms |
| Dynamic cues + quiet interval shift | 7.80 | 22.5 ms | 30 ms |

These are [model-time comparisons](../../evidence/phase3/speech_alignment.csv) at 25 Hz. The first three rows, the global changes and the last two rows use separate designs. The all-recording numbers include three stress recordings. The strong loss from shifting the whole clock replicates. Small differences between checkpoint renderers are much less than one tick per example and do not establish a benefit. The silent interval shift had a worse mean absolute offset on the one screened recording despite fewer early openings.

## Does local attention still help with automatic cue changes?

The [32-start replay](../../evidence/phase3/interventions.csv) changed the noise and used the live listen, onset and speaking cues with offsets of 2, 11, 18 and 27 ticks. All 32 no-op controls matched the earlier `voicehold` captures. On the eight screened starts, keeping only earlier speech in the mouth-area operation reduced early openings from 38 to 32 of 98 and mean absolute reopening error from 220 to 185 ms. The soft variant reached 37 and 210 ms. None missed a half-window. Block p95 was 583 ms for all three.

The first 800 ms told a different story. Compared with the no-op control, the past-only version increased center-gap error from 0.140 to 0.142, side error from 0.134 to 0.136 and mean absolute SyncNet offset from 25 to 35 ms. With the soft version these values were 0.147, 0.140 and 30 ms. Across all four recordings the past-only version added a missed closure. The soft variant reduced missed active ticks from eight to five, but improved few measures on the screened recording. I would leave both off.

### Splitting the visual cue at 320 ms

The [interval attention change](../../phase3/interval_cues.py) keeps two speech states within one visual packet. In the [32-start test](../../evidence/phase3/interval_cues.csv), 92 intervals were quiet inside a non-listening packet. Of those, 40 came just before speech. All 32 no-op controls matched the earlier `voicehold` outputs and final motion states.

| Treatment | Open on screened closed ticks, /98 | Three other recordings, /572 | Missed active ticks, all | Mean absolute SyncNet offset, screened |
| --- | ---: | ---: | ---: | ---: |
| Original cue | 38 | 165 | 8 | 25 ms |
| Half correction | 32 | 89 | 9 | 30 ms |
| Full correction | 30 | 78 | 7 | 30 ms |
| Full before onset only | 30 | 138 | 10 | 30 ms |

The full correction reached the opening threshold closer to the reference on the screened recording, 190 vs 220 ms mean absolute **reopening** error. Median first-word error still rose from 0.163 to 0.168. Full-correction block p95 was 592 ms with no half over 640 ms. All four methods include the extra attention read at zero gain or above. The same result on this one recording could therefore mask both an articulation cost and additional GPU work. [Opening and movement](../../evidence/phase3/interventions.csv) · [Speech offset](../../evidence/phase3/speech_alignment.csv)

### Retest with optimized history and lighting

Re-run with offsets 4, 13, 20 and 29 and increase the original noise seed by 86,203. The recordings and portraits remain the same. Test the full interval replacement on top of `joint`, with the single-allocation history cache and cross-modal gate reuse. Require exact RGB and terminal states for the zero-gain arm versus an independent `joint` run with automatic prompts and no additional attention. Check every packet against that run's cue sequence.

For further consideration require fewer early openings on the screened recording and in the other recordings separately. Require no extra misses of active speech or closures, at least 90% of motion for the head, shoulders and mouth, less than 5% regression in first-word shape error on the screened examples, and no increase in mean absolute SyncNet offset on them. Require zero late windows and block p95 within 5% of the independent render. This is a confirmation attempt on the same speech with different cuts. It cannot establish naturalness on new people.

The [independent control](../../evidence/phase3/joint_cues.csv) reproduced all 32 output hashes and final motion states. Of 320 packets, 90 quiet 320 ms intervals occurred in mixed or speaking packets and 20 were direct leads into speech. In the table, early openings are **samples**, often adjacent ones from the same pause. The eight screened runs reuse a single reference recording.

| Probe | No correction | Quiet interval correction |
| --- | ---: | ---: |
| Open on screened reference-closed samples | 12 / 102 | 3 / 102 |
| Open on other reference-closed samples | 140 / 580 | 49 / 580 |
| Mean absolute reopening error, screened | 105 ms | 70 ms |
| Missed active samples, screened / other | 0 / 5 | 0 / 2 |
| First 400 ms central gap error, screened / other | 0.159 / 0.081 | 0.153 / 0.087 |
| Mean absolute SyncNet offset, screened | 30 ms | 30 ms |
| Render p95, 160 blocks per arm | 506 ms | 505 ms |

None missed closure. Median head, shoulder and mouth movement on the screened recording changed from 0.350, 0.064 and 0.261 to 0.373, 0.062 and 0.250. Both paths met every 640 ms deadline. The [separate reference](../../evidence/phase3/joint_timing.csv) without the extra attention read measured 518 ms at p95. Execution order differed, so the lower time on the two attention arms cannot be credited to the read.

**Keep for independent testing.** It passed this particular screen. Across 800 ms on the screened recording, median central gap error went from 0.139 to 0.140 and zero-lag correlation from 0.820 to 0.818. On the other three, the first 400 ms error rose about 8%. The earlier single-recording deterioration in SyncNet also matters. A different recording, a spatial control and a check on sustained speech would be more informative than further tuning on the same cuts.
