# Reference and history conditioning

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## Can the reference itself be computed only once?

[AvatarForcing](https://arxiv.org/html/2603.14331v1) separates the reference for appearance from recently emitted motion and pads the reference audio with silence. [LiveAnimate](https://arxiv.org/html/2608.11745v1) keeps a static region as well as a pose-retrieved region. The AvatarForever evaluation already starts from a silent reference and a separate recent block. Its first solver call still updates **all three groups** bidirectionally.

The [reference cache trial](../../phase3/reference_bank.py) computes the first group's keys, values and required hidden histories at all 48 layers once before the test audio. `ambient` observes the normal three-group silent forward pass. `isolated` precomputes the first group alone. Both skip the reference queries in subsequent first solver calls. Two groups of queries still read all three groups in the original order, with the same relative coordinates. The second solver call and suffix see the two full history groups. The checkpoint/rollback mechanism stays intact. Unlike sharing exact projections, **this changes the model's dependency graph**. The anchor no longer responds to current motion or speech.

The bank belongs to one portrait, sampler and fixed speaking cue. Costs include a separate prefill and one stage into graph memory. The experiment keeps both candidate banks to randomize render order. That is more memory than one standalone method needs. On each portrait I first compare the ordinary and `ambient` paths on exactly the silence used for prefill. The isolated path intentionally has a different initial input. For real input, screen for visible change, mouth timing, movement and block latency before testing any generalization. A different cue would need a different bank.

**Keep the reference responsive.** Each [prefill](../../evidence/phase3/anchor_build.csv) used 1.44 GiB of bank storage. The complete input cost 278–280 ms to prepare, the isolated one 179–183 ms. Copying either to its working bank took about 5 ms. On the identical silent input, the largest first-key/value relative error was 6.94 × 10⁻⁸. Even there, an individual pixel channel changed by up to 47 levels when projecting a different number of rows. The original control reproduced all eight `balance` movies. [Compatibility](../../evidence/phase3/anchor_control.csv)

| Readout | Block p50 / p95, ms | Open on quiet ticks / 98 | Median shoulder motion | First-word gap error |
| --- | ---: | ---: | ---: | ---: |
| Normal reference | 533 / 543 | 26 | 0.078 | 0.125 |
| Frozen with warm context | 488 / 498 | 46 | 0.061 | 0.101 |
| Frozen in isolation | 488 / 501 | 49 | 0.063 | 0.106 |

Both caches saved about 45 ms per block. They also lost roughly a fifth of the shoulder movement and nearly doubled the count of false openings. The lower word error and the isolated version's 35 vs 45 ms mean absolute SyncNet offset on eight starts do not justify that regression. At 512, technical image scores stayed within 0.10 of one another. The [timings](../../evidence/phase3/intervention_speed.csv) cover 44 blocks per arm. The [interventions](../../evidence/phase3/interventions.csv) are for one screened recording and two portraits.

### Can we reuse a better portrait condition?

The image is reprocessed on every call to the transformer even when the waveform, diffusion time and queries are the only new inputs. [Cache the image projection and its learned gate together](../../phase3/condition.py). Keep the noisy video projection and its addition to the image separate. The cache belongs to one renderer. Reuse requires equal input bytes including the zeroed history, the same precision, layout and frozen modules. A different image bypasses the cache. Loaded weights are read-only. This optimization leaves the appearance prior unchanged.

[AsymK-Talker, Section 3.3](https://arxiv.org/html/2605.02948v1) encodes an entire still sequence rather than repeating a single code. The authors use Wan-VAE. To check whether this matters here, I compare repeat-then-encode, encode-then-repeat and averaging the encoded sequence across time in the frozen LTX encoder. A four-code chunk is 25 decoded ticks. On four portraits [all three paths produced the same four latent codes](../../evidence/phase3/sequence_probe.csv). Every per-position relative difference and the decoded change were zero in CPU BF16. One encode is enough for these stills. I would skip the longer encoder path.

[TT-SAC](https://arxiv.org/html/2605.25488v1) feeds model output back through an encoder to adapt the reference. Here I limit feedback to one session start. The first test re-encodes the last 25 ticks of silent warm-up and averages the four codes. The second takes the average of the four codes the sampler already produced. In each case shift the reference a quarter of the way toward the estimate, capped at 10% of the original norm. A third test applies the same displacement in the opposite direction to control for perturbing the original reference. Keep the historical input, original first-frame constraint and voices unchanged. No active speech ever enters this reference.

**Decision rule.** Compare against unmodified conditioning on eight subjects with matched seeds. Require higher median similarity to the source portrait and warm-up on at least five subjects each, less face brightness drift on five and at least as much improvement as the opposite direction. Allow at most 10% loss of median head, shoulder and active mouth movement, no extra pooled silent openings and no late windows, with paired block p95 within 5%. Measure setup separately. A sample preview and a fresh input remain necessary even for a passing score.

**Projection result.** Eight independent sessions made 192 calls to the [portrait cache](../../evidence/phase3/channel_checks.csv). Each had a single fill followed by 23 hits and retained 18.56 MiB. All eight complete RGB and ending latent comparisons passed. Median cost per 32 ticks went from 551.5 to 553.6 ms and p95 from 558.4 to 560.2 ms across 40 blocks. Comparing the input costs time too. [No observed net speedup](../../evidence/phase3/channel_cache.csv), so I left this cache off in the combined renderer.

**The temporal feedback control exposed an inactive path.** The proposed changes moved the still condition by about 10% in norm, but all four arms retained the same final latents and sampled image hashes at **all 192** matched positions. The initial check expected four different states and failed. I inspected the pinned safetensors file. The optional video channel projection (4,096 × 128) and gate (4,096 × 4,096 plus bias) contain **no nonzero entries**. A different still on that input alone cannot change these pictures. Identity still enters through the first conditioned latent and the persistent warm-up video tokens. Existing demonstrations are not independent of their input portrait. [Condition changes](../../evidence/phase3/feedback_projection.csv) · [Distinct values per block](../../evidence/phase3/feedback_matches.csv)

Two separate follow-ups use this observation.

* **Compute.** [Check the loaded projection and gate](../../phase3/condition.py), including biases, after the adapter is applied. In an isolated frozen worker, bypass this input only for valid finite tensors, leave the noisy latent projection and all other conditions enabled, and reconfirm the weights after rendering. Require full image, latent and noise agreement for the same eight cases. Do not enable the shortcut on a different model.
* **Appearance.** In [the active intervention](../../phase3/warm_channel.py), project just the difference from the original reference through the learned video input matrix, without a bias. Scale by 0.1 with an upper bound of 2% of the norm of the corresponding clean projected reference. Store it once per portrait on the new tokens, with zero displacement on history. Repeat the same three interventions and control as above. The old control must still match. Require different sampled images and latents among all four arms and apply the original acceptance checks. These effects are specific to this tied projection. This is a small inference modification, not learned new weights.

**The active path changed the picture but lost movement.** All four [output hashes and ending states](../../evidence/phase3/linked_matches.csv) were different at 192/192 positions, with the original control reproduced on all eight portraits. Median new-token displacement was 0.96% for encoded feedback. The table counts portraits with better median [similarity](../../evidence/phase3/appearance.csv) or lower [absolute face brightness error](../../evidence/phase3/drift.csv). Motion is the median of the eight head-motion scores. Each portrait contributes 32 quiet observations.

| Intervention | Closer to portrait | Closer to warm-up | Less face drift | Head | Open in silence | Late halves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | — | — | — | 0.939 | 60/256 | 0/384 |
| Re-encoded | 4/8 | 6/8 | 5/8 | 0.699 | 36/256 | 0/384 |
| Predicted | 3/8 | 3/8 | 4/8 | 0.788 | 61/256 | 0/384 |
| Reverse | 4/8 | 4/8 | 4/8 | 0.934 | 39/256 | 0/384 |

Re-encoding cost an extra 44.2 ms at setup. It cut silent openings on call02 from 17 to zero, but also nearly halved its head movement (2.079 to 1.087). Across portraits, the forward and reverse directions tied on source resemblance. The predicted alternative also missed the movement floor. Reject both. A quieter mouth can be a side effect of suppressing movement everywhere.

## Should the model attend differently to the reference?

[RePhase Forcing](https://arxiv.org/html/2612.15158v1) selects temporal rotary frequencies by their influence on the initial frame's attention. In our [conditional test](../../phase3/rephase.py) only the **cached video reference keys** change. We leave the recent motion, queries, audio and the first full computation of each block as they were. That limits the test to the part of the model that actually reuses the reference.

I measured the effect of each of 81 temporal bands, separately, on 48 layers of two portraits. Six met the rule requiring a positive later-weighted score on both inputs and at least one fifth of the peak score. The [per-band responses](../../evidence/phase3/bands.csv) were tiny. The selected shifts changed mean attention by less than 0.0001 per band, against a baseline around 0.22. I ran both signs at 640 ms on two other portraits with all six bands together.

Neither sign helped. On one portrait the correlation of the aligned upper face with its initial view dropped from 0.665 to 0.623 with either shift. On the other it dropped from 0.881 to 0.870 or 0.858. Face brightness drift rose in all four comparisons. During silent intervals, median iris displacement relative to the starting position also rose, from 0.033 to 0.043 or 0.039 eye widths on one portrait and 0.022 to 0.023 or 0.031 on the other. These [iris measurements](../../evidence/phase3/eyes.csv) exclude frames with nearly shut eyes. They cannot establish where a viewer thinks the person is looking. Keep the initial reference positions unchanged.

### Can the recent values recover from the first block?

[Reference Forcing](https://arxiv.org/html/2611.21559v1) corrects recent attention values toward matched values on reference frames. The paper also learns an anchor path and a gate. Our [weight-preserving variant](../../phase3/value_anchor.py) uses a fixed 25% read-time correction and one spatial correspondence per group of four temporal latents. It runs in 12 of the 48 video self-attention layers on the higher-noise step. Queries, keys, audio, current values and the stored tensors are untouched by this operation. Later layers can still respond to its output. The control runs the same operations with zero gain and must match a separate normal renderer.

`staticV` assumes a fixed location. `pairV` uses mutual nearest neighbors in post-rotary key space. `smoothV` also filters the correction on the spatial lattice. All four frames of a latent group get the same shift, preserving changes between them up to rounding at that layer. None of these variants uses a learned gate or the paper's training data.

All **192 control blocks** matched the prior run's saved samples, motion state, random state and silence flags. The [two-way match rate](../../evidence/phase3/value_matches.csv) was 93–100% across layers. This measures how many positions paired, not whether the selected feature represents the same physical region.

| 24 blocks each on eight portraits | Control | Static | Matched | Smoothed |
| --- | ---: | ---: | ---: | ---: |
| Similarity to warm-up | 0.9688 | 0.9558 | 0.9545 | 0.9672 |
| Median face brightness drift | 2.78 | 3.42 | 3.67 | 4.10 |
| Head displacement per sample | 0.939 | 0.852 | 0.814 | 0.736 |
| Shoulder displacement per sample | 0.392 | 0.323 | 0.290 | 0.374 |
| Silent open samples out of 256 | 60 | 65 | 66 | 49 |
| Median of block p95s, ms | 554.8 | 555.3 | 555.1 | 555.4 |

[Appearance](../../evidence/phase3/appearance.csv) deteriorated on all eight portraits with the static or matched reads, and on seven with the smoothed read. Matched retrieval reduced Studio desk's silent open readings from 17 to zero of 32, but increased Brick room from **7 to all 32**. Lower median opening over portraits hides this problem. There were no late half-windows. The timings include probe work for the control too. Reject all three interventions, including the one that reduced the pooled silent count.

### Can we share a noise component without repeating the motion?

[Diff-VF](https://arxiv.org/html/2608.05976v1) mixes repeated noise with fresh draws. The [first intervention](../../phase3/noise_anchor.py) takes 25% of the variance from the last quiet warm-up and 75% from the current four latents. The second uses this mixture only for their temporal mean. This leaves the other three temporal components unchanged in real arithmetic. Both keep the same random draws on a rewind, reuse no speech from a previous turn and leave the checkpoint alone.

Before reading the run, require better similarity to both the source and warm-up and less face exposure drift on at least five of eight portraits each. Require at least 90% of median head and shoulder motion and active mouth range, no additional pooled silent openings, no more than 0.05 increase in the median excess correlation at one block for any of the three movement traces, no late halves and a median paired p95 ratio at most 1.05. To check for a recurring movement every 1.28 s, compare the correlation at eight samples with the average at seven and nine. Use the same target samples, staying within an active epoch, with signed differences of opening and magnitudes of head and shoulder movement. This catches short periodic motion. Passing would still require reviewing actual clips.

**Reject both variants.** All 192 control blocks reproduced the earlier motion and output. Reusing part of the original noise in every position (`repeatZ`) helped two of eight warm-up comparisons and three of eight portrait comparisons. Applying the change only to the temporal mean (`meanZ`) helped three and five respectively. The latter improved median face luma error from 2.78 to 2.43 but helped just four portraits individually. Neither variant missed a deadline or produced a clear one-block spike in the three motion traces. Neither kept the motion.

| Noise | Head movement | Shoulders | Active mouth range | Open / 256 quiet samples | Median of block p95s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 0.939 | 0.392 | 0.305 | 60 | 551 ms |
| Shared at all positions | 0.691 | 0.298 | 0.275 | 52 | 552 ms |
| Shared mean | 0.656 | 0.335 | 0.271 | 57 | 552 ms |

The apparent quiet-mouth benefit came with a 26–30% reduction in head motion. [Control hashes](../../evidence/phase3/noise_reference.csv) · [Autocorrelation](../../evidence/phase3/noise_repetition.csv)

## Is the optional image projection doing any work?

On this frozen checkpoint, [both operators](../condition.py) have all-zero learned weights, including the optional gate bias. A probe verified all 524,288 projection and 16,781,312 gate parameters before skipping the branch on finite inputs. It [omitted 192 calls](../../evidence/phase3/inactive_checks.csv) over eight matched sessions and matched all eight image and terminal state checks. Over 40 blocks per arm, [median service](../../evidence/phase3/inactive_time.csv) was 550.6 ms before and 548.7 ms after. The p95s were 560.4 and 554.8 ms. Both met every deadline. This explains why memoizing the optional channel has little effect here. The existing sampler uses other active reference paths. Do not skip this branch for another checkpoint without inspecting its actual parameters.
