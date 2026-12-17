# Temporal continuity across windows

[Study overview](../../PHASE3.md) · [Reproduction guide](../README.md)

## A smoother join can be less accurate

I recorded the committed latents for six contiguous blocks on eight portraits. For each portrait the same decoder ran once across the uncut latent sequence and again on each streaming window. The uncut decode sees future latents. It supplies an **offline reference only**. The causal candidates receive the exact same inputs they would have online. Their unmodified replay had to match every actual streamed RGB byte. The first attempt omitted autocast and failed this check. With the [same precision context](../../phase3/oracle.py) it passed.

These are averages over 128 interior ticks per portrait. I excluded the first and last blocks of each reference. Temporal error is the mean absolute difference between the changes in luma of the streaming and uncut paths. Each row uses the same latent motion, before the separate exposure adjustment.

| Decoder | Error in luma | Temporal error, overall | At 32-tick join | Next six | At midpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shortened support, no correction | **0.407** | **0.343** | 1.516 | **0.200** | 0.442 |
| Five-tick correction | 0.519 | 0.349 | 0.591 | 0.384 | 0.283 |
| Eleven-tick linear fade | 0.654 | 0.359 | 0.589 | 0.356 | 0.283 |
| Eleven-tick smooth fade | 0.658 | 0.360 | 0.590 | 0.371 | 0.283 |
| Five ticks plus two older latents | 0.513 | 0.346 | 0.584 | 0.375 | 0.283 |
| Five ticks plus a repeated tail latent | 0.589 | 0.371 | 0.575 | 0.423 | 0.286 |
| Five ticks plus a linearly extrapolated tail | 0.610 | 0.378 | 0.587 | 0.432 | 0.288 |

The correction reduced the boundary error by 61%, **but the average pixel error grew on all eight portraits**. Mean temporal error improved on only two. Appending a repeated latent increased the final tick's error from 1.46 to 1.87. More decode work at that boundary did not solve the problem. [Per-position data](../../evidence/phase3/reference.csv) · [Offline decoder](../../phase3/oracle.py)

[Learning on the Edge](https://arxiv.org/abs/1805.03106) tests separate filters near spatial boundaries. [Partial convolution padding](https://arxiv.org/abs/1811.11718) adjusts convolutions for missing neighbors. Our [next tests](../../phase3/padding.py) replace only the final temporal replica, using past activations. Another arm minimizes the sum of squared offset and squared change of the offset at the join. Both keep the trained convolutions intact.

Across both groups (eight portraits), all seven padding rules increased average luma error. The best padding variant scored 0.414 versus 0.407 and raised temporal error in all eight. The `soft` decay rule shortened the correction instead. Its temporal error fell from 0.343 to 0.340, improving six portraits. But luma error grew from 0.407 to 0.431 on all eight and error immediately after the join increased from 0.200 to 0.275. I would keep the original padding. The first confirmation run detected a 369 ms increase in the software thermal counter. I discarded it and repeated the full confirmation with gaps between untimed capture calls. The accepted confirmation had zero increase in both counters. The original paths and both control hashes still match.

## Can a small projection anticipate a missing neighbor?

[HunyuanVideo's tiled VAE](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/hyvideo/models/autoencoders/hunyuanvideo_15_vae.py) blends samples in overlapping temporal tiles. This requires both tiles to exist before publishing the overlap. In the cue-enabled normal replays only **12 of 36** consecutive same-response speech transitions at full-block boundaries had a complete successor before the prior packet went out. Requiring 45 ms of headroom for encoding leaves 11 of 36. See [measured overlap margins](../../evidence/phase3/overlap.csv) for `carry7` in `talk`. Waiting for it would undo some of the timing gain. There is also a risk of carrying motion from a cancelled branch into the surviving frames.

[Layer-wise calibration](https://openaccess.thecvf.com/content/ICCV2021W/LPCV/papers/Lazarevich_Post-Training_Deep_Neural_Network_Pruning_via_Layer-Wise_Calibration_ICCVW_2021_paper.pdf) and [ZeroQ](https://arxiv.org/abs/2001.00281) investigate model transformations without the original dataset. Here I used the frozen decoder twice on twelve procedural noise sequences, once ending after eight latents and once with four more. [A small residual projection](../../phase3/repair.py) learns from the difference between those two outputs at each of the final eight subpixel phases. It uses regularized least squares. The predictors are a difference over eight frames, an optional one-frame difference, and optionally the current feature vector. The adjustment is clipped at eight intensity levels. No portrait, recorded speech, uncut test clip or future output is used for calibration. No optimizer updates the generator. This is a new experiment inspired by these ideas. It does not reproduce those papers.

The synthetic calibration took 950 and 914 ms and the corresponding matrices were identical across runs. None of the five derived variants improved mean luma or temporal error on any of the eight portraits. Even the lowest-error variant, half-strength `dampedDelta`, moved mean luma error from 0.407 to 0.427 and increased temporal error at the full-block join from 1.516 to 1.716. The fitted head does not qualify.

A second calibration uses only the **three ordinary warm-up blocks**. The second decode sees latent groups zero and one. The third sees one and two. Eight output positions from group one appear in both, first without and then with more right context. The [startup hook](../../phase3/repair.py) uses positions 49–56 in the first view and 17–24 in the next as a self-supervised training pair, then frees the saved features. It needs no extra denoiser or decoder call, although fitting the local matrices still takes time. This is an imperfect teacher because the second view also lost group zero from the left. The fitted weights belong to that specific portrait and are discarded after the test.

The [per-portrait fits](../../evidence/phase3/overlap_fit.csv) took 11 ms median, ranging from 10.9 to 48.1 ms. None of the five fitted variants improved mean temporal error or luma error over the unmodified decoder on any of the eight portraits. The least disruptive projection changed 0.343 to 0.358 and 0.407 to 0.416, respectively. Both four-person groups moved in the wrong direction. Do not apply this projection.

### Can the next render supply a better ending?

The [overlap experiment](../../phase3/overlap.py) reuses the existing left context of the next render. It decodes one, two, four or eight extra ticks before the start. They describe the *same* time as the end of the preceding block. I compare a straight change of decoder view with a raised-cosine join in hidden features, before the trained final convolution. The preceding render always computes its original ending for fallback. Nothing goes back to the denoiser. This oracle screen assumes every interior boundary has a successor. For deployment, already sent frames and speech from a cancelled epoch must never be replaced.

[StreamingT2V](https://openaccess.thecvf.com/content/CVPR2025/papers/Henschel_StreamingT2V_Consistent_Dynamic_and_Extendable_Long_Video_Generation_from_Text_CVPR_2025_paper.pdf) uses overlapping chunks and randomized blending during long-video enhancement. Here the two samplers stay identical. The alternative is a deterministic blend of two estimates of one hidden slice in the frozen decoder.

| Use of the next decoder window | Mean error in luma | Mean temporal error | At join | At the first replaced tick | Mean VAE-only time for six blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| None, standard window | 0.407 | 0.343 | 1.516 | n/a | 831 ms |
| Take last two ticks | 0.346 | 0.293 | 0.224 | 0.947 | 841 ms |
| Take last eight ticks | 0.297 | 0.266 | 0.224 | 0.786 | 867 ms |
| Blend over eight ticks | 0.302 | 0.260 | 0.228 | 0.321 | 868 ms |

In [both four-portrait groups](../../evidence/phase3/reference.csv), every overlap arm reduced both mean errors on every portrait. A straight switch moved part of the discontinuity to the first replaced tick. Blending eight ticks lowered temporal error by 24.4% without that spike. The comparison holds the motion constant. It says nothing about whether a person preferred the result.

### Replacing only unsent pixels

**Availability is the limiting factor.** I checked every speech publication against the receiver's packet list. Its cursor records the **end** of the packet, so phase zero marks a new 32-tick block. On the 24 turns per grid, the following render was ready at 29 of 72 eligible full-block boundaries at 512 and 10 of 71 at 640. With 80 ms left for re-encoding this fell to 18 and 6. These [clock differences](../../evidence/phase3/overlap.csv) give an upper bound at the original render cost. At all 143 boundaries the standard encode had already finished by the time the next render was ready.

The [two decoder readouts](../../phase3/overlap_gpu.py) share the same diffusion update and the same state after the new window. Only the last eight unsent ticks and the first six new ones can change. A fallback head uses the same five-tick correction as `balance`. The [optional encoder](../../phase3/stitch.py) uses a fresh keyframe, matches the exact PCM bytes and requires the original parent object, response, epoch, speech offsets and both pending packets. It never waits for a result. Replacements are ineligible on a new voice onset, a listening packet, an interruption or a previously published window. Speech from the next window does influence the optional *display* ending inside a continuous reply. This visual path is unsuitable for a model experiment requiring strict future independence at every tick.

## How often would a timely replacement help?

Eight portraits, six contiguous blocks each. No new motion or future speech enters the checkpoint. At full-block boundaries the experimental decoder builds a second picture of the overlapping time range with more context. Compare against the uncut decoder on the same motion latents. An offered replacement changes the displayed sequence only in the timing scenarios that accept it. This is an offline test of eligibility patterns. [Decoder samples](../../evidence/phase3/reference.csv)

| Available replacement | Mean absolute luma error | Mean temporal error | At join | Following six |
| --- | ---: | ---: | ---: | ---: |
| Neither overlap nor correction | 0.407 | 0.343 | 1.516 | 0.200 |
| Ordinary correction | 0.519 | 0.349 | 0.591 | 0.384 |
| Never ready | 0.519 | 0.349 | 0.591 | 0.384 |
| Even joins only | 0.464 | 0.325 | 0.499 | 0.335 |
| Odd joins only | 0.447 | 0.314 | 0.488 | 0.339 |
| All available | 0.392 | 0.290 | 0.395 | 0.290 |

With every replacement available, temporal error decreased on eight portraits and luma error decreased on seven against uncorrected windows. With every other replacement, temporal error generally improved but luma error increased on all eight. Computing both choices cost about 24–30 ms per six-block decode. The fallback scores round to the same values as ordinary correction. The actual movie hashes differed on **all eight**. The largest difference in mean temporal error per portrait was below 0.00003. These are distinct decoder paths with no byte-equivalence claim.
