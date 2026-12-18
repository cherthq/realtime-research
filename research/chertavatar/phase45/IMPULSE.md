# Can the sampler recover a small shoulder movement?

The causal split lost net shoulder displacement under four solver evaluations. The [decoder study](POSTURE.md) changed the images but never the history used on the following block. [THAW](https://arxiv.org/abs/2611.28762) separately boosts temporal residuals in early classifier-free guidance. Here the fixed four-step path has no conditional/unconditional prediction pair. Test whether a spatially restricted change to the **predicted clean video codes** gets a more persistent response. This is a new hypothesis inspired by the timing of that work. Its guidance signal and reported results cannot be transferred here.

## Frozen test

Each update sees a detachable clean estimate X for the current two-code packet. It can also see H, the last two clean codes of the preceding complete block. Use the same H in both halves. Do not read the speculative continuation or carry an additional filter state across a cancellation.

* In the first two of four solver evaluations, add a fraction of X minus the average of H, or of X minus the average of X. The former can affect slow position as well as fast changes. The latter tests within-packet contrast alone. The final two evaluations remain untouched. Let the denoiser handle the changed estimate and commit the new history in its usual way.
* Apply a fixed shoulder mask based on the initial portrait. Before adding the adjustment, subtract the mask-weighted spatial mean separately in every channel and code. Limit its total RMS to 6% of the RMS of the spatial variation of the previous two codes. This constrains the intervention, without assuming a bound on the rendered picture.
* Test both residuals at +0.25 and +0.50. For each use a sign control at −0.50 and a spatially shifted control at +0.50. The shifted mask has the same weights. Include an unmodified run in the same process. The different variants own separate histories. All render the same speech. No external motion video or labels are used.

## Decisions before running

1. Repeat the [acoustic screen](VISIBILITY.md) inputs, two portraits, 907117 seed rule and four-recording 24-block sequence. Require 48/48 unmodified block outputs and state hashes to match timedev. Measure four-step cost per packet and check the active speech samples, eyelids, mouth and the two boundary errors under the existing limits. Require the earlier eligibility test on each portrait, plus at least a 2% improvement in the smaller of the two interior movement ratios and no lower 1.28 s or 2.56 s movement. The best minimum interior gain must beat any eligible control. Resolve ties by the weaker dose, then by arm name. Report the individual failures.
2. Only if successful, keep the single selected rule fixed and test all eight other portraits with a matched whole and split control, 24 blocks and the original transfer seed. Require 95–115% of the whole-path central movement at all three scales and no regression of the earlier quality or packet limits. A repeat in the same setting is a transfer screen with familiar inputs.
3. Without a real advantage, stop. A passing result would still need a new mixture, negative controls at the final strength, uninterrupted replay, exact interruption checks, paired timing and human review. No change to production. Larger movement on its own is not a preference result.
