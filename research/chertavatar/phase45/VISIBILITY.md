# Is silence the wrong attention mask?

The first half of a split block receives the next 16 ticks plus seven ticks of acoustic support. The worker also runs queries for 16 provisional future ticks so that the first packet has video context. Those provisional sound positions have little or no support. A zero waveform in these positions does not imply they receive zero attention.

**Question.** Does treating the provisional acoustic keys as unavailable preserve more of the original shoulder and head motion while keeping mouth closures and response timing? Losing 12–14% of net shoulder movement on the new mixture motivates this experiment. There is no a priori reason to expect the direction to be beneficial.

## Architecture and control

* Keep the query and time indices, input PCM, random state, visual self-attention, denoising levels and the second-half schedule. Leave earlier history queries unmodified. In the front half only, remove the sixteen provisional keys and values from the softmax of current video queries attending to sound. Do not skip provisional queries. Keep the native packet positions intact and discard the same uncommitted rows as before. In the second half all keys supplied by the ordinary split path are available.
* Test the same edit in sound self-attention, the combination, and a 50% interpolation with the original cross-attention result. As a location control remove 16 prior sound positions instead of the provisional positions. A wrong-location deletion can harm quality in its own right. The experiments do not establish fully causal history. The acoustic encoder still has seven ticks of permitted right context, and other paths can also propagate information.
* Dynamic comparisons perform both reads to test multiple hypotheses in matched processes. Require an unmodified arm to equal the original trajectory over every prompt, pixel and checkpoint. Measure the operating cost only after a separate single-policy pass and hash comparison. Neither timing nor visual gains are inferred from computing a counterfactual that cannot run live.

## Go or stop

Use call02 and call07, the 24-block mixture and the timing development seed 907117. Compare eligibility on the displayed grid. Require a gain in 320 ms movement inside packets on both development portraits, no reduction of 1.28 s and 2.56 s shoulder displacement by over 5%, and at most 15% higher p95 boundary error. Exclude a candidate with extra sustained half-closures or mouth openings during silence of more than 200 ms on either portrait, or over 3 percentage points more low mouth openings on active samples. Use the strongest minimum interior movement gain among the eligible candidates. If none pass, preserve the negative result. A control winning a similar gain limits any claim about unavailable speech.

For a passing candidate repeat on eight mixed portraits with matching seed and an unused recording order, and check individual continuations and interrupted replay before recommending it. Require the existing quality and deadline criteria. Screens on these portraits are repeated measurements. An independent test set and blinded motion judgments would still be needed.

## Second development screen

Full acoustic self-attention exclusion increased movement inside packets but also produced jumps across boundaries. Test a weaker intervention on the same two development portraits. Interpolate the original acoustic attention result towards the result without provisional positions by 1/8, 1/4, 3/8 and 1/2. Test historical exclusion at 1/4 and 1/2. Keep the earlier selection rule and require both a better minimum interior gain than either eligible historical control and a transfer movement ratio of 0.95 to 1.15 relative to the four-step whole on every horizon. No retuning on transfer. If jumps or bad expressions persist, drop this approach. This is a second look at development, separate from validation.
