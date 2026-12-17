# Can we leave healthy footage alone?

In the development replay the weak spatial-mean correction changed **17 of 34** control blocks at two earlier, healthy boundaries. This includes later differences after the first edit. The rarer correction changed only two but left eight dark ticks. Is the lower trigger needed continuously, or only briefly after an unusual prediction?

## A bounded extra state

Gate the same weak intervention with a one-integer timer. Activate when the current clean estimate's normalized spatial-mean shift reaches 0.35. Keep eligibility for 0, 4, 8 or 16 further codes, then return to the strict threshold. Four codes cover one 1.28 s block. Evaluate left to right. One score in the second packet cannot change the first. Produce the next timer from only the current interval and its initial timer. Rewind or discard that timer with the packet on cancellation.

This is explicitly a second look at development. We chose 0.35 after looking at the early failure and nearby healthy scores in the calibration data. The earlier selection and 10 confirmation pairs **must not change**. The intervention is a research alternative. There is no live timer.

## Decision

* Replay the exact earlier 4, 56, 104 boundaries in both decoders with plain, weak, a trigger without a timer, and each timer length. Begin with an inactive timer at each restart. Require no dark ticks, repeated pairs or additional jumps relative to weak. Require strictly fewer altered control blocks. Rank eligible outcomes using the [prior criterion](DRIFT.md). Prefer the shorter duration for an exact tie. If none qualify, stop.
* Compare the best qualifying variant to the frozen weak rule at the three known late windows. Require no new dark ticks or repeated pairs, with no increase in total jumps. Verify suffix replacement under actual active timers using fresh and restored histories. Only for a passing candidate run the development half hour from the very beginning. Compare action rate, dark intervals, RGB, motion and timing against the other development runs, separately from the unchanged confirmation cohort. A candidate chosen on these windows cannot claim generalization or be promoted over an independently validated alternative.
