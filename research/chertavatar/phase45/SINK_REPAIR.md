# Can we repair text-free acoustic history on the receiver clock?

Follow up [the controlled cut study](UNHEARD.md) **only if** compressed audio repair passes its two-orientation transfer rule. Changes stay in a bounded offline call runner. If the controlled test fails, leave the receiver experiment unrun. Keep measured renderer and local sink timings separate.

## Cut assignment

Replay the earlier answer and pulse at eight offsets of 0, 4, ..., 28 ticks. Compare unmodified base7 and recode7 in shuffled order. Cut after 120, 365, 385, 500, 622, 705, 863, 980 ms relative to measured first audible output, respectively. Each trace is an independent session with the same start state. Keep all 16 assigned comparisons even if the scheduler differs between the two sessions. Use a separate pilot before the final run.

Listen for cancellation on the actual in-process receiver. A 24 kHz delivered sample translates to two 48 kHz input samples. The mute mutates the local audio immediately. Re-encoding must never delay that signal or touch an uncommitted branch belonging to another call. The only eligible history is a previously published, now muted second packet with a nonempty unheard suffix. Its initial half may already encode support from beyond the audible boundary. Do not attempt to change that half or any committed images. At an ineligible or late cut the original policy stands. If further idle has already played there is no repair.

Record separately the number of offers, eligible boundary cuts, applied and skipped repairs. Reject impossible offsets, cross-session repairs, edge aliases and changes in the published visual history. Use the same direct pulse of 4 solver evaluations and preserve delivery rate and preemption. For every eligible repair, verify that the stored waveform equals the active packet history before editing, that protected samples are unchanged, that new samples after the cut are zero, and that positions 0–15 of the compressed audio stay fixed. The same computed correction must not be reapplied on a retry. Record time to recover in addition to the GPU re-encoding interval. Any later delivery must retain all muted samples at zero.

## Readout

Run the [cut window analysis](CUTS.md) on actual decoded H.264 with the acoustic signal and matching reflected and unreflected landmark reads. Distinguish a committed speaking tail from a held image and a new listening face. Compare matched boundaries, the number of first and second half cuts, local mute error, maximum stale video duration, handoff to idle and visible movement in the next 400 ms. Tabulate controls for offset mismatch. This replay uses a single portrait, two recordings and a fixed GPU. It checks integration and identifies regressions. The model-target study stays the paired comparison for the causal effect. Never infer a change in phone behavior or independent preference.
