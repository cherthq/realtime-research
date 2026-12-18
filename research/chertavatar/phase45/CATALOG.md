# Can a known set of 640 × 480 portraits stay resident?

The full four-step graph for 640 × 480 could produce a trimmed interval, but opening another portrait with its larger complete decoder failed at 79 GiB device use. Reserve each requested portrait's original three-block opening **before** allocating those graphs. Keep the reference, exact state and initial picture. Restoring the entry must reproduce every opening, full image and outgoing state of the earlier 24-block uncached trial, including changed prompts.

Run `catalog --modes fast --serial --defer --trim --portraits call02,call07 --blocks 12 --cool 1.14 --seed 20261217 --preflight --open-rest 5`. Include all input context and cooling conditions from the failed allocation. Report preparation separately from streaming. Verify all 24 transitions against both `grid640` and `mem640`. Report all packet misses at 640 ms and the two half-block p95s individually regardless of aggregate throughput.

If the control succeeds, the valid claim covers a closed list of prewarmed starting states with fixed seeds. Cold portrait import, refresh of poses at different seeds, and live call speed remain untested. This is an additional implementation test after the size sweep. It cannot change development or transfer assignments.

## Memory amendment for the second block

`early640` opened both poses successfully but ran out of memory in the decoder on its second measurement. The usable split model still needs headroom to start every packet. Evaluate three asynchronous prompt partitions in the ordinary 640 × 480 worker. Keep the first one, two or three levels of all profiles on the GPU and copy later levels of the active profile from pinned memory during the first levels of the solve. The single-level control was measured previously at 512. Use the earlier full-bank and resident runs as the other controls. Count an allocation failure as a rejection. No adjustment to thermal counters.

Use warmed, ordered four-step replay, an uncropped 640 × 480 grid and the same 12 blocks per development portrait. Require bit equality of all 24 decoded blocks and outgoing histories against the recorded `grid640` control. Compare medians only after checking hashes. The primary criterion is zero late half packets. Report peak reservation, pinned RAM and startup separately. If there are no qualifying splits, retain the existing 512 × 384 recommendation.

## Fused temporal borders

An earlier two-step experiment used [a memory layout that prepares neighboring frames during normalization](../phase4/notes/resolution.md). Reuse its exact decoder on top of each successful prompt partition with the original four model passes. Keep the original startup decoder. The measurement begins after initializing the fused path with a trial block as usual. Compute equality against the baseline after every pair on the same 640 × 480 development sweep. Add the same layout to the 512 control. The point is to determine whether the earlier decoder gain can put the four-step path below its per-packet budget. Reject any failed bit comparisons. Only a version with no extra late packets and no missed first half on the original schedule qualifies. Choose the lowest p95 among qualifying variants for a repetition on longer mixed material, if any.
