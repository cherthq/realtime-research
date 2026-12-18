# Can a known set of 640 × 480 portraits stay resident?

The full four-step graph for 640 × 480 could produce a trimmed interval, but opening another portrait with its larger complete decoder failed at 79 GiB device use. Reserve each requested portrait's original three-block opening **before** allocating those graphs. Keep the reference, exact state and initial picture. Restoring the entry must reproduce every opening, full image and outgoing state of the earlier 24-block uncached trial, including changed prompts.

Run `catalog --modes fast --serial --defer --trim --portraits call02,call07 --blocks 12 --cool 1.14 --seed 20261217 --preflight --open-rest 5`. Include all input context and cooling conditions from the failed allocation. Report preparation separately from streaming. Verify all 24 transitions against both `grid640` and `mem640`. Report all packet misses at 640 ms and the two half-block p95s individually regardless of aggregate throughput.

If the control succeeds, the valid claim covers a closed list of prewarmed starting states with fixed seeds. Cold portrait import, refresh of poses at different seeds, and live call speed remain untested. This is an additional implementation test after the size sweep. It cannot change development or transfer assignments.
