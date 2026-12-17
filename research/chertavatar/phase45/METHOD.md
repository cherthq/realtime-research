# Four denoising evaluations in an interruptible renderer

## What changed

Chert starts from the fixed AvatarForever backbone. Two separate controls answer different questions. A full 32-tick block uses the standard model's entire local future. A half block commits 16 ticks, preserves the associated generation state and can replace the continuation on new input. The latter can change the result by design. Accelerating *each* path against its own identical-work control separates those effects.

| Path | State kept | What may change | Required comparison |
| --- | --- | --- | --- |
| Whole, eager vs graph | Same prompt, state, audio, schedule and random stream | Kernel dispatch and safe reuse | All 32 RGB images and end state |
| Split, eager vs graph | Same committed prefix and separate per-step keys and values | Allocation and dispatch | Both packets and end state |
| Resident prompt bank | Unprojected per-profile inputs and one active set of projections | Recompute the active bank on a prompt switch | Every projection at initialization, then paired outputs |
| Speech lookahead | Only arrived samples and a fixed audible timeline | Update sound conditioning as more input arrives | Arrival log, playback, articulation, alignment and motion |
| Exposure intervention | Immutable warm-up codes, previous complete block | Current clean estimate immediately before the sampler update | Paired boundary replay, continuous runs and negative controls |

The earlier [phase 3 renderer](../PHASE3.md) supplied the CUDA graph and fixed schedules. We generalized schedule capture, retained-history projection and prompt caching to all four solver evaluations. A front half may have a different attention shape from a back half. Ordered graph memory sharing is restricted to the solver calls inside one non-preemptible window. It never crosses a rollback or two concurrent calls. A preemptible run uses separate graph pools. See [PyTorch's constraints on sharing graph pools](https://docs.pytorch.org/docs/2.7/notes/cuda.html#sharing-memory-across-captures).

The original all-prompt allocation collided with decoder memory. The alternative [resident bank](resident.py) records inputs to the text projection at each sigma. It verifies that rematerializing every profile produces exactly the registered key and value tensors before releasing redundant storage. It then stages only the active profile into fixed graph addresses. No text projection is borrowed from a different sigma. The workspace uses the earlier [copy-on-overwrite midpoint](../phase4/deferred.py). Decoder preflight, graph capture and the temporary verification allocations are startup costs. Quoting only the resident bytes would understate the memory needed to start a worker.

## How to read the timing

* A tick is 40 ms of media. A native block has 32 ticks, or 1,280 ms. Each half has a 640 ms deadline. The presentation mask holds one frame per 25 ticks to meet the 24 FPS cap. Service throughput in source ticks per GPU second is a different quantity.
* Paired trials are randomized inside each block. Both paths start from the same history and feed back their own outputs. The timer includes device synchronization and RGB readback. Warm-up, hash checks, saving, temperature checks and cooling are outside the interval. Look for both the ratio of pooled medians and the median of the within-portrait ratios. For panels of at least five portraits the interval resamples whole portraits 20,000 times with seed 20261217. Consecutive frames are dependent.
* Audio history, random state, retained video, anchors, cue state and image hashes are compared. A full match on this suite supports equivalence here. New geometry, model versions and hardware need fresh controls.
* The [preemption check](rewind.py) injects cancellation after different evaluations. It also forces stale branches to finish or overwrite their working storage before the correct suffix is rendered. Both arms receive identical prefix audio and lookahead. It validates a repaired trajectory. It does not rewind frames the viewer has seen.
* A second [local playout experiment](REPLAY.md) uses packet arrival traces. Startup, audio receipt, warm GPU work, send and queued playback are logged separately. Read the first meaningful word only where an annotation exists.

## Two shortcuts we ruled out

First, [reusing hidden sound representations between solver levels](sound.py) appeared attractive because adjacent features were similar. We kept current modulation and fresh cross-attention when reading those rows and never carried stale sound into another utterance. Reusing the initial sound for the remaining three evaluations lowered median whole-block time from 450.8 to 379.3 ms on the development run. The 24-block recursive RGB error was much higher than the one-step error when restoring the original history. This violates the exact-output requirement. Keep the [full sweep](../evidence/phase45/reuse.csv) as a negative control.

Second, a [prompt that changes attention near the eyes](profiles.py) can produce a more open eyelid reading while reducing movement or increasing other unwanted behavior. Exposure shifts alone can change a landmark reading. The [earlier display control](../AUTO14.md#short-paired-display-check-and-metric-sensitivity-1347) found a 280 ms timing shift from a brightness edit with no resampling. Compare both mirror directions, full trajectories, compressed-video alignment and blinded review before making perceptual claims.

## What can transfer

The separated memory pools, fixed-schedule checks, commitment boundaries and receipt checks apply at the worker interface. The hidden features, shapes, thresholds and prompt projections are particular to this pipeline. All four-step measurements use the existing weights. The two-step adapter is a separate control. No diffusion distillation, new training set or external submission is part of this study.

## Testing a third caching strategy

On the extra 20-block memory check, the full prompt bank took 747.3 ms per block at the median. Rebuilding profiles from one resident projection bank took 792.8 ms. Both produced identical video and state. A [second stream](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Stream.html) and [immutable pinned host memory](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) make it possible to transfer the later solver levels while level zero is already active. The asynchronous copy engine and the transformer compete for memory bandwidth. The experiment must measure elapsed time, peak GPU allocation and pinned CPU memory, including a cancellation that reuses the same graph addresses.

Use the [pipeline](pipeline.py) in three modes in clean processes. Start with the original 20 inputs, fixed seed and settings as prefit01 and bank02.

* Warm holds all three first-level projections on the GPU and stages the later three into a single set of slots during execution. This uses extra locked host RAM.
* Serial stores the same tensors but orders the transfer before computing.
* Cold streams all four levels. Test the cost of waiting for the first transfer.

Compare with fully resident and rematerialized banks. Require all 20 hashes and state digests, no deadline failures, full in-place rewind and retry equivalence before any recommendation. Prefer the fastest verified bank that fits the desired operating mode. Report both memory domains and startup cost. A preemptible application cannot rely on memory shared between non-preemptible graphs. A warm-start advantage needs to repeat before any projection to production.
