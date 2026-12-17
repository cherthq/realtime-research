# Test the source of within-movie sync drift

## Discovery

The 2,001-tick fixture (80.04 s) uses the same repeating source and portrait for both upstream paths and Chert. We split it into eight independent measurement **windows**, not eight people. The unshifted SyncNet best offset on both offline upstream paths became 240–280 ms more positive across the movie. Both Chert whole renders stayed within a 40 ms span. Injected shifts were recovered and the decoded waveforms matched the source without a measurable constant delay. These descriptive observations include thermally rejected speed runs. Neither implementation had a controlled prompt comparison.

## Hypothesis

The autoregressive helper in upstream revision de4deb6 assigns each audio endpoint in proportion to video **latent** progress. The first four video codes yield 25 source ticks and later groups of four yield 32. For 251 codes and 2,001 sound ticks the upstream formula is ceil(2001 k / 251) at cumulative code index k. The number of usable video ticks is 8k − 7. Thus the first endpoint is 7 ticks ahead, but the lead progressively unwinds to 0. If the active packet's audio alignment drives the delay, fixing that relative boundary should flatten the trend. Matching the file rate and audio duration alone would miss this.

## Frozen intervention

Use only the upstream fast, history-cached pipeline with the documented constructor repair. Retain the input portrait call07, original prompt, seed 42, waveform, weights and total length. Add the same 450 ms thermal rest after each four-step block to every intervention arm, **including the repeated stock control**. Do not enter these clocks in the speed tables. Save all original and actual endpoints. Compare three constant leads with the original proportional mapping.

* Zero aligns the current packet ends with no lead.
* Seven preserves the first packet's allocation and matches a steady 32-tick progression.
* Five is an exploratory center, chosen from the seven-tick drift and the initial offset on this specific input. It is not a trained correction.

Assign the whole remainder to the final chunk. Never omit, repeat, resample or shift the audio track. The input is fully available in advance. Measure absolute lag, span and first-to-last change using the same 10 s bins and ±120 ms injection checks. Also count missing estimates, dark and repeated frames and MUSIQ per bin. Compare the repeated control's video checksum and curve to the original. Require a span of at most 80 ms and at least a 120 ms reduction against the proportional arm on matched valid windows, both early and late support, and a recovered 240 ms median injected difference. A flat curve with a constant error is a useful diagnostic and is inadequate for a sync correction. For the latter also require a median absolute lag no more than 40 ms without new missing windows and no loss greater than one mean MUSIQ point. If a fixed lead passes, test it and the proportional control on call02 using a separate seed. Do not generalize from the original clip or interpret the upstream result as a new gain over our current timebase. No change is made to installed vendor code.
