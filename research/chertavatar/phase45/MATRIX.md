# Isolating the motion loss

The first comparison on four concatenated recordings used two **packages**. The four-step split on the raw decoder retains 87.8% of whole-renderer shoulder displacement over 320 ms among eight paired portraits. The adapted, calibrated two-step split retains 58.7%. These results describe a difference between two packages on the same waveform. Several mechanisms changed together.

## Sampling and presentation

Use all eight portraits at the same four offsets and seed 314591. Preserve each prompt profile, scheduler and random state within its own comparison. Compare the whole and split workers in each row. Use each mode's ordinary acoustic support.

| Solver | Whole | Split |
| --- | --- | --- |
| Four evaluations | mixwhole | mixsplit |
| Two evaluations, unadapted | mixbase2b | mixbare2b |
| Two evaluations, adapter loaded | mixteacher2 | mixraw2 |

The name mixteacher2 is a study identifier for the whole two-step student. The four-step worker supplied the original teacher. Compare mixraw2 with the unmodified arm of mix2 for appearance calibration and trimming. Compare mixsplit with mixcal4 for the same change at four steps. Require identical ending states within each appearance pair. Test whether the change in log shoulder movement from splitting depends on removing two solver evaluations or on loading the adapter. Use the same portraits in each difference, bootstrap across portraits and show both orientations of any auxiliary landmark measure. These are exploratory paired effects, including different warm-ups where the sampler changes. No claim of generalization.

## Speaking cue clock

The worker counts **packets**. On a long uninterrupted utterance its first two active decisions cover up to 2.56 s in whole mode and 1.28 s in split mode. In the mixed recordings, the ending profiles agree in 22/24 blocks and differ in two. Many more counter values differ even when both profiles are the same. This can change subsequent motion. The [earlier quarter study](../phase4/prompt_length.py) tested a related duration effect with 8-tick releases.

Run these additional four-step split arms using the standard acoustic encoder and original geometry, with no new prompt embeddings. Compare the control with the original fast split hashes. Use the matched net and interior movement, short mouth openings, prolonged closures and changes at the first words. Changing prompts is a quality intervention. Only the control must reproduce the unaltered image.

* plain selects the usual independent packet prompts.
* brief uses one packet of onset emphasis as a duration control.
* timed uses four to equal the whole worker's maximum duration.
* grouped holds the first decision through the second half, switching on in the second half if the first half was quiet and the second contains speech. The first half cannot read unreceived speech.
* oracle receives the whole block's offline activity bit only. It can anticipate a word and is excluded from serving and latency recommendations. It isolates the benefit of matching the whole prompt schedule without passing any later waveform to the first packet.

Require all 192 automatic controls and identical audible waveform and random draws. A timing-only explanation for the movement deficit would require recovering the declared envelope across time scales with no meaningful increase in pause or eye failures. Even a match for the oracle cannot qualify as a causal implementation.

## Empty adapter control

Both original attempts (mixbase2 and mixbare2) stopped during graph preparation. The history cache deliberately rejects a two-step model without projection hooks at blocks 0, 24 and 47. In the explicit bare control, require no hooks anywhere but exclude the same three blocks from reuse. Check that the slot sets match and keep the strict check on the standard path. The b repeats are separate jobs and the failed attempts remain in the ledger.
