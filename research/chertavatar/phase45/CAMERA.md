# Does a fixed upper-body instruction drive a change of shot?

Exploratory, designed after seeing the whole-block images and their diagnostic masks. It is separate from the locked public four-arm results. In the first whole trajectory the foreground fraction rose by a median 19.5 percentage points for seven full-length inputs. Several lost their original surroundings. In some, the face detector **started** working as the subject filled the frame. Counting that as improved tracking would reward a framing error. The worker asks for an upper-body call in both fixed prompts, even for full-length inputs. This is a possible contributor.

## Frozen intervention

Use the same 20 public cases with the same per-case seeds. Apply each variant to **every** case. Preserve the original 4:3 reference conditioning, initial noise, four-step whole graph, audio, 24 FPS presentation, time grid, cue transitions and opening. The opening itself is rendered using the tested instruction. Do not alter the crop, smooth the video, edit an individual case or train the model. In both prompt strings change only “upper-body” and the associated indefinite article when needed.

* Keep the original whole trajectory as the baseline.
* Use “fixed-camera” to specify the shooting condition without specifying how much of the body to show.
* Use “waist-up” as a rewording control retaining the restriction on how much of the body to show. Neither text variant is guaranteed equivalent to the source. The change affects both modality contexts.

Use the pre-existing original-case grouping from the [framing supplement](EXTERNAL.md). In each group calculate the final two seconds' median full-frame feature similarity to the opening and the absolute change in foreground area between the two windows. Inspect both regions manually on synchronized stills from all cases. Count poor face tracking separately, including both periods when the subject was small. Report brightness excursions, still-image quality, loss of speaking events where observations exist, movement where tracked, repeated frames and missed deadlines. Always compare methods on the same duration.

A repeat on new seeds is justified only if the fixed-camera change (a) reduces absolute framing changes in at least five of the seven wide cases with a median reduction over five percentage points against upper-body, (b) has higher median matched wide-shot similarity to the opening against **both** controls, (c) keeps the median change for the other thirteen within two percentage points of area and 0.02 similarity of the original or improves them, and (d) has no new missed block, exact repeated frame or near-black case. Also stop for a median still-image penalty over one MUSIQ point or a new systematic loss of speech response (at least two more cases with a missed tracked event than with an improvement). Report case results regardless of direction. Decline production on these proxy scores alone. The same inputs were inspected during diagnosis. This is a post hoc experiment. A failed comparison does not rule out a mechanism involving the condition, latent dynamics, reference support or data distribution.

If the screen passes, repeat in the interruptible split path with fresh seeds. The repeated whole control on those seeds must show the benefit as well. There is no live setting or new default in this experiment.
