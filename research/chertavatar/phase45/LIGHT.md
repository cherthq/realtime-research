# Separate exposure from expression

The weak mean correction prevented dropouts in the short discovery windows. Other stress replays still showed dark colour casts, banding and unrelated changes. We keep the original [long validation](VALIDATION.md) unchanged. This is a separate exploratory study.

## Hypothesis

Part of the spatial mean of a clean code represents light. Turning the entire 128-channel mean towards the anchor can unintentionally change plausible movement and colour. Can a calibration of the frozen video encoder detect and subtract just the light component, preserving speech, motion and more unaffected packets?

At session setup replicate the fixed reference for one complete temporal stride after the opening frame. Encode the same static shot unmodified, at half light, and with each colour channel separately halved. Use the mean of the second code, avoiding the model's special beginning-of-video code. The observed deltas from the unmodified input form a one- or three-dimensional basis. Fit to the current code's mean minus the warm-up mean, using only that code. We never calibrate with a target video frame or change a sample that has been released.

## Order of checks

1. On the first 122 blocks of call07 (the original development trajectory), compare the projection with root mean square distance and with a channel rotation by 17. Use the following block's saved input state as a readout of the earlier estimate. This data is for calibration analysis, unavailable at dispatch. Estimate channel losses, rank correlation with same-code darkness, timing and false alarms. Test projection on the two whole and split development runs. If the estimate has the wrong sign or fails to track the severe dip in both, stop this intervention.
2. Test a focused correction only for a useful direction. Start with a smooth onset between estimated losses of 15% and 35% and leave a 7% change uncorrected. Never amplify a false trigger without limit. Compare the shifted-vector sham, the original weak rule, a version restricted by the original radius trigger and no adjustment. Consider one-channel and three-channel corrections separately. Preserve the 4, 56 and 104 development windows, full replay checks and original selection criteria in DRIFT.md. Prefer fewer modified blocks among the first two slices conditional on removing severe events.
3. A test on a failure that has already been viewed can falsify a method, but cannot establish its success. If a candidate passes short tests, check an uninterrupted trajectory and new seeds with synchronized speech, the rolling appearance and colour checks, exposure, motion and measured service. Keep these comparisons separate. No change to the main transfer cohorts or deployment.


The two raw runs had 25 codes containing half-bright ticks. The scalar fit identified all 25 with the proposed threshold on this development trace. Proceed with the second step above. Lock the magnitude limit to 0.85 per direction before replay. In the three-channel case, smooth by the mean of the coefficients and subtract only positive loss above 0.07 on each channel. Rotate the *correction* by 17 for the sham, keeping the original scalar trigger. The radius-restricted variants additionally require a ratio greater than 0.27. Allow only luma, tint and their two restricted variants in the new ranking. Evaluate the prior winner in parallel. If eligible, check late replays and the unbroken trajectory before considering an alternative. The original long-run cohort keeps the same weak guard, regardless of the new results.
