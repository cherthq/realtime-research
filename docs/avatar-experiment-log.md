# Chert avatar experiments

## Current state, December 6, 2026

The private deployment uses hosted GPT-Live 1.1 speech and AvatarForever video,
with Brick Room as the default portrait. The recorded serving configuration is
BF16, a trained two-step preview sampler, 512×384 uncropped 4:3 and a 24 FPS
publication cap. The model's native timeline is 25 FPS. Preview adapter weights
and private launch settings are not bundled in this repository; cloning it does
not reproduce that checkpoint automatically.

Two H100 workers admit two calls through a shared FIFO queue. The five-minute
limit begins when a caller connects. Standard `chert login` / `chert dev` owns
FaceTime; relay forwarding is the default. Automatic greeting is off. Original
Sama and the browser's ElevenLabs path remain alternatives, not the active
FaceTime speech path.

Publishing source does not deploy it or qualify V1. Private experiments and the
working deployment have different settings; use a pinned release and explicit
private configuration when reproducing a result. The latest Linux/LiveKit
measurements below do not establish phone playback improvement.

This is the consolidated experiment record. Raw recordings, credentials,
dataset examples, weights, launch receipts and dated working notes stay private.
The [release checklist](v1-call-quality-plan.md),
[repair specification](facetime-repair-plan.md) and
[phone rehearsal](v1-phone-rehearsal.md) cover remaining work.

## What we learned

| Study | Result | Decision |
| --- | --- | --- |
| Reference portraits and continuity, October–November | Keeping the original portrait, first chunk and generated history across sentences removed a source of visible resets. Long sequences could still change body scale, color or identity. The audited checkpoint had a zero image-conditioning projection, although other conditioning paths remained active. | Keep continuous history, the 4:3 frame and the original portrait. Stability over a full call remains a visual check. |
| Idle mouth and first words | A strong listening prompt reduced false mouth movement but also weakened articulation when speech started. Listening on silent PCM with a stronger speaking cue at onset preserved more of the transition. Portrait and seed still mattered. | Keep the listening/onset controls. Do not describe the avatar as always closed-mouth during silence. |
| Voice delivery and Qwen adaptation | A 288-generation comparison varied plain replies, tone prefixes and conversational prompts. Tone prefixes were learnable but introduced factual and memory errors. OpenYap supplied human speech patterns, including disfluencies that sometimes made answers stutter. | Judge complete conversations and first words, alongside fluency and latency. Text training and TTS controls address different problems. |
| Targeted Sama fine-tuning | A rank-16 LoRA used 491 examples, including 44 reviewed OpenYap windows, retained capabilities, authored dialogue, and tool use. Some context and tool decisions improved. Shortened answers lost information the caller wanted. | Keep original Sama as the local text baseline. No general preference win was established. |
| Duplex models on one H100 | Haru and PersonaPlex were evaluated as speech alternatives. With PersonaPlex active the initial shared run generated about 13–14 new avatar frames/s. A later run reached 16.66 distinct frames/s with 293 holds. | Use hosted speech for the private GPT-Live path. A video publication rate of 24 FPS can include repeated frames. |
| Paired footage, adapters and distillation | The team qualified time-aligned video separately from OpenYap audio. A 19,376-parameter mouth residual reduced falsely open frames from 102 to 82 on one held-out recorded-audio comparison. Visible mouth artifacts and missed restarts remained. A shorter-onset output-head experiment failed its held-out screen. | Preserve the faster trained two-step sampler as a private trial. The mouth and short-onset candidates are separate experiments. |
| Cache, render shape, gaze and exposure | Cache-off runs sometimes looked more stable but cost throughput. In a matched H100 replay, 16-frame chunks gained a median 133 ms against 32, below the 250 ms target, with three long receiver gaps in one call. Eye adjustment and brightness control had visible quality or speed tradeoffs. | Keep 32-frame steady chunks. Evaluate new-frame rate, drift, gaze, seams and exposure on received video. |
| Interruption and listening handoff | Invalidating stale speech prevents queued speaking motion from playing silently. A recovery experiment shortened near-identical video from a median 1,108 to 806 ms, while the median audible tail moved from 273 to 284 ms. | Keep cancellation and media epochs aligned. Faster visual recovery alone does not qualify an audio interruption change. |
| Memory, vision and tool use | Tests covered remembered names, corrections, camera revocation, unavailable evidence, grouped captions, search interruptions and call cleanup. Similar-looking prompts could still select the wrong tool. | Keep state per call, inspect a current shared camera frame only on request, and attach sources to played answers. |
| Latency and transport | The Sama control measured 4.011 s end-of-question to audible reply over eight turns. A narrower listening margin measured 4.415 s and early drafting 4.140 s. A separate GPT-Live paired pacing test gained only 127 ms median. | Keep regular pacing. GPU render time, first provider audio, browser playback and physical handset latency are different measurements. |
| GPT-Live against Sama, November 25 | With the same three synthetic turns, GPT-Live measured 4.61 s median to audible output, Sama 3.99 s. GPT-Live recalled the collar color; Sama asked for a camera. The interruption test measured 1.70 s for GPT-Live and 0.66 s for Sama. | Use GPT-Live for the product-style voice trial. Three turns do not establish an overall latency or quality ranking. |
| Document and web retrieval, November 25 | GPT-Live's earlier deployment disabled external tools. A browser replay of the fix retrieved the 30-second queue rule, looked up GTA VI without an explicit search command, and declined to invent a missing portrait detail. The web acknowledgment took 6.5 s; one caption was partial and the longest video gap was about 6 s. | Verified on the private browser preview. Playback stalls and incomplete captions remain open. |
| FaceTime transport, November 25 | Chert's named-agent doctor dispatched the worker in 0.9 s. A synthetic caller in a separate LiveKit room published microphone audio and received 198 video frames and audible output. The GPU slot was released after disconnect. | Two separate inbound FaceTime calls reached the agent. Chert reported healthy outbound audio and video on both. Handset-perceived latency, lip-sync and incoming camera access still need a phone-side check. |

Early work also covered the portrait gallery, camera sharing, mobile 4:3 layout, captions, queue admission, voice casting, and setup/rollback. Later studies used synthetic caller recordings and selected portraits to make comparisons repeatable. The reported timings describe the individual experiments, not a production service-level guarantee. Private media, dataset samples, voice assets and model weights are excluded from this report.

## Additional experiment groups

- **OpenYap scale and retention.** The bounded OpenYap-only 2B run and regularized follow-up failed the quality screen. Regularization avoided observed repetition loops but passed 3 of 12 fresh capability checks, against 7 of 12 for original 2B. Dataset size alone did not solve conversational relevance.
- **Conversation preference and repair.** Studies compared direct wording, turn grouping, length, examples, formatting, decoder suffixes, draft anchors and preference-ranked replies. Pairwise training could change candidate rankings without improving complete conversations. Corrections, unfinished answers and memory need their own review.
- **Turn taking.** Separate experiments covered conventional and semantic endpoints, pauses inside sentences, overlap, backchannels, manual interruption and stale tool returns. A faster stop detector can cut off a caller mid-sentence. The timing of the cutoff at the browser matters even when backend cancellation succeeds.
- **Retrieval and camera.** Prepared lookup, native tool selection, CPU versus hosted routing, evidence budgets, and fresh versus stale frames were exercised on ordinary and interrupted turns. Successful retrieval, the words actually spoken and the citations actually delivered are three separate checks.
- **Media and lifecycle.** Raw PCM, native PCM, RTC loopback, receiver pacing, startup recovery, admission, and cleanup experiments separated provider output from audio actually played. Single-session ownership and idempotent cleanup protect the next caller when a start, interruption or teardown is retried.
- **Evaluation.** Private blind comparisons, short scripted conversations, full-source dialogue adaptation, timing traces and physical listening answer different questions. Synthetic calls support repeatable regressions. They cannot establish that a person prefers a voice, that gaze looks natural, or that FaceTime will sound the same on a handset.

## FaceTime and release work, November 30–December 6

| Work | Recorded evidence | Decision |
| --- | --- | --- |
| Character CLI and SDK | Import, list, preview, revisions, immutable call snapshots and per-line selection passed CPU management rehearsals. Preparing a new image now respects reserved slots; editing a prepared portrait's profile avoids another prepare. Short real-renderer A-B-A evidence was recorded separately. | Publish the helper and one [command guide](../facetime/characters.md). New-image readiness guards remain enforced; fixture tests do not certify an arbitrary portrait. |
| Input pacing and speech origin | Fifty bounded voice turns completed without provider errors after pacing changes. Separate raw provider and WebRTC trials still reproduced opening-word restarts. | Keep paced input. Do not blame every stutter on the relay or claim the provider issue is fixed. |
| 640×480 resolution | A prerecorded-audio comparison measured first audible output at 2.35 s versus 1.32 s at 512×384 while clearing the publication cap. | Restore 512×384 and Fit framing for the lower-cost uncropped path. This was not handset question-to-answer timing. |
| Decoder prefix pruning | 376 saved chunks passed a numerical screen. Plain pruning saved about 26–31 ms; compilation plus pruning added 18.96 ms, below the predeclared 25 ms gate. | No deployment or repeated full-renderer restart for that result. |
| Thermal and long-call renderer screens | A 310 W trial reached 26.30 generation FPS but missed the 27.5 FPS headroom target. History prefix refresh reached 28.83 FPS yet developed late clothing/color artifacts. | Reject both as release fixes. Speed alone cannot clear visual or playback gates. |
| Constrained transport | Resolution preference, H.264 and portrait-only candidates failed continuity or detail requirements. | Standard profile remains default. FaceTime may still adapt on a weak connection. |
| Two-GPU migration | Two real receiver calls sustained approximately 24 FPS; third-caller FIFO promotion and waiting-media transition passed. A five-minute call disconnected after 307.7 s including teardown; both slots returned idle. | Shared routing and the 300-second active-call limit are implemented. A line's own concurrency allowance is separate. |
| Captions and status | CPU compositor, cancellation and timeline fixtures cover stable two-line captions, delayed transcript updates, expiry and interruption. | Use the same media timeline; Inter Medium is bundled under OFL. Phone caption timing remains part of handset acceptance. |
| Paired/direct publication | A five-minute fixed fixture matched 99 markers with 56.9 ms absolute p95 arrival offset. Both real-renderer variants introduced held/underflow speech frames. | Keep opt-in transports disabled. A fixed fixture pass cannot qualify real speech delivery. |
| Continuous PCM reserve | One 40 s provider probe received 399 packets / 39.9 s of PCM, including quiet audio. The timeline preserved samples, but the fixed 2.2 s reserve delayed first onset by 370 ms and missed a 500 ms stall deadline by 50 ms. | Preserve diagnostics; reject the reserve as a latency fix. Pause preservation, shadow VAD and bounded recovery remain explicit experimental flags. |
| Cancellation and recovery | Duplicate cut suppression and isolated recovery tests pass. Provider stream identity at replacement onset and native queue invalidation are still uncertain. | Do not treat an instruction acknowledgement as permission to resume obsolete speech. |
| Latest server relay check | Nineteen of nineteen fixed markers matched over 60 s; absolute offset p95 37.7 ms, median video 36.7 ms behind audio, approximately 24 received FPS. | Linux/LiveKit evidence only. No managed-Mac or phone measurement in this result. |
| Latest real renderer check | One fixed-input call measured 1.7778 s to first audible energy, 23.88 FPS and 18 speech-underflow frames (6 waiting for audio, 12 render deadlines). | Transcript evidence did not verify the first meaningful reply. The older 1.9024 s single sample is not a controlled improvement comparison. Continuity remains open. |
| Latest explicit cancellation | Private receiver retained 187.4 ms of old voiced audio after HTTP cancellation; acknowledgement took 54.3 ms, including 38.19 ms on the server. | Excludes caller VAD, native devices and phone output. Do not label it handset interruption latency. |

## Remaining gates

Native audio/video presentation clocks, output queue flushing, quiet caller-first
startup and handset playback require evidence from the managed bridge and a
phone. The reported native audio-delay update has not been verified by a matched
post-update phone capture in this log. Long-call visual stability, idle mouth,
gaze and exposure also remain unresolved. No failed candidate is enabled merely
because its implementation or unit tests finished.

Use the same inputs for baseline/candidate runs. Report initial connection
separately from normal turns, first sound separately from a meaningful answer,
and publication rate separately from distinct generated frames. Preserve
cancelled/failed runs and the rollback configuration. See the
[native timing handoff](facetime-native-timing-handoff.md) for the missing clocks.

## Publication checks, December 6

The consolidated source passed 496 Python tests locally (13 platform/integration
skips), 65 FaceTime Node tests, 22 configuration-dashboard tests, the web build,
formatting and lint checks. A separate loopback CLI fixture exercised list,
import, preview, per-line selection and revision update. The final suite includes
an added regression for cancellation arriving during startup socket cleanup.

The public tree contains ten approved portraits, no duplicate nonempty file
contents, and no matches in the credential-pattern or known-local-key scans.
These scans cannot certify every possible secret. High/critical npm audit
findings were cleared with scoped dependency patches; two moderate transitive
findings remain documented in the FaceTime guide. No live service or model
weights were changed by this publication.
