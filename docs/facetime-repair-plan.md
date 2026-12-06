# FaceTime repair plan

December 4, 2026, Asia/Kuala_Lumpur. **Approved for implementation.** See the
[execution results](avatar-experiment-log.md) for implemented repairs,
rejected experiments and remaining gates. The live demo has not been replaced.
Based on the
[serving-code audit](avatar-experiment-log.md). This supersedes conflicting
next-action recommendations in older notes, while preserving their failed results.

## Decision and constraints

Repair our audio, scheduling and cancellation first. Investigate native output
timing alongside that work. Qualify visual behavior separately. Proposed solutions
are not demonstrated fixes; server tests cannot certify phone playback.

Preserve GPT-Live 1.1/current voice, the existing trained two-step BF16 AvatarForever
preview, 512×384 uncropped 4:3, 24 FPS publication cap, standard `chert login` /
`chert dev`, two GPU slots, FIFO admission and a five-minute active-call limit.
Automatic greeting stays off. The existing relay/200 ms compensation is the
rollback baseline, not a proven permanent sync solution. Do not interrupt a live
call. Keep private media/keys outside Git and only the ten approved public portraits.

The model still generates on a native 25 FPS timeline. Publishing 24 FPS does not
make sustained generation below 25 native FPS safe. A brief hold of the last
generated frame after a real interruption is allowed; normal listening remains
animated. No reference-image substitution, periodic reset, sentence reset, arbitrary
chunk-size change or speech played ahead of matching video.

## Coverage and ownership

### December 4 decision after the failed candidates

The user asked for concrete solutions rather than another unqualified timing
change. The following is an implementation contract, not a claim that the fixes
are working. No service was changed during this research review. The existing
phase sections remain the detailed checklist, but the rejected P1/P3 candidates
must not be retried unchanged or deployed as fixes.

**There are three boundaries that must be repaired together:** our source PCM
and renderer schedule; publication/receiver timing; and the managed native
FaceTime output. Linux publisher work cannot implement the last boundary. The
current provider interface also lacks an authoritative replacement-audio boundary.

| Fault | Concrete correction | Owner and proof required |
| --- | --- | --- |
| Quiet periods close, pad and reopen an unfinished answer | Separate the continuous media sample timeline from conversational turns. Feed arrived speech AND arrived quiet samples through the same native chunk sequence; classify activity for mouth conditioning and UI only. Do not call buffer completion because 400 ms became quiet. Seal only on a real transport/session terminal event; cancellation is a separately labelled discontinuity. | Our adapter/scheduler. Exact source PCM must survive once, in order, including all pauses. Missing arrivals must remain distinguishable from received zero-valued PCM. The rejected pause-preserving adapter still seals chunks and is not this design. |
| Speech waits behind newly committed listening chunks | Use one PCM sample timeline for listening and speech instead of a separate synthetic-idle producer competing with buffered speech. For each native window, start rendering as soon as its real samples and lookahead exist. Schedule its result at a bounded sample-time deadline with measured render reserve. | Our worker. First establish whether actual GPT-Live output includes enough quiet PCM to drive this clock; the public contract does not specify silent packet cadence. If it does not, this design needs an explicit gap/timing contract and is blocked, not permission to invent silence. Replay all previously failing phases before a GPU trial. |
| A faster handoff starves real speech | Repair the source timeline BEFORE promoting the existing paired handoff. Decouple bounded ingress/admission from native audio/video writes; give audio and video separate ordered writers coordinated by the same media schedule. ACK admission and presentation separately. | Our worker/CLI publisher. The same saved waveform must have no extra holds or lost PCM versus the rollback route. The 12/10/10 and 19/18/19 hold results remain failures. More prefetch alone is not the solution. |
| Mouth leads voice on the handset | At the native bridge, map decoded content position to the virtual audio consumer's actual sample/host clock and device latency. Present the corresponding video against that mapping. Preserve source timestamps and handle decoder concealment/time stretching explicitly. Do not substitute packet arrival time, local enqueue completion or an independent video timer. | Managed bridge owner. Requires native code/host access or an owner-provided patch and trace. Fixed media must align both at native output and in a calibrated phone capture. If native output aligns but the phone does not, investigate the Apple/network leg rather than retuning our source. |
| Interruptions leave a speaking tail | Detect caller speech before waiting for final ASR; briefly gate paired playback while confirming a real interruption. On confirmation invalidate both queues, captions and pending work by generation. Flush at every controllable downstream boundary, including the native audio consumer. Preserve the replacement onset separately. | Our detector/control path plus native flush support. Test speech, explicit stop, coughs, echo and backchannels. An ACK must identify what was cleared; a local ACK never proves phone silence. Already-transmitted audio cannot be withdrawn. |
| Quiet-gap gates swallow the next reply | Use authoritative provider output segment/generation identity for cut/resume when available. Local epoch IDs do not supply it. Without such a provider boundary, retain a bounded, explicit recovery state and report ambiguity; neither a timer nor a quiet interval proves replacement identity. | Provider contract plus our adapter. This remains a genuine blocker for guaranteed lossless cancel/resume on the current API. A stop-instruction ACK is insufficient. Do not promise this is fixed by deleting the gate. |
| Silent caller-first calls time out | Replace the managed first-audible watchdog with two independent checks: media/device health and caller inactivity. Healthy intentional silence must pass media readiness. An actual failed/stalled track must still fail. | Chert managed service. Pinned beta.22 documents the ten-second audible-output policy; no supported local override was found. Test an answered, silent call beyond ten seconds, then a successful question; separately disconnect media and verify failure/cleanup. No greeting/noise workaround. |
| Slow initial connection | Preserve the warm CLI room; prepare eligible devices and track subscriptions before readiness. Parallelize independent GPU/voice/transport startup and defer optional work. Record each native startup span. | Our orchestration and native owner. Readiness means the required media route is usable, not merely room membership. Verify no pre-answer speech, wrong-call media, stale camera, leaked slot or double publisher. |
| Poor-network degradation | Bound queues by media age; reduce video bitrate/resolution only when observed transport conditions require it, while preserving 4:3 and paired timing. Recover video against audio rather than skipping voice. | Publisher/native transport owners. The user's 24 FPS cap is a ceiling, not proof of a healthy link. Apple may still adapt FaceTime quality. No setting can guarantee full-resolution, low-delay playback through insufficient bandwidth. |

The already-tested timing, caption, retrieval-context, microphone-loss accounting
and cleanup repairs are reused as narrow changes from the serving snapshot. They
must not be bundled with failed playback policies just to ship something. Keep
their publication-vs-playback labels; FaceTime has no invented browser receipt.

#### Honest latency budget

The current steady geometry is 32 frames at 25 Hz, with seven frames of acoustic
lookahead: 1.28 + 0.28 = 1.56 seconds. The recorded steady render is about 0.43 s.
For audio arriving at real-time speed, a sample near the START of a native window
therefore waits about 1.99 s for that window to be available and rendered, before
downstream delivery. Position within the window, already-arrived context,
provider burst delivery and explicit terminal handling change individual onsets.
This is a causal budget under stated assumptions, not a measured phone latency
or a universal two-second lower bound for every reply.

A fixed continuous playout reserve can stabilize this behavior, but it cannot
also be advertised as an everywhere-faster replacement: it may regress the
current short-phrase best cases. Existing no-regression gates remain in force.
If the native chunk requirement prevents passing them, stop the scheduling branch
and state the tradeoff. A trained shorter-chunk/causal student is the separate
route to reducing that dependency. More GPUs, lower FPS, an arbitrary chunk
constant, or removing a 200 ms video delay do not remove it.

#### Order of execution and stopping conditions

1. Use the prepared fixed-marker agent through the SAME managed native route.
   Compare synchronized original media, caller-room decoded output, native
   device output where accessible, and calibrated phone screen/speaker capture.
   This test omits both models. It identifies where to apply the output-clock
   repair; it is not itself a fix. Keep the ordinary demo available outside the
   bounded test window. Native access/phone evidence are pending.
2. Check the provider's raw PCM cadence from a bounded recording before building
   the continuous media scheduler. Record samples/receipt times separately;
   distinguish actual quiet PCM from packet gaps. No API-done event is assumed.
   Then replay the saved speech with the proposed timeline and existing native
   geometry, including the previously failed onset phases, pauses and stalls.
3. Only if source integrity AND onset/continuity gates pass, use the trained
   renderer with that identical PCM and existing paired handoff. Keep publication
   backpressure bounded. Reject if audio/video continuity regresses even when
   first sound is earlier. No further prefetch/margin sweep on the old adapter.
4. Native owner implements shared-clock output, a real flush contract and the
   caller-first policy. Our prepared native handoff already lists the trace fields.
   No public Chrome-connector fork is represented as this managed service patch.
5. Qualify the combined route with real phone playback and two simultaneous calls,
   then the waiting caller and five-minute expiry. Measure utterance end to FIRST
   MEANINGFUL spoken reply, not a greeting, filler or sound threshold. Preserve
   complete words, visual continuity, uncropped 4:3 and the rollback manifest.

Proposed physical acceptance targets are |A/V offset| <=100 ms p95 with no
sustained >200 ms excursion, plus interruption <=300 ms from sustained caller
onset to last obsolete audible speech on the defined good-network test. These
are engineering targets, not results or universal network guarantees. Use paired
before/after inputs, at least 20 ordinary replies and 20 interruption/control
cases initially; mark small-sample p95 as preliminary. Require zero swallowed
replacement onsets and no accumulating queue. A result that misses a target
stays a failed candidate. Source-only measurements cannot pass this gate.

If the managed bridge cannot be changed or the model's chunk dependency prevents
the target, the honest release decision is to keep FaceTime experimental and use
the browser for the qualified demo until those prerequisites change. Do not keep
calling fixed server offsets a complete FaceTime repair.

#### Primary sources rechecked

- [OpenAI session contract](https://developers.openai.com/api/docs/guides/live-conversations#transcript-deltas): output PCM has no timestamp/done event; transcript timing is approximate.
- [OpenAI playback controls](https://developers.openai.com/api/docs/guides/voice-server-controls?api=live): application playback control is required; an instruction ACK does not authorize resumption.
- [LiveKit publishing diagnosis](https://kb.livekit.io/articles/3726353370-debugging-audio-video-sync-issues-in-livekit-publishing): queue growth, serialized writes and mismatched timestamps can cause drift. Use bounded ordered writer tasks, not unbounded create-task-per-frame submission.
- [LiveKit playout constraints](https://docs.livekit.io/robotics/media/performance/low-latency/playout-delay/): video-only delay hints can trade away lip-sync while audio buffering remains automatic.
- [Apple camera clock requirements](https://developer.apple.com/documentation/coremediaio/cmioextensionstream/send(_:discontinuity:hosttimeinnanoseconds:)): sample timestamps must use the declared stream clock. This applies if the managed bridge uses a CMIO extension; its implementation is not established by these docs.
- [Apple device presentation latency](https://developer.apple.com/documentation/avfaudio/avaudioionode/presentationlatency): relevant if the bridge uses AVAudioEngine; do not assume it does.
- Installed `facetime/node_modules/@trychert/facetime/DEVELOPER_GUIDE.md`, section 7, and `CLI_GUIDE.md:51`: beta.22 documents the native ten-second audible-output requirement. The current online FaceTime subpages were inaccessible through the research tool, so no newer hosted-service behavior was inferred.
- [Apple network guidance](https://support.apple.com/en-gb/102558): weak or busy connections can degrade/drop calls; it does not explain away the independently reproduced application faults.

| Problem | Work | Boundary |
| --- | --- | --- |
| Wrong question association, misleading timing, serving/local differences | P0 | Our code |
| Pause mutation and extra listening chunks ahead of replies | P1 | Our code; trained chunk geometry constrains the result |
| Slow interruption, replacement muting, lost cancellation recovery | P2 | Our code; provider stream boundary remains a research gate |
| Audio/video recover from stalls differently | P3 | Our publisher/relay plus receiver timing visibility |
| Native startup and caller-first watchdog | P4 | Chert native bridge owner/access |
| Tool context, captions/status, silent retrieval wait | P5 | Our code |
| Mic input loss, slow catch-up and delayed admission cleanup | P5 | Our code and pinned SDK behavior |
| Zero image pathway, sampler qualification, gaze and brightness | P6 | Model research; compatible trained weights or reviewed facial targets |
| Phone acceptance, concurrency and rollback | P7 | Our harness plus handset evidence |

## P0. Correct measurement and make releases reproducible

**Files:** `realtime/conversation_timing.py`, `realtime/worker.py`,
`gpt_live_trial/agent.py`, `avatar_config_runtime/recording.py`,
`facetime/transport-stats.mjs` and existing probes.

- Build the candidate from the *serving* manifest, explicitly resolving the old
  `runs/.../gpt_live_trial` import override. Do not ship all dirty local experiments.
  Record source paths/hashes, model/adapter hashes, dependency versions and GPU
  assignment; expose a release ID in health. Snapshot the baseline for rollback.
- Give caller utterances, output segments, cancellations and tools separate IDs.
  Media records carry session generation, epoch, sequence, sample rate and sample
  interval. Application IDs must not be described as provider response IDs.
- Timestamp raw provider audio receipt before local admission; retain separate
  admission, audio-ready, render, enqueue, decoded-receipt and output-device events.
  Log queue age, holds, cancel reasons, muted voiced duration and missing input.
- Associate late ASR by its input sample interval with a pending/correctable turn
  record. Overlap or missing evidence remains unassigned rather than borrowing
  the previous question. Retain raw events when revising derived associations.
- Use monotonic clocks locally, explicit mapping and uncertainty across hosts.
  Never subtract unrelated monotonic clocks. LiveKit's
  [AudioSource](https://docs.livekit.io/reference/python/livekit/rtc/audio_source.html)
  queue estimate/clear operation is local, not a phone playback receipt.
- Keep a diagnostic trace alongside the ordinary archive: original frame/sample
  positions, gaps and holds, without retrospective frame filling or hidden short
  gaps. Use media events for precise timing and one-second transport summaries
  during bounded trials, rather than expensive per-frame stats requests.

**Pass:** the late-ASR fixture gives its known two-second interval in both event
orders; duplicate/late events cannot affect another turn; ambiguous turns remain
null. Raw audio timing is independent of admission. Diagnostic overhead target is
below 1 ms p95 per media event in the CPU screen. Candidate imports are verified.
No GPU inference is needed for this phase.

## P1. Preserve speech and reduce avoidable scheduling delay

**Files:** `gpt_live_trial/agent.py`, `realtime/continuous.py`,
`realtime/contracts.py`, `realtime/playback.py`, `realtime/media_clock.py`.

Treat observed silence, missing transport, cancellation and actual stream closure
as different events. Retain incoming PCM, including pauses, on a continuous sample
timeline. A 400 ms quiet interval is not an end-of-answer marker. Use activity
detection for display/listening conditioning, not to delete pauses or repeatedly
seal/pad/reopen speech. Explicit terminal padding and transport concealment must
be separately labelled and paired with their video.

Change admission of a listening render using the playback deadline, available idle
frames, measured render tail and incoming speech. If enough speech will arrive
inside a safe existing reserve, reserve the next generation slot for it instead
of committing another full listening chunk. Wake on PCM arrival. Keep native
chunk lengths and acoustic lookahead. Preserve generated history and finish an
in-flight render unless a separate state-continuity test qualifies preemption.

This must differ materially from the rejected continuous-PCM, fixed-wait and
extra-listening candidates. The old pause-preserving implementation increased
first-source-audio-to-receiver delay from 2.433 to 3.786 seconds. Compare code and
traces first; replay its failing onset/resume cases. Test at most two distinct CPU
policies: deadline-aware admission, then integration with the preserved timeline.
Do not spend GPU time tuning more margins on the same failed policy.

**Pass:** all non-cancelled voiced samples survive in order; pause duration/position
matches within documented resampling tolerance. No invented gaps in unfinished
speech, no new underflow or growing backlog. Onset/resume must not regress more
than one 24 FPS frame in any controlled case and must reduce a reproduced avoidable
listening-chunk wait. Only then run matched real-worker trials.

**Stop:** if trained chunk/lookahead requirements remain the floor, report it. A
shorter-chunk student requires actual training and separate qualification; changing
a constant is not part of this fix.

## P2. Cut obsolete speech without losing replacement words

**Files:** `gpt_live_trial/agent.py`, `realtime/worker.py`,
`facetime/playback-cut.mjs`, `facetime/audio-relay.mjs`, `facetime/media.mjs`.

### Detection and cancellation within our pipeline

Add a lightweight CPU caller-speech detector in shadow mode first, using output
activity/echo checks. Test a tentative paired-playback pause on sustained caller
onset, then commit cancellation on an explicit stop/correction or sustained speech.
A rejected onset resumes retained media in order. Keep microphone input flowing.
Test backchannels, coughs, echo, noise and quiet speech; do not cut on every sound.
Use a bounded confirmation window with a provisional 250 ms target for clearly
sustained onset, judged together with false-cut rate.

Cancellation becomes an idempotent transaction: session generation, media epoch,
cancel sequence and authoritative cancelled-through watermark. Invalidate queued
audio/video, captions and task results immediately. Every async completion checks
its generation. Starting a normal new response must not enter the user-cut gate.

The receiver clears its local queues, acknowledges the watermark, handles bounded
retry and reconciles state on reconnect/before replacement. Verify the sender and
session; test duplicate/reordered/wrapped/wrong-call IDs. ACK means local clearing,
not phone silence. Reliable [LiveKit data packets](https://docs.livekit.io/transport/data/packets/)
can still be missed across disconnection, so delivery mode is insufficient.
Audio-only calls need a separate path that does not wait for a video frame.

### Do not mistake local IDs for an upstream boundary

GPT-Live primary WebSocket output has no audio timing/done event. An accepted stop
instruction is not permission to resume playback. Its documented recovery relies
on application playback controls and local segment tracking.
[Session contract](https://developers.openai.com/api/docs/guides/live-conversations),
[output controls](https://developers.openai.com/api/docs/guides/voice-server-controls?api=live).

After a cut, keep receiving into a bounded quarantine indexed by local sample
position. Use output activity and transcript evidence to identify a candidate
replacement, retaining its onset so waiting for evidence does not eat the first
words. Test back-to-back old/new speech, delayed transcript, no quiet gap and an
ignored stop instruction. This is a hypothesis, not a guaranteed classifier.
If the boundary remains ambiguous, fail the gate and prepare a provider capability
request. Do not silently reopen on a timer, mute forever or restart the provider
session on every cut. Set an explicit bounded degraded/recovery outcome instead.

Likewise, RTC audio in the relay has no media-epoch tag. A new video epoch or
cancel ACK cannot prove old decoded audio has drained. P3 must remove this
ambiguity or supply a verified source-audio mapping. Do not merely replace the
quiet gate with an ordering assumption between data, audio and video channels.

**Pass:** after acknowledged cuts, no obsolete media at the boundaries we control;
no lost onset in explicit-boundary replacement fixtures; no indefinite mute or
cross-call effect. Reuse all audit quiet-gap cases, missing ACK and late-result
cases. Add at least 20 intentional interruptions and 20 non-interruption controls
across noise, backchannels and speech volume before any real-call promotion; a
new false cut or missed replacement fails the screen. Provider ambiguity and
already-downstream tails remain separate findings. The bounded quarantine's
timeout must produce a visible recovery/failure state and invalidate pending
results; expiry alone must never authorize ambiguous audio to resume.

## P3. Maintain a common audio/video presentation timeline

**Files:** `realtime/media_clock.py`, `facetime/video-playout.mjs`,
`facetime/media.mjs`, `facetime/tagged-video-stream.mjs`,
`facetime_runtime/direct.py` and existing transport probes.

First send a fixed clip with known visual/audio markers through the current route.
Measure before encoding and at each decoded boundary. Inject 100/250/500 ms stalls,
burst arrival, cancellation and reconnect. No avatar or paid speech generation is
needed. Record concealment and inserted/removed samples: [WebRTC NetEq](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_coding/neteq/g3doc/index.md)
can alter decoded duration, so cumulative decoded samples alone do not recover the
source content position.

Give each retained frame an explicit paired PCM interval on one media timeline;
keep the native 25 FPS to output 24 FPS mapping. Bound correction and queues, never
skip voiced PCM to catch up, run video ahead of preserved audio, or grow a video
delay indefinitely.

**Route decision after P1/P2 tests:**

1. Reuse the existing direct publisher into the standard CLI-owned caller room as
   the simplest conditional candidate. CLI retains dispatch/teardown; only one
   avatar publishes a paired track set. The earlier direct candidate failed
   continuity and the user's phone test. Repeat only after a relevant upstream
   correction, first with identical PCM/frames to isolate the route. Reject again
   if it fails; do not infer phone quality from smoother server frame arrival.
2. If retaining the relay, obtain a verified source-audio timing map through the
   pinned receiver/FFI, preserve video metadata and translate clock domains.
   [Frame metadata](https://docs.livekit.io/transport/media/frame-metadata/) applies
   to video only. Arrival timestamps, zero playout estimates or a detached sample
   counter are not a validated mapping through decoded audio.
3. If audio mapping is unavailable and direct ownership remains an obstacle,
   scope a separate local framed PCM/video handoff from the worker to the standard
   CLI agent before RTC encoding. The actual PCM blocks and frames then carry
   sample intervals and epochs. This removes the intermediate decode/republish
   boundary, not the final native buffering. It is a fallback design, not a third
   simultaneous experiment or an assumed speedup.

If no candidate meets the contract, retain the baseline and name the missing
capability. Avoid blindly lowering video playout delay: LiveKit documents a risk
of video preceding independently buffered audio.
[Playout-delay constraints](https://docs.livekit.io/robotics/media/performance/low-latency/playout-delay/).

**Pass:** source pairing within one output frame; controlled receiver absolute
marker offset target <=80 ms p95 with no growing drift across five minutes.
Account for every hold/drop/concealed interval. Passing does not qualify the phone.

## P4. Native startup, caller-first and physical playback

Prepare this in parallel, but implementation requires the native bridge owner or
accessible host/source. Public CLI code does not establish the managed Mac's internals.

Prepare a private trace request with answer/join/subscription times, first decoded
audio/video, device start, queue depth, audio-device clock, video presentation clock,
device latency and watchdog cause. Include the fixed fixture and correlation IDs.
If AVAudioEngine is used, [output presentation latency](https://developer.apple.com/documentation/avfaudio/avaudionode/outputpresentationlatency)
is one relevant measurement; do not assume that API or equate Mac output with the
iPhone speaker. The native repair should schedule both media on a shared clock,
include device latency, flush stale output and bound queues. Warm devices and
overlap independent setup only where supported; never signal readiness prematurely.

For caller-first, verify the installed watchdog's exact trigger and replace the
requirement for early spoken words with supported media readiness plus a separate
caller-inactivity policy. No fake greeting, noise or periodic speech. If the native
owner cannot expose/change that policy, caller-first remains an explicit blocker.

The final fixed-marker test needs an external camera/mic capturing the iPhone
screen and speaker together, with capture uncertainty stated. Screen recording
may observe a different audio route. Use the built-in speaker on good then
constrained Wi-Fi; Bluetooth is separate qualification if needed. If fixed media
passes but generated speech fails, investigate articulation. If fixed media fails,
the transport/output path remains at fault independently of the avatar model.

## P5. Context, captions, retrieval, input and cleanup

These can proceed after P0 defines identities, independently of native access.

| Area / files | Correction | Acceptance |
| --- | --- | --- |
| Context: `realtime/transcripts.py`, `realtime/playback.py`, `gpt_live_trial/delegation.py` | Separate generated text, published spans, confirmed playback and uncertainty. Tool routing may use published context labelled unconfirmed when no phone receipt exists. Exclude cancelled suffixes; clarify ambiguous references. | Follow-up about a prior option works without browser receipts. Never claim unheard/cancelled content was heard; no context crossing calls. |
| Captions: `realtime/call_overlay.py`, `realtime/caption_painter.py` | Replace mandatory slow word reveals with stable short phrases tied to published spans. Show late text for already-published speech promptly; drain valid tails on idle ticks, hold briefly then fade. No full future answer dump. | Audit late-cue case completes; maximum two lines, no duplicates or cancelled text. Proposed tail hold 1.5–2 s, subject to phone review. |
| Status: overlay/runtime | Track input/output independently; derive states from session and paired publication. Distinguish model thinking from waiting for frames. Brief interrupted state on confirmed cuts. | Late events cannot restore old speaking state; overlap/reconnect sequences pass. Burned-in status remains source-timed until downstream sync passes. |
| Retrieval: `gpt_live_trial/delegation.py` | Start task progress deadline on delegation, including route selection. One acknowledgment per task, suppressed if results or provider acknowledgment already began. Announce search only after search starts. Version and cancel timers/results on corrections. | Slow route/search, cache hit, changed request and timeout give a complete answer or honest failure, with no repeated progress phrase or stale result. |
| Camera | Preserve frame freshness, track-generation and mute revocation while changing routes/context. | Fresh object, camera-off, stale-frame and track-replacement cases never reuse invalid evidence. |
| Input: `realtime/worker.py`, `gpt_live_trial/input_pacing.py` | Dedicated cheap SDK reader into an instrumented bounded queue, with slow work outside it. Count SDK loss where observable; distinguish inferred gaps from measured drops. Report age and loop lag. | Stalled-consumer fixtures have no silent loss, unbounded queue or accelerated-input provider error. |
| Input recovery | Keep voiced samples; test catch-up within verified provider limits. Retire only positively identified stale non-speech with a recorded timeline discontinuity. Expose degradation when limits conflict. | Quiet speech and clipped-onset negatives pass; supported stalls recover without deleting words; overload remains visible. |
| Admission: `facetime/session.mjs`, router/start receipts | Combine caller abort with timeout. Caller abort cannot enter generic recovery. Persist cancellation by start key; immediately close late allocations. Cleanup uses an independent bounded signal and keeps capacity reserved until worker cleanup is confirmed. | Lost response, abort during allocation and reconnect cannot leak a usable session or double-allocate. No freeing a still-running GPU just to satisfy a timer. |

Use [GPT-Live delegation events](https://developers.openai.com/api/docs/guides/live-delegation)
according to their internal-context versus spoken-update semantics. An accepted
update is not a delivered announcement. Keep transient task state out of persistent
user memory and preserve server-side credentials.

## P6. Visual qualification and targeted model research

Reuse previous evidence: at the earlier 640×480 configuration, cache-off improved
reviewed artifacts but reached 24.23 native FPS; four steps reached 19.84 FPS.
Fixed-scene and selective-refresh candidates also failed. These are not fresh
results for today's 512×384/two-H100 deployment. Every new trial must identify a
changed condition and unanswered question rather than repeat the same sweep.

1. Audit any official replacement weights/adapter for hash, architecture and trained
   components. The inspected [zero-conditioning issue](https://github.com/leeruibin/avatarforever/issues/5)
   remains open; the [official model page](https://huggingface.co/LetsThink/AvatarForever)
   did not establish a corrected checkpoint. Do not assume one exists, or that
   the entire robustness adapter is absent because three tensors are zero.
2. Keep the two-step preview label. Run a short qualification at current geometry,
   then three portraits × two seeds × five minutes only for a candidate passing
   the short screen. Give every other publicly enabled portrait a bounded short
   smoke test; do not imply those received the same long-call qualification.
   Preserve exact waveform/noise and pre/post-exposure frames. Declare a separate
   renderer budget before running it, initially <=60 GPU-minutes; reject early on
   corruption. Four-step/cache-off are diagnostic controls, not automatic live
   replacements. A five-minute pass is not a claim about longer calls.
3. Test fixed portrait-specific gaze instructions only if materially different
   from the rejected scene prompt. Preserve natural blinking and modest movement.
   Do not reinstall the slow eye-warping approach. Use gaze/landmark metrics with
   visual review and first-word articulation checks, not as a standalone certificate.
4. Separate global exposure pumping from local chroma/identity corruption. If the
   output filter is the cause, test bounded, slowly varying exposure/white balance
   based on stable regions, with explicit correction-rate limits. No feeding altered
   pixels into model history without compatibility, or hiding corruption with grading.
5. If the limitation is learned behavior/conditioning, inventory existing facial
   data and review status. A pilot needs usable paired speaking/listening videos,
   held-out identities, stable lighting and usable gaze targets. Reuse training
   loader/export checks. Fit 16–32 reviewed examples only to prove mechanics, then
   evaluate unseen identities. Train the intended conditioning/control components
   and selected LoRA layers; never repair inference by randomizing weights or
   manually opening gates. OpenYap audio cannot supply facial targets. No substantial
   training starts under this planning task.

If no configuration passes both visual and playback gates, report that honestly.
Do not hide drift with image resets or silently shorten the five-minute allowance.

## P7. Bounded experiments, acceptance and rollout

**Order:** P0 → P1/P2 CPU candidates → P3 fixed media → combined candidate with P5
→ native/phone qualification. P4 preparation and P5 are independent once their
prerequisites exist. P6 has separate gates. Change one timing factor at a time.

1. Reuse audit fixtures and rejected onset/resume cases; add unseen arrival phases,
   long pauses, output bursts, missed/duplicate control events and admission abort.
   At most two materially different designs per major fault before reviewing results.
2. Fixed 90-second media clip, three matched healthy replays, then bounded stall/
   reconnect cases. No voice API or GPU generation. Keep signed offset, uncertainty
   and short failures; averages alone cannot pass.
3. A passing candidate gets a short private model smoke test. Fixed provider-output
   PCM isolates avatar/transport changes; fresh conversations separately test actual
   provider behavior. Never compare different generated answers as a pure route test.
4. For response timing, target 20 questions × three repeats per arm across sessions.
   Record failures, n, median, empirical p95 and uncertainty. Small screens report
   individual values/ranges, not a confident p95 claim. Separate startup, ordinary
   reply, retrieval and camera measurements; first acknowledgment is not the first
   meaningful answer. Use physical caller endpoint for phone results.
5. Initial real-model budget: <=45 minutes aggregate call duration per iteration,
   at most two GPU slots, and no interference with active calls. If the matrix does
   not fit, coverage is incomplete; do not expand or repeat unchanged failures.
   Renderer qualification is a separately declared bounded stage. No new GPU rental.
6. Two private calls plus a queued third test isolation, five-minute expiry,
   cancellation, promotion and cleanup. A Chert FaceTime line has one active-call
   slot, independent of our two GPUs. Two simultaneous phone calls need two ready
   lines. One phone plus a private LiveKit caller tests GPU contention, not two-phone
   capacity. [Chert limits](https://docs.trychert.com/facetime/limits).
7. Only a passing server candidate gets a private phone trial: fixed clip first,
   then conversation, interruption, camera and retrieval. Preserve standard
   [CLI ownership](https://docs.trychert.com/facetime-cli/quickstart). No server-only
   result closes the phone gate.

**Proposed targets, not measured results or external standards:**

| Gate | Rule |
| --- | --- |
| Actual reply latency | First milestone on good Wi-Fi: phone median <=3 s and empirical p95 <=5 s to the first meaningful answer, plus >=20% paired median improvement over a fresh baseline. If baseline already beats an absolute goal, still require improvement without tail regression. |
| Scheduling | >=20% lower paired post-adapter median, p95 regression <=100 ms, with no missing words, new underflows or indefinite holds. |
| Lip-sync | Phone absolute marker offset p95 <=100 ms, no sustained excursion >150 ms, no increasing drift across five minutes. State capture uncertainty and inspect articulation separately. |
| Interruption | Local confirmed-cut to queue clearing p95 <=100 ms; phone caller-onset to obsolete voice stopping p95 <=500 ms. Preserve replacement onset; these are separate measurements. |
| Content | Zero missing/duplicated non-cancelled words, no pause mutation in pre-encoding fixtures, no stale captions/tool results. Real packet loss is separately counted, not declared impossible. |
| Continuity | No new source speech underflow in healthy matched runs; native rendering p95 below 1.28 s per steady chunk with measured operating margin; publication capped at 24 FPS. Report every hold and receiver gap. |
| Recovery | Supported controlled stalls <=500 ms return queues to their pre-stall band within 3 s without voiced deletion. If provider pacing prevents it, fail the gate rather than silently remove that protection. |
| Caller-first | Ten silent trials survive >=20 s after readiness with no unsolicited greeting or watchdog disconnect. Requires native policy support. |
| Lifecycle | No orphan/double allocation/context crossover. Normal hang-up releases capacity within 5 s after confirmed worker shutdown; outages retain reservation until reconciliation proves release safe. |
| Visual | No accumulating identity/clothing/background corruption over the declared call duration; acceptable gaze, blinking, silent mouth and first-word articulation. Scores alone cannot certify humanlike behavior. |

These targets may expose a model/API floor. Report the actual contributors if a
target fails; do not substitute FPS, first noise, a checking phrase or publication
time for meaningful phone response latency.

Deploy an immutable private candidate behind flags, idle-only on one worker, then
test a five-minute call and two-worker contention. No public candidate routing
before required gates pass. Preserve exact code/config rollback and allocation
state. Drain workers and pending starts before incompatible admission/schema
rollback; never reset the routing database. Missing replies, stale speech, new
discontinuities or a rejected phone test trigger rollback and a retained failure.
Model changes require their own visual/performance qualification.

## First implementation batch

- [x] P0: serving manifest, correct event association and trace fixtures implemented privately.
- [x] P1/P2: bounded CPU candidates screened; deadline policy rejected. Cancellation
  control implemented; provider-boundary and early-onset qualification remain open.
- [x] P5: independent caption completion, tool-context and abort-safe admission fixes
  implemented/tested privately; not deployed as a combined release.
- [x] P3/P4: fixed-media diagnostic and native timing/readiness request prepared.
  Paired publication passed fixed media but failed real-renderer continuity;
  native/handset qualification remains open. No external request sent this run.
- [x] P6: renderer evidence/data inventory recorded; no training or visual fix claimed.
- [ ] P7: qualification and guarded rollout only after prerequisites pass.

Provider recovery semantics, native clock/readiness access, handset evidence and
reviewed facial targets are real dependencies. Do not promise all problems fixed
within a day or mark unavailable gates complete. Continue independent work and
record outcomes in the [progress log](avatar-experiment-log.md).
