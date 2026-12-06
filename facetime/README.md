# Call the Chert avatar on FaceTime

Run the named agent and Chert connector on the same Linux host as the working GPT-Live preview. The connector takes inbound calls on an assigned Chert line. The bridge waits for the FaceTime participant before it starts a Brick Room session on the private preview. A standby room does not occupy the GPU.

The agent subscribes to the caller's audio and, when the line provides it, camera track. It republishes them into the private avatar room. It sends the avatar's audio and video back to FaceTime under one participant identity. This extra LiveKit hop lets the browser and FaceTime share the same GPU admission and speech pipeline. A browser session using the GPU can prevent a FaceTime call from starting.

## Set up

The avatar-output relay drains incoming audio during track negotiation. It can
discard obsolete startup silence at the measured one-bit PCM codec floor while
retaining 80 ms of preroll. Trimming stops at content or publication; it does not
remove pauses within speech. Shutdown logs contain bounded queue/timing metrics.
See the [December 2 synchronization investigation](../docs/avatar-experiment-log.md)
for the controlled backlog fix and the still-unverified native-phone timing.

Use the standard **`chert login` then `chert dev`** flow for this named agent.
It handles connector enrollment and activation. Manual BYOR enrollment is a
separate optional experiment, not a requirement for this setup. Reuse a valid
saved login and an existing running connector; do not start a duplicate `dev`
process or replace the sign-in just to follow these instructions again.

1. Start the [GPT-Live preview](../gpt_live_trial/README.md) on loopback port 18837. Verify that the provider reports GPT-Live and that the avatar worker is ready. Use a publicly reachable LiveKit Cloud URL.
2. Install Node 24 and run `npm ci` in this directory. On Linux, create a private `.env.local` with mode 600. Set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` to the existing preview's LiveKit project. Keep the voice provider key in the preview backend.
3. Run `npx --no-install chert login --device` and approve the intended project. Start the worker with `node --env-file=.env.local agent.mjs start`. Keep the process running.
4. In a second terminal here, run `npx --no-install chert doctor --agent chert-avatar-live --env-file .env.local`. The named agent should join the test room. The starter's OpenAI environment check is separate from this worker's backend connection.
5. Run `npx --no-install chert dev --agent chert-avatar-live --env-file .env.local`. Wait for the connected and warm-room messages. Leave the process running for the test window. If the line is already in use, resolve ownership first.
6. On a shared trial, text the join code shown in the project dashboard from the testing iPhone. After the confirmation, start a FaceTime Video call to the assigned number. Speak when connected; the avatar now waits for you instead of introducing itself. Confirm both directions, video motion, a follow-up question and clean hangup. The caller's camera is a separately provisioned line capability.

To release the line, stop `chert dev` with Ctrl+C and wait for its release confirmation, then stop the named worker. The browser preview runs independently. `chert logout` revokes the connector login. Keep Chert's private state out of Git.

Automatic introductions are disabled by default. `CHERT_AUTO_GREET=1` explicitly
opts back in; it requests one greeting after `chert dev` sets `chert_bridge_ready`
and the backend skips it if conversation has already started. The private demo
sets `CHERT_AUTO_GREET=0`. Queue announcements are independent and remain enabled.

The installed beta.22 CLI documents a native `remote_audio_timeout` when no
audible agent audio arrives within ten seconds of bridge readiness. Removing the
greeting does not remove that watchdog: speak promptly for now. Quiet caller-first
calls need a native bridge change and an actual phone check. Do not disguise this
limitation with silent packets or automatically reinstate an unwanted greeting.
A successful LiveKit receiver test does not prove native FaceTime audio delivery.

## Fit the full video on the phone

Chert Internal Testing uses the per-project `video_framing: "fit"` setting, restored on December 2, 2026 after the phone rehearsal. Fit shows the whole 4:3 avatar instead of zooming into its center. It applies to new calls and may leave space above and below the image on a portrait phone. Change it in **Lines → Video → Video framing**. Keep it scoped to this project because the line is shared.

The previous Fill setting preserved proportions but cropped the edges to a centered 9:16 viewport on portrait FaceTime calls. FaceTime's controls remain part of its own interface.

Framing and render resolution are separate. The selected source resolution is again **512 × 384**, with a **24 FPS publication cap**. The forwarding agent preserves received frame dimensions. Lower rendering cost does not disable FaceTime's network adaptation or guarantee a received resolution or reply time.

The current geometry configuration supports `AVATAR_RESOLUTION=512x384` and `640x480`. [The deployment configuration](config/avatar-resolution.sh) records the enabled value. [The resolution trial](resolution-trial.md) documents startup and rollback steps, measured throughput, the roughly one-second prerecorded-audio delay increase, and the successful live voice/video check. Geometry is process-wide and requires a coordinated backend/renderer restart while idle. Handset picture quality still needs a phone-side comparison; 720p, 1080p, and native portrait rendering require further implementation and validation.

[FaceTime quickstart](https://docs.trychert.com/facetime/quickstart) · [Connect a named agent](https://docs.trychert.com/facetime-cli/quickstart) · [Media capabilities](https://docs.trychert.com/facetime/audio-video)

## Audio/video timing

The standard forwarding profile explicitly caps video at 1.6 Mbps and 24 FPS.
The implicit encoder settings reduced a 512×384 test stream to 256×192 at about
20 FPS. This cap does not prevent FaceTime from adapting to the phone's network.

`CHERT_VIDEO_SYNC_DELAY_MS` optionally compensates video leading audio through
the decode/republish hop. It defaults to `0`; the private December 2 phone trial
uses `200`, based on paired flash/tone measurements. Only avatar output receives
this delay. Caller input and audio are unchanged. The range is 0–250 ms; the
eight-frame queue drops stale frames after a stall and clears on mute/teardown.
Set it in the worker's private environment and restart while idle.

This is a measured transport correction, not a universal lip-sync setting or a
repair for model-generated mouth motion. A phone check is still required. See
the [December 2 findings](../docs/avatar-experiment-log.md) for evidence and limits.

Video-call interruption also clears both relay queues and rejects speaking frames
from the cancelled response. The relay holds the last generated frame until fresh
listening motion arrives. Speech resumes after fresh frame metadata and a short
quiet interval provide evidence that old media has drained. This uses the pinned Node SDK's
native frame metadata; review `tagged-video-stream.mjs` before upgrading that SDK.
Packets already sent to the native bridge cannot be recalled. See the
[interruption investigation](../docs/avatar-experiment-log.md) for measured
relay cancellation and the remaining phone timing limits.

## Weak-connection trial

Keep the default `standard` video profile for normal calls. For a dedicated phone
comparison, start the avatar worker with `chert-avatar start --video-profile constrained`
or set `CHERT_VIDEO_PROFILE=constrained` before starting it. This caps only the
avatar's forwarded video at 260 kbps and 24 FPS. Audio and the caller's camera
keep their existing settings. Restart on an idle line to return to `standard`.

The constrained profile traded detail for fewer freezes in our isolated LiveKit
replay. It has not passed the iPhone picture-quality and lip-sync check. It does
not disable FaceTime's adaptation, guarantee a received resolution, or detect the
phone's network automatically. Keep it opt-in until the same-phone comparison
shows a benefit. Source video is 512×384; the project now uses Fit at the native bridge.

## Character selection through the SDK

Use the [character command guide](characters.md) to import a portrait and
personality, select a character for a line, update a revision, or switch back.
The guide includes CLI commands, the server-side SDK and readiness checks.
Each call keeps its selected character version until it ends.

## Captions and call status

FaceTime sessions can include an iOS-inspired status pill and two-line spoken
captions composited into the video. They use the paired audio/video timeline,
clear on cancellation and fade after speech. This does not require a separate
FaceTime caption API. Set `FACETIME_OVERLAY=false` in the private backend
environment to disable it at the next idle restart.

The [implementation and verification notes](../docs/avatar-experiment-log.md)
cover timing limits, phone checks and the opt-in direct-room transport candidate.
The existing relay, standard `chert login` / `chert dev` flow, 4:3 framing and
24 FPS cap remain the defaults. Server receiver measurements do not establish
latency or lip-sync on an iPhone.

The [two-GPU direct-room candidate](../docs/avatar-experiment-log.md)
removes our extra media relay while preserving standard CLI ownership and the
shared waiting queue. It is opt-in and has not passed phone/continuity acceptance;
keep the relay as the public default. The implementation and private test results
include lost-response recovery, duplicate-publisher prevention and waiting-track
handoff verification.

The newer [paired publisher candidate](../docs/avatar-experiment-log.md)
keeps each audio interval and matching frame together before RTC encoding, with
explicit cancellation epochs. Its fixed-media server checks pass, but the
real-worker continuity gate failed in both tested variants, and phone playback
remains unmeasured. Keep it disabled. It requires the worker and CLI publisher on
the same host and does not change the public relay default.

## Dependency maintenance

The media SDK remains pinned to `@livekit/agents` 1.8.0, `@livekit/rtc-node`
0.13.35 and Chert CLI beta.22. Frame metadata handling depends on this ABI.
Security overrides update the CLI's `ws` and `zod`, and Agents' `sharp`, without
changing those SDK versions. Reinstall with `npm ci` to use the lockfile.

The December 6 audit has no high or critical findings after these updates. Two
moderate findings remain in the transitive `glob` / `minimatch` dependency of
`@livekit/throws-transformer`. Its declared range has no patched release; replacing
that range requires a separate compatibility check. CI fails on new high or
critical audit findings. Native library imports and tests are necessary, but
still do not replace a Linux media canary before updating a running demo.
