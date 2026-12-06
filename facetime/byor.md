# Direct-room FaceTime adapter (private candidate)

This opt-in adapter lets Chert join the avatar's existing LiveKit room. It avoids
the current adapter's extra audio/video decode and republish. The working named
agent and relay remain the default and rollback. No line has been migrated.

For the standard named-agent setup, use [the `chert login` / `chert dev` flow](README.md#set-up).
It handles enrollment and activation. The user confirmed that path for V1 on
December 2; the manual procedure below applies only to this optional direct-room
experiment and must not block ordinary agent setup.

The [transport screen](direct-room-trial.md) measured a small transport saving;
it did not qualify model latency, phone quality or a production deployment.

## Current evidence

The owner and backend tests cover duplicate operations, conflicting requests,
late preparations, cancellation, failed teardown, active-call reconciliation,
process restart quarantine, reservation ordering, character pinning, media grants
and private-route authorization. A late duplicate cannot revoke an already
returned offer. An offer is not proof of central acceptance.

An isolated CPU-only LiveKit rehearsal exercised the real session manager,
worker publication, readiness observer and cleanup. No renderer, speech API or
FaceTime handset was used:

| Requested mode | Preparation | Received result |
| --- | --- | --- |
| Standard video | 1.598 s | Passed 640x480 receive, two-way audio, caller camera removal/republication and room cleanup |
| Constrained video | 1.556 s | **Failed full-resolution receive:** 320x240 decoded from a 640x480 source |
| Audio only | 1.345 s | Passed two-way audio, no avatar video publication and room cleanup |

All three returned before the synthetic 3.5-second preparation deadline. That
does not establish avatar/GPT-Live startup within a real incoming deadline.
The constrained run stopped at the geometry assertion; its later terminal-event
checks did not run. Final teardown still removed its room. No rehearsal rooms
remained, and the working demo's readiness, idle state, geometry and UI asset
were unchanged. Keep the failed constrained result; do not promise fixed received
resolution from a bitrate setting. Source size and delivered size differ.

## Actual-model startup screen, December 1

One subsequent isolated call used the actual resident AvatarForever renderer,
GPT-Live 1.1/Marin, the Node BYOR callback and the deployed private backend. Five
narrow patches preserved the deployment's separate cleanup fixes. The call ran
on alternate loopback ports; no FaceTime line was migrated. This is a short
readiness result, not a handset, weak-network or long-call qualification.

| Measurement | Observed result, one call |
| --- | --- |
| Prepare callback, including the test Node process startup | **2.782 s**, inside the 3.5 s screen |
| Received generated video | **640x480**, 809 frames, **23.98 FPS** |
| Largest received video arrival gap | **286 ms** |
| Generated-video holds | **9 held frames**, maximum **280 ms**, with 9 speech-underflow frames reported |
| Spoken documentation answer | Independently transcribed from received PCM; correctly states one caller and the 30-second queue reservation |
| Scheduled question end to first answer utterance | Approximately **2.85 s**, from the injected fixture schedule and decoded PCM observations |
| Teardown | Journal closed, worker/room cleanup complete, renderer lease released |

Readiness required decoded media and a healthy speech connection. No greeting,
reference-image substitution, model change or reduced deadline requirement was
introduced. The second, longer-budget diagnostic was not needed and did not run.
Actual per-frame microphone send timestamps were not recorded in this screen;
the 2.85 s estimate can include sender scheduling/queue error. The answer onset is
not an exact first-factual-word timestamp or phone playout measurement.
No matched relay control ran, so this call does not establish
a causal response-time improvement. The hold remains a playback failure to address.

Next: prepare standby enrollment and a reversible, idle-line inbound trial.
Actual central incoming calls require temporary activation of that binding;
they cannot qualify a line migration while all calls still route to the old
connector. Keep the existing relay until a test window with a caller is available,
then verify two inbound calls and cleanup before retaining the new route. The
remaining phone, interruption, retrieval and long-call visual/playback checks,
including the earlier constrained-resolution failure, still stand. Evidence and
exact source/launch rollback are retained privately under `byor-model-20261201/`;
credentials and recordings are not repository assets.

## Ownership and safety boundaries

`facetime/byor-handler.mjs` implements the pinned Chert beta.22 callbacks.
`facetime_runtime` owns their private HTTP implementation inside the existing
demo process. It shares the existing session-manager reservation lock and GPU
slot with browser calls. It does not create a second admission pool.

- Before startup, a private SQLite journal records the operation and binds its
  session/room. An OS lock permits only one owner process for that journal.
- Preparation respects the supplied budget. Decoded nonblank video and valid
  audio, including caller-first silence, are required for readiness. Exactly one
  eligible avatar audio publication is checked. No greeting is injected.
- Only a scoped bridge token is returned. Its microphone/camera grants reflect
  the requested media; it is not a management credential. Tokens are not saved
  in the ownership journal.
- Unknown reads preserve an active call. Explicit cancellation or authoritative
  terminal events trigger cleanup of only the journal-bound resources.
- Cleanup checks tasks, voice connection, renderer session/process, RTC
  connections and room absence. An ended flag or HTTP success is insufficient.
  Unverified cleanup blocks another caller.
- The API rejects browser origins, wrong project IDs and missing configuration
  credentials. The public gateway does not expose these routes.

**Restart handling:** before preparation, the journal now captures the existing
application/renderer process identities and room-service authority. The renderer
reservation must use that same resident worker; it cannot silently cold-start a
replacement. On the same Linux boot, explicit cancellation/terminal recovery first
proves the old application exited, then retires only its recorded renderer child
and verifies the exact room is absent. Unknown active-call reads do neither.
This covers crashes before and after session binding. The identity includes PID,
start time, UID, kernel boot and PID namespace. Signaling uses a pinned process
descriptor, never a bare PID that could have been recycled.

Actual CPU-child crash tests pass on the host, including a child ignoring TERM
and requiring KILL. A separate real LiveKit room test removed the owned room and
preserved an unrelated control room. These are process/room recovery evidence,
not actual CUDA-worker recovery or physical-call qualification. The deployed uv
Python lacks the standard pidfd helpers; a fallback uses the host-verified Linux
x86_64 syscall numbers. Native Python helpers remain preferred when available.

Legacy journals without receipts, changed hosts/boots/namespaces, unreadable
process information and failed cleanup remain quarantined. Do not delete/reset
either journal to bypass this condition. They require explicit operator review;
there is no unconditional "force clean" operation. See the
[pidfd signaling contract](https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html),
[process identity fields](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)
and [exit detection](https://man7.org/linux/man-pages/man2/pidfd_open.2.html).

## Configuration for an isolated private trial

These settings are inactive unless explicitly supplied. Keep the backend bound
to loopback or behind its existing private transport, not the public gateway.
Use a dedicated directory owned by the service user with mode 700 on Linux:

```sh
CHERT_BYOR_STATE_DIR=/absolute/private/avatar-byor-owner
CHERT_BYOR_PROJECT_ID=YOUR_CHERT_PROJECT_ID
```

The existing private avatar configuration must already be enabled. The callback
process uses these server-side settings:

```sh
CHERT_AVATAR_ORIGIN=http://127.0.0.1:18837
CHERT_AVATAR_CONFIG_TOKEN=YOUR_PRIVATE_CONFIGURATION_TOKEN
CHERT_VIDEO_PROFILE=standard
# Optional: otherwise use the existing per-line character default.
CHERT_CHARACTER_ID=maya
```

Use an actual secret manager or ignored private environment file. Do not put the
token in command arguments, browser code, logs, Git or the callback body. Remote
HTTP origins are rejected; use HTTPS or an SSH tunnel. Keep the callback module,
character override and video profile fixed while operations remain unfinished,
including during recovery. Application and connector journals are separate.

The installed beta.22 CLI accepts a compiled `.mjs` handler directly. For standby
enrollment, initialize a **fresh**, separate connector config/state:

```sh
cd facetime
npm ci
npx --no-install chert init --non-interactive --mode byor \
  --config /absolute/private/chert-byor.json \
  --state-dir /absolute/private/chert-byor-connector \
  --handler-module /absolute/immutable-release/facetime/byor-handler.mjs \
  --handler-id avatarforever-gpt-live-v1
```

Do not reuse the existing create-room journal. Enrollment creates a standby
binding; activation changes routing for new calls and must wait until the line
is idle and the old connector has released it. Manual enrollment needs an
owner/admin user access token and the pilot relay origin. The current manual
commands do not consume the saved `chert login` session, and a project API key is
not a substitute. Inject the access token privately into the management shell
only. Follow the pinned CLI's enrollment procedure,
[manual enrollment guide](https://docs.trychert.com/facetime-cli/manual-enrollment)
and [Chert BYOR documentation](https://docs.trychert.com/facetime-cli/byor). A config
check is not a completed call test. Retain the old connector configuration and
source release for rollback; drain and verify BYOR cleanup before returning the
line to that connector. A transport welcome or synthetic callback invocation is
not central incoming-call acceptance. With no phone available, leave this gate
pending rather than repeatedly dispatching a synthetic call. No command here
automatically switches the live line.

### Enrollment prerequisite check, December 2

The authorized project dashboard is accessible. Its line is currently configured
for **Fill** framing and **Video ready** dismissal of the connecting screen.
The routing menu exposes Auto answer, Your webhook, Agent decides and Reject
calls; it does not expose standby connector enrollment. These selections were
read without changing them. The displayed webhook policy is not proof that a
particular CLI connector binding is active or absent.

The running connector's saved sign-in is an unexpired, project-scoped credential
with `kind: cli`. It is not the owner/admin user session required by the manual
flow. No user access token or custom relay override was present in the inspected
connector environment. The installed package has a default relay address, but
that alone does not establish the approved relay for a BYOR pilot.

The [current manual enrollment guide](https://docs.trychert.com/facetime-cli/manual-enrollment.md)
explicitly places this flow outside self-serve setup. An owner/admin must arrange
the manual session and confirm the pilot relay before enrollment can proceed.
Keep the token out of chat, command arguments, Git and application runtime
environments; supply it only to the private management process. Do not extract a
dashboard browser session or replace the running connector's saved sign-in.

Resume in this order:

1. Use the arranged management session for read-only project, line and binding
   listings. Confirm the sole intended line, existing binding and generation.
2. Enroll the already prepared BYOR handler using fresh private config and
   credential paths. If the response or file save is uncertain, inspect bindings
   before retrying. Require the returned state to be `standby`.
3. Complete the guarded backend-owner deployment and non-allocating connector
   check before activation. The serving `/api/facetime/byor/health` route is still
   absent; the isolated model screen did not install it permanently.
4. Keep activation pending for the previously deferred caller test window. Then
   follow the two-call, cleanup and rollback checks above. A standby welcome
   cannot replace incoming-call or phone-quality acceptance.

The private demo remained ready and idle during this check. No new binding,
credential, API key, line mutation, service restart or model call was created.
The access handoff is pending; enrollment is not complete.

## Verification

Default local tests use fakes and no paid services:

```sh
python -m pytest facetime_runtime -q
node --test facetime/test.mjs facetime/byor.test.mjs
```

The real-room test is explicitly opt-in. Run it in an isolated checkout/process,
with `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` supplied privately:

```sh
RUN_BYOR_LIVEKIT_TESTS=1 python -m pytest facetime_runtime/test_livekit.py -q
```

It uses synthetic audio/video and real LiveKit network traffic. It never starts
the GPU or speech provider. The constrained full-resolution assertion currently
fails and is intentionally retained. Do not rerun it unchanged to seek a pass.

The Node callback also passed a real loopback HTTP round trip to the Python owner
with synthetic resource owners, including duplicate prepare/recovery/terminal
requests. This verifies the callback boundary, not central Chert acceptance.
The pinned beta.22 CLI initialized a separate ignored config and recognized the
handler. `check` reported `check_incomplete`, unconfigured transport, unknown
health and admission disabled; this was not enrollment or readiness approval.

Remaining gates: readiness and lifecycle under the actual central incoming-call
deadline, two complete private inbound calls, received
speech/interruption/camera/retrieval checks, and the original long visual/playback
and physical-phone checks. The isolated 3.5-second actual-model startup screen
above is complete; it does not establish central inbound acceptance. This
implementation does not solve visual drift, chunk accumulation, Apple network
adaptation or model stalls.
