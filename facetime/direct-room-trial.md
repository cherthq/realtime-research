# Direct-room FaceTime investigation

December 1, 2026. This is a private transport candidate, not the deployed route.
Keep the existing named agent and connector until preparation, recovery and
media checks pass. GPU rental and local speech models remain deferred.

## What the current adapter does

`agent.mjs` starts a session on the private preview, joins that session's room,
and calls `forwardTracks` in both directions. `media.mjs` reads decoded frames
and republishes them through new audio/video sources. Avatar output therefore
undergoes an additional encode and network hop before reaching Chert's bridge.
Caller audio and camera frames take the reverse route.

The proposed path lets Chert's bridge join the avatar's existing room. It retains
the current renderer, GPT-Live, synchronized publication, camera tools, retrieval,
character pinning and single-call admission. It does not merge models or change
their native chunk sizes. FaceTime still controls the final phone connection.

```text
Current: avatar room <-> Node decode/republish <-> Chert room <-> FaceTime
Candidate: avatar room <-> Chert bridge <-> FaceTime
```

Chert documents this through its [BYOR application callbacks](https://docs.trychert.com/facetime-cli/byor)
and [room/token contract](https://docs.trychert.com/facetime/bring-your-own-room).
The installed `@trychert/facetime` version `0.1.0-beta.22` exports that contract.
No package upgrade is needed merely to investigate it.

## What must change before a live trial

1. **Keep one owner for session admission.** The backend must reserve the existing
   GPU lease and pin the character once. Persist the Chert operation ID and a
   payload fingerprint before creation. A duplicate request must retrieve the
   same operation; conflicting call, line, media or character data must fail.
   Recovery must never issue another creation request.
2. **Make cancellation and cleanup inspectable.** Current `StartReceipts` are
   intentionally process-local, and `SessionManager` records cleanup errors.
   A missing receipt after restart, a closed HTTP connection, or an `ended`
   flag alone cannot prove that preparation stopped and resources disappeared.
   Keep uncertain operations blocking admission until the owner can verify
   settlement and teardown. Retain retries for failed cleanup.
3. **Return ready only after actual media readiness.** Respect the callback's
   abort signal and remaining deadline. Confirm the selected session's voice
   connection and published usable audio; for video calls also require fresh
   decoded video from the sole expected avatar publisher. A connected room or
   successful HTTP start is not enough. Keep caller-first behavior; readiness
   must not introduce a greeting. Decline a cold or late preparation and clean
   up its eventual result rather than accepting before it is ready.
4. **Issue only scoped credentials.** Return a fresh, short-lived bridge token
   for the exact room, distinct from the avatar identity. Keep API keys, session
   cleanup keys and management credentials private. The current worker consumes
   participant `browser`; either deliberately assign that identity to this call's
   bridge or introduce a trusted per-call identity field with matching tests.
   Do not broaden subscriptions to arbitrary participants.
5. **Keep active-call recovery non-destructive.** Routine reconciliation can run
   during a healthy call. Preserve it unless authoritative termination or an
   applicable cancellation requires teardown. Idempotently acknowledge lifecycle
   events only after durable processing. `settled` and `cleanup: clean` describe
   different facts.
6. **Retain current media choices.** Audio-only calls must remain audio-only.
   Verify caller-camera source/mute/unpublish behavior and fresh vision evidence.
   Transfer the optional video publication profile to the originating publisher
   if that profile is used; bypassing `media.mjs` would otherwise bypass its
   constrained encoding settings. Keep the browser's default unchanged and crop
   only at the native FaceTime bridge.

These application-specific requirements guided the opt-in implementation
described below. They are not guarantees of the deployed relay. In particular,
the relay's `startSession` helper's 20-second HTTP timeout is not a valid
replacement for the shorter callback deadline.

## Integration and acceptance sequence

The opt-in [application owner and callback](byor.md) now exist. Unit/fault tests
and an isolated synthetic room rehearsal have run; the constrained profile failed
the full-resolution receive assertion. The standard relay remains deployed.
Same-boot crash recovery now has isolated CPU-process and real-room evidence.
One actual-model startup screen subsequently returned ready in 2.782 seconds,
delivered a correct spoken documentation answer at 640x480/23.98 FPS, and verified
owned-session cleanup. That isolated screen still recorded a 280 ms generated
frame hold. Central inbound acceptance, a real handset and long-call quality
remain unqualified; see the [actual-model result](byor.md#actual-model-startup-screen-december-1).

- Implement an opt-in application session owner and BYOR callback module. Keep
  the current named-agent path as the rollback. Do not silently switch modes or
  fall back to a second session after an uncertain preparation.
- Run fault tests with injected owners: duplicate/conflicting requests, timeout
  before and after allocation, late success, process restart, failed deletion,
  repeated terminal events, active reconciliation and a competing browser call.
  Unknown cleanup must remain unknown, not pass as absence.
- Rehearse the callback against isolated LiveKit rooms using synthetic media,
  including both media directions and camera mute/rejoin. Do not allocate an
  avatar just to prove the callback's storage and lifecycle behavior.
- Only then run a bounded private model call at the current geometry and 24 FPS
  cap. Check first usable media within the actual preparation deadline, complete
  speech, interruption, pinned character/voice, camera and retrieval. Measure
  useful reply onset at the receiver. Transport savings are not model-response
  savings, and synthetic tones are not a lip-sync test.
- Move the line to a fresh BYOR binding/state directory only while idle, after
  verifying the previous connector has released it. Keep the old configuration
  intact for rollback. Do not reuse a create-room ownership journal in BYOR mode.
- Verify two complete inbound calls and cleanup, then the same-phone standard/
  constrained comparison. Keep the existing long-call visual and playback gates.

The current create-room adapter pins its dispatched participant, audio track and
ownership nonce. Forwarding another participant server-side is not automatically
a drop-in replacement for that contract. BYOR is the documented application-owned
route; a LiveKit forwarding API's existence alone would not qualify a migration.

## Limits of the transport screen

The corrected three-pair screen passed its predeclared transport criterion:

| Pair | Same-frame video saving, median | Audio-marker saving, median | Face luma PSNR advantage |
| --- | --- | --- | --- |
| 1 | 81.0 ms | 129.9 ms | 4.33 dB |
| 2 | 68.1 ms | 150.4 ms | 4.33 dB |
| 3 | 64.5 ms | 160.2 ms | 4.34 dB |

This supports implementing the opt-in owner and callbacks. It does not qualify a
live switch. The direct-path samples are numerically closer to the source; the
two reviewed full-size grayscale snapshots look similar. Do not translate the
PSNR difference into an unmeasured claim about perceived phone quality.

The private screen uses one already recorded 640x480 clip at 24 FPS, synthetic
audio markers and the current unmodified relay. Both receiver paths run on the
existing host and share a monotonic clock. Frame IDs survive encoding, allowing
same-frame comparisons. It uses no GPU rendering, GPT-Live session or real call.

Default relay encoder settings are retained, so this is the actual route
comparison, not a controlled codec/bitrate experiment. Face-region luma PSNR does
not measure subjective likeness, colour drift or lip-sync. Synthetic audio
markers measure receive-frame completion with 20 ms framing, not acoustic output
from a phone. No conclusion about weak Wi-Fi follows from this clean-network test.
The 350-frame fixture repeats within each 24-second run. Its scene transitions
are shared by both paths; maximum receive gaps are not production-stall counts.

The initial harness saved screenshots during capture. Preserve it as preliminary
and superseded: that observer work could add pauses and alter jitter buffering.
The corrected harness copies bounded frames during capture and performs ID
decoding, image scoring and saving after disconnection. Its results and hashes
belong in the [progress log](../docs/avatar-experiment-log.md); do not present the
initial timings as the final comparison.

[Caller-video requirements](https://docs.trychert.com/facetime/audio-video)
remain separate from agent-video readiness. A direct connection does not by
itself enable a missing caller-camera capability or prevent Apple's adaptation.
