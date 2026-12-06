# Native FaceTime timing handoff

Prepared December 4, 2026. **Draft, not sent.** No keys, private call media or
caller identities are included here.

Access status: the user will ask Gary for the managed bridge repository or Mac
host. It has not yet been supplied. The saved GitHub login returned HTTP 401.
Linux/CLI access is working and is not a substitute for native device access.

The caller reports the avatar's mouth moving before its voice, slow replies and
slow interruption. Our private marker tests match all markers but cannot observe
the managed Mac's virtual devices, FaceTime's outgoing buffers or the phone's
display/speaker. The standard CLI remains the call owner.

The later [paired-handoff qualification](avatar-experiment-log.md)
matched 99 markers over five minutes at 56.9 ms absolute p95 server-arrival
offset. Its explicit HTTP cut left 67 ms of old video and 126 ms of voiced audio
at a private receiver. This faster path is **not deployed** because real-renderer
speech continuity failed. These findings narrow our source-side work but do not
clear or blame the native bridge. Correlated device timestamps are still needed.

## One correlated measurement we need

Run the existing fixed-marker fixture through the actual managed bridge, then
record the receiving phone's screen and speaker together. Use a diagnostic call
ID, not caller identity. Capture the following on monotonic clocks and document
any clock-domain conversion and its uncertainty:

| Boundary | Fields |
| --- | --- |
| Native room ingress | decoded audio sample interval/rate, video frame ID and source timestamp, receipt times, concealment/acceleration/inserted samples |
| Native audio output | enqueue, device-start and render timestamps; queued samples; sample counter/host-clock mapping; reported downstream device latency if available |
| Native video output | enqueue and presentation timestamps; frame ID; hold/drop reason; the corresponding audio interval |
| Interruption | cancel received, pending audio/video invalidated, last old audio rendered, first permitted replacement sample/frame |
| Startup | call accepted, room joined, tracks subscribed, devices ready, first actual audio/video, silence-watchdog event and reason |

An enqueue timestamp or successful track publication must not be labelled phone
playback. If the native path uses AVAudioEngine, inspect the applicable device
presentation latency; first confirm the implementation rather than assuming that
engine. Avoid imposing a fixed offset until the native audio/video clocks are
measured together.

## Required behavior

- One presentation timeline for paired audio/video. Drop or hold video relative
  to the audio sample actually being presented, without skipping voiced PCM.
- On cancellation, clear both native queues and reject obsolete media at the
  device boundary. Preserve the beginning of the replacement response.
- Caller-first mode must tolerate an intentional quiet connection without a
  forced greeting or a ten-second outgoing-speech requirement.
- Keep CLI lifecycle, authenticated room ownership and cleanup. Do not replace
  the standard login/dev flow with an unmanaged second publisher.

The prepared probes are in `facetime/probes/`. Private host evidence is under
`runs/facetime-repair-20261204/`; share only a reviewed, sanitized export. No native
change or physical-phone result is claimed by this document.
