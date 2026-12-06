# Private sync probes

These are diagnostic fixtures, not a FaceTime connector. They publish no call to
a person. The `sync-*` fixtures use no model/API inference. Production services
are never stopped by these probes.

Run on Linux with the repository's Python environment and `npm ci` installed
in `facetime/`. Supply credentials privately through the process environment or
`facetime/.env.local`. Results default to ignored `.cache/sync-probes/`.

```sh
python facetime/probes/sync-run.py --label baseline-unique-name --seconds 120
python facetime/probes/sync-analyze.py .cache/sync-probes/baseline-unique-name.json
```

Use `--app /private/installed/facetime` for a separate deployed app and `--node`
for a Node executable outside PATH. `--output-dir` selects a private result
folder. `--candidate --candidate-app /private/candidate/facetime` imports a
candidate's media code and enables timing metadata. Dependency versions must
match. For a different Python publisher use `--candidate-python-root` with
`--paired`. No production service is restarted by these scripts.

Add `--no-forward-timing` to test ordinary metadata behavior. `--interrupt`
cancels the fourth marker and requires at least 20 seconds. Each label must be
new; results are never overwritten. Runs are bounded to 10–300 seconds.

Room names are generated internally with a private UUID. Never modify this tool
to accept a production room name. Output includes full source/receiver timing
and sanitized stats in private JSON. The observer saves evidence before cleanup
and tries to disconnect and delete its rooms even when a run fails. Read the
exit code and `errors`, not just whether a JSON exists. A missing/ambiguous
non-cancelled marker fails the run.

Offsets use `audio arrival − video arrival`: positive is video ahead. Direct and
relay observers share a process clock. They do not measure the Mac's virtual
devices, FaceTime encoding or the phone speaker/display. A passing fixture is
not approval to change production timing.

See [results and limitations](../../docs/avatar-experiment-log.md).

## Real-model direct-room probe

`pool-call.mjs` uses the real GPU and voice backend and can incur provider charges.
It creates a private room, a silent control participant and a synthetic caller.
It exercises `startSession`, the shared admission queue, optional waiting media,
the direct worker or existing relay, and teardown. It never accepts a production
room name. Run each caller in a separate Node process with the app's pinned
dependencies and privately supplied LiveKit/configuration credentials.

Required environment: `PROBE_APP` (prepared app directory), `PROBE_OUT` (new
private result prefix), and the existing backend/LiveKit environment.
`PROBE_DIRECT=1` selects direct publication. `PROBE_SECONDS` is bounded to 15–300.
Optional `PROBE_PCM` is 48 kHz mono signed 16-bit PCM; `PROBE_INPUT_SAMPLES` stops
input at a known speech endpoint. Without input, the probe requests a greeting.
Touch `<prefix>.stop` for graceful early teardown. Keep all results ignored by Git.
`PROBE_INTERRUPT=1` requests a session cancellation after at least 600 ms of
decoded speech and records remaining received audio and old frame IDs. This is
an HTTP cancellation fixture, not a microphone/VAD interruption measurement.
The probe saves received 48 kHz PCM alongside its private JSON for content review.

Results separate greeting/startup from input-end-to-first-audible decoded output.
The latter includes the private caller's LiveKit transport, but excludes the
native FaceTime bridge, Apple transport and phone playback. Inspect reply text
for relevance: an energy threshold does not prove a meaningful answer. The
probe requires audible output, at least 200 frames at 512×384, successful cleanup
and preservation of its controller-owned room. It is not a lip-sync acceptance
test and cannot qualify phone behavior.

## Recorded phone playback and isolated diagnostic agent

`phone_capture.py` analyzes a local recording of the existing binary flash/tone
fixture. Unlike room-arrival telemetry, it observes the captured screen/audio
timeline. It preserves a common container PTS origin, reports measurement
uncertainty, rejects missing or repeated markers, and never labels a result as
phone-qualified automatically. It requires FFmpeg/ffprobe and NumPy; no API keys.

```sh
python facetime/probes/phone_capture.py /private/phone-recording.mp4 \
  --roi 20,180,1040,780 --markers 19 --output /private/phone-offsets.json
```

The ROI above is only an example: use the **full 4:3 marker rectangle** in the
encoded recording's pixels, excluding the FaceTime UI. Automatic video rotation
is disabled to keep crop coordinates explicit. Use `--mirror` only if the
recorded marker is actually mirrored. Keep the phone and capture framing fixed.
Positive offsets mean video appears before audio; negative offsets mean audio
comes first. Inspect the recording and marker matches, not just its median.

Verify that the recording includes the call's tones. If it does not, another
device can record the screen and speaker together. Recording-device skew is an
additional uncertainty; use a reference capture before attributing all of the
offset to FaceTime. Marker alignment does not prove articulation quality or
meaningful-answer latency. Captures and output JSON stay private/ignored.

`phone-fixture-agent.mjs` is a **separate, disabled diagnostic entry**, named
`chert-avatar-sync-check`. It uses standard Chert login/dev ownership. It publishes
512×384/24 FPS media containing 19 numbered binary markers and matching tones over
60 seconds, then ends. It does not allocate a GPU, call the voice provider or
modify the ordinary demo entry. The normal demo's greeting remains off.

For a scheduled test window or separate test line, from the configured app
directory with its existing dependency installation and private environment:

```sh
CHERT_PHONE_FIXTURE=1 node --env-file=.env.local /path/to/facetime/probes/phone-fixture-agent.mjs start
# In a second terminal, after the normal connector has released this test line:
npx --no-install chert dev --agent chert-avatar-sync-check --env-file .env.local
```

Use the existing `chert login` session, or log in normally if needed. Do not run
two connectors for the same occupied line. This task stages the entry but does
not switch the live line or initiate a FaceTime call. Once the caller joins, the
fixture waits for `chert_bridge_ready`; it fails closed after 30 seconds without
readiness. Stop/release the diagnostic connector before restoring the ordinary
agent. A new queue/session implementation is not introduced by this fixture.

Tests cover binary/tone correspondence, bounded duration, immediate source
cancellation, missing/ambiguous marker rejection, and compressed captures with
known ±250 ms audio offsets and a nonzero common timestamp origin. The installed
host SDK entry/import check passes. Managed-native selection, actual bridge
readiness, physical playback and live teardown still require the phone trial.
