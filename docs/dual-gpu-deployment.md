# Two-GPU admission and migration

The two-H100 deployment uses one isolated AvatarForever process per GPU. A single
HTTP router assigns a call to one worker and keeps every session request on that
worker. Audio/video still travel over LiveKit; the router adds no media hop.

Both browser and standard Chert CLI calls enter the same pool. The existing
GPT-Live voice, trained two-step renderer, 512×384 uncropped framing, caption
overlay, and 24 FPS publication cap are retained.

## Admission

- Two active calls maximum, with one renderer lease per GPU.
- Further callers join a FIFO queue. A browser offer lasts 30 seconds; its ticket
  expires after 90 seconds without a heartbeat. The queue holds at most 100 places.
- Calls have a 300-second server limit beginning when the caller connects.
  Waiting and renderer setup do not count. Interruptions and reconnects do not
  restart the timer. This is a per-call limit, not an authenticated-person quota.
- A slot is available only after its backend has finished cleanup and reports a
  warm, unleased renderer. A disconnected HTTP request cannot release it early.
- Start receipts and worker assignments persist in a private SQLite database.
  An uncertain start is recovered on its original worker, never retried on a
  second GPU. The worker order must not change for an existing routing database.
- Queue tickets are private random bearer values. Each active call retains its
  own separate session key; tickets do not authorize another call's controls.
- Waiting positions are in memory. After a router restart, waiting visitors
  rejoin; existing call routes and uncertain start receipts survive.

FaceTime waiting media is a CPU-rendered card and a locally cached announcement.
It does not reserve a renderer or keep an open voice-model session. The agent
polls until admitted and then removes the waiting tracks before forwarding the
avatar's tracks. A hangup cancels its pending place. This applies after Chert has
admitted the phone call: GPU capacity does not increase a FaceTime line's own
concurrent-call allowance.

## Run the router

Start two existing backend instances with `CUDA_VISIBLE_DEVICES=0` and `1`,
different loopback ports, `CHERT_RUNTIME_SLOT=gpu0` / `gpu1`, and
`SESSION_LIMIT_SECONDS=300`. Use separate compiler caches, and keep the same
portrait/configuration store. Call recording ownership is scoped to the worker,
so restarting one worker does not mark the other's recording interrupted.

```bash
python -m realtime.multi_gpu_gateway \
  --worker http://127.0.0.1:18847 \
  --worker http://127.0.0.1:18848 \
  --database /private/chert-router/admission.sqlite3 \
  --port 18837 \
  --origin https://your-demo.example
```

Run one router process. The CLI enforces an exclusive lock on its database. Its
directory, database and credentials must remain private. If the backends use a
demo access token, supply the same `DEMO_ACCESS_TOKEN` privately to the router.
Terminate HTTPS in front of it; worker ports remain loopback-only.

Set `CHERT_AVATAR_ORIGIN` to the router in the FaceTime agent environment. Keep
`chert login` / `chert dev` ownership of the line; do not create another public
connector or switch to the unqualified direct media path. `CHERT_QUEUE_MEDIA_DIR`
must point to the prepared private 48 kHz mono PCM announcement (`waiting.s16le`)
and 512×384 RGB waiting cards (`position-0.rgb` through `position-100.rgb`).
`CHERT_AGENT_NAME` allows an isolated named-agent canary; normal operation keeps
`chert-avatar-live`.

The opt-in [direct-room candidate](avatar-experiment-log.md) now uses
this same admission database and FIFO queue. It requires private configuration
authorization, preserves CLI room ownership, and retires waiting tracks before
the GPU publishes. It remains a candidate: the speech-continuity and phone
acceptance gates must pass before changing the public transport.

## Verification and rollback

Local checks cover concurrent admission, FIFO promotion, lease fencing during
cleanup, lost start responses, router restart, session authorization, cancelled
waiting callers, recording ownership, and the five-minute clock.

Migration qualification must additionally check two simultaneous real GPU calls,
third-caller promotion, audible output and 4:3 video, five-minute disconnection,
standard named-agent waiting-to-call transition, and both workers returning idle.
These are server/LiveKit checks. Phone playback, lip-sync and native bridge
track replacement still require a handset test.

The old host is kept intact until those checks pass and the new connector is
warm. Cutover first drains the old CLI and switches the HTTPS tunnel, with exact
private launch receipts available for rollback. Only after successful cutover
are the old demo's GPU processes stopped. No source models or datasets are deleted.

Large historical runs and datasets copy directly between hosts, separately from
the serving runtime. The migration is not complete merely because the new demo
is live: remaining transfers, critical hashes, transfer-key revocation and final
GPU ownership checks must be recorded in the private migration report.

## December 3 deployment results

- Two simultaneous real calls received about 24 FPS each at 512×384, with
  audible output and no receiver errors in the qualification window.
- Third-caller FIFO admission and the standard named agent's waiting-media to
  live-media transition passed. Both slots returned idle after cleanup.
- The 300-second limit ended a real call with `session_limit`; receiver
  disconnection followed at 307.7 seconds including teardown.
- Standard CLI readiness passed and the new host has one connected line binding.
  The local preview uses the new host; the older public website DNS is unchanged.
- The archive inventory has no missing files, all ten Python environments start,
  and model/adapter plus sampled dataset hashes match. Source files remain on the
  old host, whose demo GPU allocation is now zero.

Private launch receipts, service units, rollback copies and test reports live in
an access-restricted migration directory on the destination host. The old named tunnel must remain
stopped/disabled while its migrated connector runs, to avoid duplicate routing.
Rollback requires an idle new pool and a free old GPU: drain the new CLI/tunnel,
restore the old private backend/companion launches, wait for warm-up, and then
restore the old agent/CLI/tunnel. Do not stop unrelated work on the old GPU.

Phone playback, native FaceTime queue track replacement, latency and lip-sync
still need a handset check. The measured results do not establish an improvement
in those areas. The existing FaceTime line's admission and remaining minutes are
separate from the two-GPU pool capacity.
