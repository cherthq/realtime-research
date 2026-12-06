# V1 release checklist

Updated December 6, 2026. The source is available for testing; phone latency,
lip-sync and long-call visual stability have not passed release acceptance.
The [experiment log](avatar-experiment-log.md) records completed and rejected
work. The [repair specification](facetime-repair-plan.md) owns technical gates.

## Preserve the working path

- Hosted GPT-Live speech, the existing AvatarForever model and synchronized audio.
- Standard `chert login` / `chert dev` ownership; relay transport by default.
- 512×384 uncropped 4:3, a 24 FPS publication cap and caller-first behavior.
- One call per GPU, two slots in the deployed pool, FIFO queue and five-minute calls.
- Private credentials, ten approved public portraits and an exact idle rollback.

## Before release

1. Pin the source revision, models, dependencies, settings and hardware. Check
   character import/revision/selection using the [guide](../facetime/characters.md).
2. Run CPU and Node regressions, build the web app and inspect the public tree.
   Exercise normal replies, pauses, interruptions, tools, camera and reconnects.
3. Repeat matched real-renderer receiver trials. Preserve words and pause timing;
   fail new speech underflows, increasing backlog or replacement-onset loss.
4. Instrument the managed bridge using the [native handoff](facetime-native-timing-handoff.md).
   Keep direct/paired publishers disabled until their continuity failures change.
5. Run the [phone rehearsal](v1-phone-rehearsal.md). Require measured synchronized
   playback and actual meaningful-answer latency before claiming improvement.
6. Verify two calls, a queued third caller, cancelled waiting, the 300-second
   active-call clock and cleanup. Queue capacity does not increase line capacity.
7. Review a full call for identity, clothing, background, exposure, gaze, idle
   mouth and first-word articulation. Tests and FPS do not replace visual review.
8. Drain calls, install only an accepted candidate and retain the previous source,
   settings and weights. Recheck readiness and one call; roll back on regression.

## Experimental branches

The direct-room/paired transport, continuous PCM reserve, shadow VAD and bounded
output recovery are research paths with explicit switches. Their test coverage
does not make them release defaults. New training needs qualified paired visual
targets; OpenYap audio cannot provide facial supervision. Further GPU rental or
native bridge changes require their own deployment decision.
