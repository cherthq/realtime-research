# Realtime avatar work plan

Updated December 6, 2026.

The working path uses GPT-Live speech, AvatarForever video, standard Chert CLI
ownership and relay forwarding. Preserve 512×384 uncropped 4:3, the 24 FPS cap,
two GPU slots, FIFO admission and five-minute active calls. Caller-first is the
default. Publishing code does not deploy experimental settings or certify V1.

1. Follow the [release checklist](docs/v1-call-quality-plan.md).
2. Use the [repair specification](docs/facetime-repair-plan.md) for timing,
   interruption, speech continuity, context and visual acceptance.
3. Coordinate the [native bridge handoff](docs/facetime-native-timing-handoff.md)
   and perform the [phone rehearsal](docs/v1-phone-rehearsal.md).
4. Record results in the single [experiment log](docs/avatar-experiment-log.md).
   Keep raw media, private launch receipts and dataset material outside Git.

Operator guides: [FaceTime](facetime/README.md),
[character commands](facetime/characters.md),
[two-GPU routing](docs/dual-gpu-deployment.md) and
[public deployment](docs/public-demo.md).

Do not repeat rejected experiments without a changed hypothesis, promote a
fixed-media pass over a failed real-renderer trial, or claim handset improvement
without a phone capture. Keep the working deployment and rollback while testing.
