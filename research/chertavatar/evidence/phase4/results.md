## Phase 4 · one H100, offline replays

**Reusing exact results made the checkpoint renderer 2.06× as fast.** The first reply sound came at 3.26 s with a cached opening. A faster first picture alone cannot remove the wait for speech.

Median times in ms. Each row compares matched inputs within one study.

| Measurement | Pairs | Control → trial | Earlier / same / later |
| --- | ---: | ---: | ---: |
| Exact reuse, 32 ticks | 158 | 1,026.53 → 497.77 | 158 / 0 / 0 |
| Cached opening, first listening packet | 24 | 414.30 → 0.92 | 24 / 0 / 0 |
| Cached opening, first voiced sample | 24 | 3,260.00 → 3,260.00 | 0 / 24 / 0 |
| Shorter quiet intervals, first voiced sample | 48 | 3,260.00 → 3,180.00 | 26 / 22 / 0 |

Shorter quiet intervals moved the marked answer earlier on 18/32 replays. The median window went from 3,740–3,860 to 3,700–3,820 ms. The p95 changed from 4,336–4,456 to 4,256–4,376 ms. The 32 replays cover two responses. Search has no answer mark. These times end at a simulated receiver. A timing gain still requires visual continuity and safe interruption.

On 64 starts outside the development portraits, the 512 × 384 four-step and two-step split renderers took 897 and 494 ms per block. The split retained 82% of shoulder displacement and changed the number of missed ending samples by +9.

### Can we start with 760 ms of speech instead of 920?

| 32 matched starts each | ms/block | Active misses | Shoulder at 320 ms | Quality and timing | Modeled mean gain, ms | Later / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 495 → 827 | 8 → 8 | 91.1% | Pass | 347 | 0 |
| New seed and starts | 492 → 821 | 5 → 9 | 93.4% | Fail | 387 | 0 |

Eight frames per commit versus 16. The last two columns assume future knowledge of arrivals, p95 service and 160 ms to hand off. They are estimates on the same 24 turns, with no playback measurement. Both panels must pass with at least 200 ms estimated mean gain and no later cases to advance to a paced test.

### Speed and quality at 768 × 512

| Split renderer | Compute ticks/s | Timing | Quality vs four steps |
| --- | ---: | --- | --- |
| primary | 39.37 | Pass | Fail |
| repeat | 39.35 | Pass | Fail |

This calculation excludes rests. The continuous test below includes release delay.

| Continuous test | Requests | p95 ms | Over 640 ms | Result |
| --- | ---: | ---: | ---: | --- |
| 512 × 384 | 128 | 280.6 | 0 | Pass |
| 640 × 480 | 128 | 431.0 | 0 | Pass |
| 768 × 512 | 128 | 547.1 | 0 | Pass |

These are renderer tests. They do not measure phone delivery or establish a benchmark rank.

[Decisions and limitations](../../PHASE4.md) · [Reproduce the numbers](../../phase4/README.md)
