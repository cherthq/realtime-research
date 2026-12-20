# Research decisions

[Measured results](../evidence/phase45/results.md) · [Study design](DESIGN.md) · [Run history](../evidence/phase45/results.tsv)

Each experiment starts with a specific control. The decisions below apply to that use only. We keep failed attempts in the run history even when the next run corrected an implementation error. In the history, `complete` means the job finished and wrote a record. Use this page for the research decision.

## Keep for the next experiment

| Choice | Evidence | Limit |
| --- | --- | --- |
| Four-step graph with exact history reuse | [Whole and split](../evidence/phase45/external_speed.csv) beat their respective eager controls and reproduced all their outputs. | Whole and split have different timing and sound inputs. |
| 512 × 384, 24 FPS display | [Paced tests](../evidence/phase45/paced_half_service.csv) left 82 ms at the worst 512 front packet. | Service through RGB readback only. |
| Four evaluations for movement | [Long sequences](../evidence/phase45/long_ratios.csv) retained more shoulder motion than the two-step adapter did. | [Short clips](../evidence/phase45/seed_effects.csv) also show movement loss for the split. |
| [Independent receiver](SINK.md) | All 6,574 data deadlines met locally across eight five-minute calls and one half-hour check. | One 10 ms audio scheduling overrun. No network or physical playback. |
| Seven audio ticks beyond the packet | [Shorter openings](MIDDLE.md) caused motion loss, excess mouth opening or delivery stalls. | 280 ms of right context remains a cost. |
| Keep the same allocator and validate actual pixels | [Restart trial](RESTART.md) recovered original timing and RGB only under the matching allocator. | Recheck on another host or software version. |

## Conditional uses

| Choice | When to use it | Main risk |
| --- | --- | --- |
| Full prompt bank, one resident bank or staged copies | Use the full bank when it fits. Rematerialize when memory matters. [Staging](OVERLAP.md) with prewarmed extents is a separate higher-resolution trial. | Moving all levels on prompt switch had a 4.23 s outlier. |
| [Packed readback](READBACK.md) and [paired rotations](ROWPACK.md) | For the measured, prewarmed 640 × 480 path. | The best tested margin was only 6.5 ms. |
| [Shared whole-block process](SHARED.md) | For buffered streams with enough known sound and prepared openings. | Two simultaneous split streams would require different scheduling or more compute. |
| [640 × 480](SIZE_REPEAT.md) | For evaluating detail offline. | Repeated across four seeds, the middle-scale shoulder movement rate was 87% of the 512 result. Idle opening was inconclusive. |
| [Exclude warmed objects from later Python scans](HEAP.md) | Only in a clean process after model warm-up and before any user state is loaded. | Both mixed burst tests cleared all deadlines. In [continuous single calls](TAIL.md), late reads rose from one to three across eight pairs. This failed the audio check. Retained cycles and sustained capacity remain open questions. |
| [Unheard speech replacement](REPAIR_CHECKS.md) | Study the second packet separately when the next task is listening. | The first packet needs additional state repair. A lower lip error can accompany an abrupt head movement. |

## Do not adopt

| Idea | Reason to stop |
| --- | --- |
| [Share sound features across noise levels](METHOD.md#two-shortcuts-we-ruled-out) | A short local error compounded across a rollout. |
| [Change eye steering](EYES.md) or [push away from the opening pose](POSTURE.md) | Gains on individual landmarks did not preserve natural motion and pauses. |
| [Force the prefix path](TRAJECTORY.md) or [estimate unreceived sound](PRIOR.md) | A closer feature estimate did not yield a reliable facial gain. |
| [Start partway through an available window](LEAD.md) | Five earlier starts out of 24, one regression with a new gap and a zero paired median gain. |
| [Move sound conditioning](ALIGNMENT.md) or [combine with exposure repair](JOINT.md) | The alignment score improved, but new dark frames and visible damage appeared. |
| [Change noise means](INIT.md), [timing](TRIGGER.md), [light direction](LIGHT.md) or [predict the draw](DRAW_TEST.md) | Earlier failure replays improved on certain arms, but the controls revealed movement loss, new jumps or unreliable detection. |
| [Global weak correction](VALIDATION.md) and [four-voice repeat](MIXED_LONG.md) | Removed many brightness failures, but failed to preserve color or expressions across inputs. |
| [Decode twice for brightness](PREVIEW.md) | The smaller correction also changed healthy windows. |
| [Prompt the camera](CAMERA.md) or [anchor the overall layout](BANDS.md) | Neither kept the subject and framing reliable on public cases. |
| [Localize color errors with latent scores](PATCH.md) | Every detector exceeded the locked false-positive ceiling later in the trajectory. |
| [Repair a detected color patch](GAMUT.md) | Less green in the strongest arm still left excessive colors spread across too many cells. |

For the next review, keep the speed branch separate from the appearance experiments. A movement proxy, a pre-recorded receiver run and the image seen on a phone answer three different questions.
