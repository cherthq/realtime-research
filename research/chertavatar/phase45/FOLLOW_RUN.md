# Verify or repeat the Phase 4.5 follow-up

Run commands from `research/chertavatar`. [Decision record](FOLLOW_RESULTS.md) · [Fixed design](REMAINING.md) · [Additional diagnostics](FOLLOW_EXTRA.md) · [Job receipts](../evidence/phase45/follow/runs.csv)

## Check the released numbers offline

Use the [study environment](README.md) with NumPy and pandas. None of these commands opens a camera, contacts a model service, starts the demo or schedules GPU work.

```bash
python -m unittest -q test_phase45_follow
python -m phase45.evidence
python -m phase45.follow_audit
```

The first command uses synthetic inputs. The last recomputes summaries, checks matched clocks and state counts, and audits the cumulative budgets. It cannot authenticate an unseen source frame, infer what a person prefers or measure phone playback. The two diagnostic notes files, `eyelids.csv` and `reopenings.csv`, record visual inspection. Treat these separately from the blind study.

### Which script answers each question?

| Study | Start here | What to check |
| --- | --- | --- |
| A · Switch timing | [Sender simulation](follow_slot.py), [recorded clocks](follow_clock.py) | Keep offset wins separate from measured local turns. |
| B · Idle face | [Future forks](follow_mouth.py), [history exchanges](follow_cross.py), [measures](follow_tracks.py), [factor effects](follow_source.py) | Match the prefix before comparing continuations. A high variance share can describe tiny movement. |
| C · Color | [Same decoder inputs](follow_color.py), [spatial swaps](follow_parts.py), [head jumps](follow_seam.py), [face regions](follow_patches.py) | Read controls in both directions and check the cut before treating a transfer as a fix. |
| B/C/D · Light | [Source checks](follow_luma.py), [change and recovery](follow_edges.py) | Absolute change, signed brightness and slow drift answer different questions. |
| D · Resolution | [State checks](follow_size.py), [paired estimates](follow_scale.py), [upsample control](follow_display.py) | Compare decoder work at one size before comparing sizes. |
| E · Review | [Panel builder and scorer](follow_review.py), [diagnostic explorer](follow_view.py) | Use the unlabeled panel only for votes. |

## Repeat with authorized private inputs

The unmodified base is `7a4adbb017ab6df8ea4722a3e384641cd567c658`. The isolated Git archive of `research/chertavatar`, `realtime`, `gpt_live_trial` and `facetime` had SHA-256 `a98c6ad171af94e2a98cb3f31fcb76f9a14c8b8920aa2f1379cbcd5e63ad7c00` before the new research scripts. Keep the original [experiment ledger](../evidence/phase45/results.tsv) and follow-up ledger separate. The latter records durations, offsets from the first host job, timeouts, exit status, executed module and receipt hashes. The module hash covers the entry file at the time of its run. It can differ from the final source when later controls were added. Exact replay depends on the worker, assets, allocator, versions, seeds and hardware.

* Use a clean, single H100 80 GB worker as described in the [original instructions](README.md). Set `OLD45` to the private original Phase 4.5 host output directory, `CHERT_PREV` to the earlier replay tree and `CHERT_OUTPUT` to a fresh private absolute output directory. Keep `CHERT_ALLOCATION=expandable`. Use the original CPU and GPU interpreters plus FFmpeg. Do not substitute a live demo process, production data or a different model revision.
* Host dependencies include the archived `gridtape04` boundaries, long split 04/09 blocks and whole 04/09 hashes, `rnd1s` through `rnd4s` protocols, guards, block hashes and face features. The CPU archive also needs `voice01`, `voiceslot`, `slots1.csv`, `slots2.csv`, the `driftc*` and `mirror10` tracks, the `light_gallery` inspection set, `chromalong`, `motionlong`, and the matching `bigseed*` and `readseed*` summaries from the original studies. See [matched timing](LEAD.md), [long clips](LONG_COMPARE.md), [color](PATCH.md) and [size repeats](SIZE_REPEAT.md).
* Read the command columns in the job ledger. Run a single row with `CHERT_LIMIT=<limit_s> bash phase45/run.sh <runner> <job> <args...>`, replacing fields with literal arguments. The runner groups outputs by job name. Run only successful rows for a repeat. Keep failures and superseded controls in the record. A failed attempt with the same ID must never be overwritten. Run every GPU row alone. Time the full job including loading and failed attempts. The cumulative limits are B 2,700 s, C 2,700 s and D 1,800 s. Reserve at least 13 s per remaining timeout for termination and bookkeeping. Stop if a section runs out of time or thermal counters rise. F is closed.
* For example, the first B command is `CHERT_LIMIT=2100 bash phase45/run.sh gpu forks01 follow_mouth`. The four-step whole comparison and two crossed studies depend on this exact saved state. Never copy cached tensors, raw media or encrypted credentials into a release. On an interrupted run, preserve the receipts and report incomplete cells.
* The `torch` row runs in the worker interpreter with CUDA hidden. CPU trials can overlap GPU quality checks. No job from this follow-up measures live throughput. For timing work, isolate the worker completely.

## Rebuild the evidence from saved outputs

Use a new private directory `R` inside the prior analysis archive `A`. Copy the needed output subdirectories there with their ledger names. Put `earlier01/opportunities.csv` at `R/opportunities.csv`. Preserve the clip, decode, protocol and completion records, feature tables, cue traces, per-region CSVs and the encoded local comparisons. Models, tensor files and raw image arrays can stay on the worker. Use a fresh private `T` for recalculation with the original `turns.csv`, `size_effects.csv` and `chroma_areas.csv` in its parent. Keep the study's `runs.csv` next to the regenerated tables when auditing this run.

```bash
set -eu
: "${A:?original private analysis tree}" "${R:?private follow-up directory}" "${T:?new evidence directory}"
python -m phase45.follow_clock "$A" "$R" "$T"
python -m phase45.follow_tracks "$A" "$R" "$T"
python -m phase45.follow_factor "$A" "$R" "$T"
python -m phase45.follow_source "$A" "$R" "$T"
python -m phase45.follow_tint "$A" "$R" "$T" color04:regions04 early04:earlyregions color09:regions09 wholecolor:regwhole
python -m phase45.follow_effect "$A" "$R" "$T"
python -m phase45.follow_patches "$R" "$T"
python -m phase45.follow_scale "$A" "$R" "$T"
python -m phase45.follow_display "$A" "$R" "$T"
python -m phase45.follow_edges "$R" "$T"
python -m phase45.follow_view "$A" "$R" "$T"
```

Use an interpreter with Pillow for the JPEG checks. `follow_inspect "$A" "$R" "$T"` can also be run as a module to rebuild diagnostic eye sheets. Open `R/index.html` locally. It is a labeled diagnostic tool. The paired RGB plots use raw measurements, while videos are compressed inspection copies. All new media and detailed traces remain outside Git.

### Where to look in the private viewer

* **Facial Motion.** Pick 08, seed 493103, “Change recent video only”, donor 761887. Replay the entire 3.84 s. The opening snapshot picks the largest difference. The quiet mouth on the right comes with a different head angle. Change the seed and donor before interpreting this example.
* **Color drift.** Compare the unmodified restart, the spatial replacement and the reverse exchange at the same cut. Step across the boundary to see how pose changes when the artifact moves. These clips test mechanisms and were selected for their failures.
* **Brightness.** In the comparison menu choose “Split · background” and 09 to see signed values relative to the preceding frame. The other group plots the absolute change per tick. A rise in one plot does not imply constant brightening throughout the call.
* **Response Timing** separates the measured local delays from modeled opportunities. **Resolution** compares the median ratios for three contrasts on a common display grid.

In the light profile and return tables, seed 0 identifies a C window from a long run. It is a label for the single trajectory, not a new PRNG setting. The mixed repeat rows use the actual seed offset. Keep reviewers away from these diagnostic labels until their choices are recorded.

## Independent review

For a new panel set, use a fresh private directory with no preexisting votes. The builder verifies all eight source clips, frame counts and matching audio. Each reviewer must see a different numbered panel. The export command produces a ZIP with the assigned 32 clips and one HTML page. Extract before opening. Keep the key and other assignments private.

```bash
python -m phase45.follow_review "$R/blind" --source "$A/motionlong"
python -m phase45.follow_review "$R/blind" --package 1
```

Use `--package 2` through `--package 5` for the other panels. Each viewer watches at normal speed, selects A, B, tie or neither, checks any defects per side, and exports their file. No sending or upload occurs automatically. Once the five independent responses exist, run the scoring command once with all five named files.

```bash
python -m phase45.follow_review "$R/blind" --responses "$V1" "$V2" "$V3" "$V4" "$V5"
```

The scorer checks panel identity, assignment order and media hashes. `responses.csv` holds all 160 judgments and `consensus.csv` holds 32 cases. Investigate every four-of-five flag. A file can validate structurally without establishing reviewer independence, which the coordinator must check separately.
