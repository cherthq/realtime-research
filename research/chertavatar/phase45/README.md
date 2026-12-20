# Replaying the four-step study

[Follow-up results](FOLLOW_RESULTS.md) · [Experiment plan and decision rules](REMAINING.md) · [Check or repeat the follow-up](FOLLOW_RUN.md)

The instructions below reproduce the earlier study. The follow-up uses a separate directory and preserves every original control.

[Findings](../PHASE45.md) · [Decisions](CHOICES.md) · [Protocol](DESIGN.md) · [Implementation](METHOD.md) · [Paired controls](CONFIRM.md) · [Private input setup](../phase3/README.md#replay-the-evidence)

Use the checkout root's `research/chertavatar` directory for the commands below. The research graph is opt-in, runs entirely offline and does not change the demo. No camera, API calls or phone are involved. The separate [external fixture](EXTERNAL.md) needs a one-time public data download.

**Starting without Chert recordings?** The [public workload](EXTERNAL.md#reproduce-the-public-input-timing-check) uses pinned synthetic portraits and scheduled speech. The matched four-step timing experiment needs the upstream checkpoint environment and no two-step adapter. Skip the private replay section unless you have its originals.

## Check the supplied evidence

Python 3.11, NumPy 1.26.4 and pandas 2.2.3 suffice for the table checks. Run the tensor tests again in the PyTorch environment and the recorded playback tests in the normal worker environment. Optional prerequisites are skipped explicitly.

```sh
python -m unittest discover -p 'test_phase45*.py'
python -m phase45.evidence
```

These checks can find a broken comparison, missing condition or inconsistent arithmetic. They cannot independently reproduce a generated face, a subjective rating or a hardware speedup from tables alone.

## Replay a matched pair on a research GPU

1. Prepare the existing [models and recordings](../phase3/README.md#replay-the-evidence). Use the pinned offline vendor checkout, Python environments and GPU on a separate research host. The recorded sound, trace files, model snapshots, generated checkpoints and videos are private inputs. Their absence limits independent replication. The original whole-denoiser control still starts the shared worker before selecting the four-step schedule. Keep the sampler file available.
2. Set the existing `CHERT_GPU_PY`, `CHERT_CPU_PY`, `CHERT_IQA_PY`, `CHERT_ASSETS` and optional extra model paths in the shell. Point `CHERT_PREV` at the earlier replay tree containing the lineage and shoulder controls. Set `CHERT_OUTPUT` to a fresh absolute path. One GPU job at a time. The [runner](run.sh) refuses a busy GPU or reused ID. If it refuses a launch, inspect the log before retrying. Never mix completed rows and a partial retry.
3. Use the job names in [the experiment ledger](../evidence/phase45/results.tsv). Each revision identifies the exact isolated research snapshot on the test machine. Those IDs are provenance, separate from the Git revisions in this checkout. The `arguments` column gives the actual overrides, including seeds, study inputs and dependencies. Expand `REPO/` to the corresponding private workspace location. No tokens, raw recordings or local credentials are needed to read the ledger.

The research GPU launcher pins expandable memory segments and records the allocator in each new run folder. Use `CHERT_ALLOCATION=default` only for the explicit allocation controls (`longx01` and `allocbase`). The earlier monitor did not record this variable for the historical jobs. The [controlled restart](RESTART.md) recovered the original reference images. Verify outputs after any machine or runtime change. A root-level demo launch never reads this research flag.

Start with this exact comparison. Use a new output tree for each independent repeat.

```bash
set -eu
export PYTHONPATH="../..:.:./replay:./playground"
export CHERT_OUTPUT="$(mktemp -d)"
people=call02,call07,call01,call03,call04,call05,call06,call08,call09,call10
CHERT_LIMIT=900 bash phase45/run.sh gpu whole02 baseline \
  --save --modes native,whole --portraits "$people" --blocks 12 --seed 20261217 --cool .18
CHERT_LIMIT=900 bash phase45/run.sh gpu base06 baseline \
  --save --blocks 10 --portraits call02,call07 --modes split,fast --serial --cool .13
python - "$CHERT_OUTPUT" <<'PY'
import sys
from pathlib import Path
from phase45.tables import paired
rows, _ = paired(Path(sys.argv[1]), ["whole02", "base06"])
print(rows.to_string(index=False))
PY
```

* `native,whole` compares two ways to compute a full 32-tick block. `split,fast` compares two ways to compute two sequential but replaceable 16-tick packets. A comparison across these two families changes the function. Check hash coverage before interpreting time. The development check above gives the full and split paths different input panels. Only the mixed runs share a new four-recording track across the two.
* In the split engine, `--serial` shares memory across steps inside an atomic packet. Use `--preflight --defer` without `--serial` to test cancellation within a packet. The optional `--resident` rematerializes the current profile. The separate `--host-cues` experiments also consume locked host memory. Check all three policies with the saved random-state and replay tests.
* `baseline --calibrated` activates the appearance intervention (`--style` for `screen` and `duration`) and `--steps 2` selects a separately trained adapter. Neither belongs in an exact acceleration comparison with the original four-evaluation renderer.

## Study order

1. Generate plain references and unmodified twins before any intervention. Keep initializations and uncompressed captures. Use the frozen PCM, full mask, seeds, step counts, and paired random orders. Start with `rawfour01`, `rawtwo01` and `calfour01` for the initial renderer panel. The four-recording transfer uses `mixwhole`, `mixsplit`, `mix2`, `mixgate4` and `mixctx`.
2. The [speech and delivery protocol](REPLAY.md) uses the marked response, an answer and a search acknowledgement. Compare the [observed local receiver](receiver.py) and [virtual transport](delivery.py) separately. The former needs the real stored packet times, the latter needs measured service times and the earlier replay traces.
3. [Motion](MOTION.md) and [visibility](VISIBILITY.md) use matching start states. Run the face tracks in both orientations. Run optical flow on the same unscaled pictures. Aggregate at the portrait level before comparing. Keep decoded SyncNet and raw comparisons separate.
4. [Brightness discovery](DRIFT.md) needs the long input trajectories and authenticated pre-block tensors. `longtape` is an exact reproduction of `longwhole` with private boundaries saved. Before changing a model rule, freeze selection from the early windows only. Respect [transfer assignment](VALIDATION.md). Keep [synthetic exposure calibration](LIGHT.md) separate. A complete 30-minute trajectory needs longer than the standard screen, so allow up to 2,600 seconds per arm and reserve several GB for each set of private samples. Only the raw discovery arms need every boundary saved.
5. For [continuous and size comparisons](BENCHMARK.md), run the native worker before the exact graph and retain the source WAV for independent decoding. Never substitute the upstream script's printed timing for the synchronized receiver clock.

6. Repeat the [paired external test](EXTERNAL.md#reproduce-the-public-input-timing-check) without any private audio, then the [conditioning shift](ALIGNMENT.md), [combined test](JOINT.md) and [local exposure audit](EXTERNAL.md) separately. The public timing check is the easiest GPU test to reproduce. Its `--pilot` mode checks the first input only. Use all 20 before interpreting the ratios.
7. If studying compute capacity, run the [memory controls](CATALOG.md), [copy overlap](OVERLAP.md), [bounded readback](READBACK.md) and [rotation kernels](ROWPACK.md) before interpreting [two concurrent whole-block streams](SHARED.md). Do not start a second launch in the background. The two streams live in one process. The [one split and one whole test](COEXIST.md) uses a different schedule. Test [collection pauses](HEAP.md) with its gapped schedule. Only if that passes, [check the worst delay for one continuous call](TAIL.md). Compare [the two 4:3 sizes](DETAIL.md) separately for visual quality.
8. For movement, compare [four fresh seeds](SEEDS.md) with [30-minute sessions](LONG_COMPARE.md). The [larger renderer](SIZE_REPEAT.md) uses the same seed assignments to check posture and pause behavior. The [additional 15-minute check](MIXED_LONG.md) changes both the initialization and the recording. The [latent sound forecast](PRIOR.md) is a separate development experiment.
9. Test the [five-minute socket and sample clocks](SINK.md) against all eight unmodified mixed controls. One process runs the accelerated renderer. Another checks each RGB packet, the exact 48 kHz samples and the 24 FPS presentation rule.
10. Treat the [color checks](CHROMA.md) as exploratory. Retain all uncompressed samples until scoring finishes. The [spatial detector](PATCH.md) needs exact checkpoints from a matched repetition. [Inspecting unreleased packets](GAMUT.md) is a separate intervention with its own decisions.

## Rebuild and audit the figures

The numeric tables ship with the branch. The following commands work without model weights. The figure generator selects available studies by filename. Keep temporary outputs in a different directory when making exploratory changes.

```bash
python -m phase45.evidence
python -m phase45.figure
```

With a private archive of the original job records, `python -m phase45.evidence --input "$CHERT_OUTPUT"` rebuilds the initial paired time series as well. The [ledger](../evidence/phase45/results.tsv) includes preprocessing, generation, scoring and failed attempts. These are jobs of different sizes and purposes. A zero exit tells us that a job produced its files. Decisions are based on the reported comparisons.

The [source index](../evidence/phase45/sources.csv) links each job to its entry point and the exact revision on the isolated worker. The [archive tool](provenance.py) hashes line-ending-normalized source files in this directory, including CUDA and eleven shared files edited during the study. It checks each file again after writing the optional private archive. It excludes the base code outside this set, model weights, inputs and installed libraries. Older revisions in that index are local to the isolated study. Use the current checkout for a fresh run. Recreating a particular historical failure may require the isolated archive and that job's earlier environment.

## How to interpret failed runs

The test log retains runs that ran out of GPU memory, triggered the thermal counter or raised an exception. Read the named replacement as a separate attempt. Here are the main reasons for rerunning.

| Attempt | What failed | Disposition |
| --- | --- | --- |
| `base01` through `base04` | The initial graph and prompt banks exceeded VRAM | Follow the [memory controls](METHOD.md) and use separate graph layouts |
| `sound01`, `rest01` | Missing active prompt projections | Fixed profile lookup before analyzing the repeats |
| `heard01`, `review02`, `syncdev` | Receiver duration, displayed endpoint or pairing assertions | Keep failed media runs outside the clock comparison |
| `mixbare2`, `mixbase2` | Unadapted two-step comparison hit the student's projection-hook check | Use the explicit [bare control](MATRIX.md) |
| `vendor01` | The pinned release script omitted a required argument | See the [offline comparison](BENCHMARK.md) and keep throttled runs out of speed claims |
| `pilotex` | The detector selected an empty provisional tensor | Test against the corrected decoder extent |
| `workpair` | The hardware thermal counter grew by 10,001 µs at the end of the first pair | Invalidate the whole clock. Keep the separately [paused workload](COEXIST.md#short-burst-follow-up) outside continuous tests |
| `patch04` | Reporting-only dependencies were imported in the model reader | Move the array reader to the Torch environment and use `patch04b` |
| `jointstills` | The light table was incomplete | Reuse the completed frames after all visual readers finish under `jointpictures` |
| `moving01`, `seguardlag` | A temporary input path was missing | Restore the verified inputs, then launch under a new ID |

Known thermal slowdowns invalidate the timed run. Out-of-memory errors do not demonstrate infeasibility under different layouts. A failure to meet movement, exposure, or speech criteria remains a negative result even when every computation completed.
