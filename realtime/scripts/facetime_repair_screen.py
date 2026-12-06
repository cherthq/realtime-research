"""Bounded, reproducible CPU admission experiment; never edits serving settings.

Compare the frozen serving scheduler against one deadline policy. Retain failed
resume/stall cases. Synthetic timings are not GPU or phone measurements.
"""

import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import statistics
import sys
import tempfile
import textwrap

from PIL import Image
from realtime.scripts import resume_replay as replay


def run(baseline, output):
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location(
        "realtime.frozen_repair_screen", baseline
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    replay.continuous = module
    replay.ContinuousRunner = module.ContinuousRunner
    replay.PROFILES = {"measured_fast": [0.44], "slow_variable": [1, 1.14, 1.06, 1.10]}
    source = textwrap.dedent(inspect.getsource(module.ContinuousRunner.generate))
    anchor = "if w.buffer.position == 0 and lead <= self.compute_ema + 0.32:"
    assert source.count(anchor) == 1
    namespace = dict(vars(module))
    source = source.replace(
        "roundtrip = time.monotonic() - requested",
        "roundtrip = time.monotonic() - requested\n"
        + " " * 12
        + 'self.render_durations = (getattr(self, "render_durations", []) + [roundtrip])[-8:]',
    )
    exec(
        compile(
            source.replace(anchor, "if self.admit_idle(lead, needed):"),
            "<deadline-admission-candidate>",
            "exec",
        ),
        namespace,
    )

    def admit_idle(self, lead, needed):
        if self.worker.buffer.position != 0:
            return False
        # Wait only if arrived PCM can complete inside the remaining listening
        # reserve at realtime arrival rate, leaving room for a render plus 80ms.
        missing = max(0, needed - len(self.worker.buffer.samples)) / 48000
        render_tail = max([self.compute_ema, *getattr(self, "render_durations", [])])
        budget = max(0, lead - render_tail - 0.08)
        return missing > budget

    candidate = type(
        "DeadlineCandidate",
        (module.ContinuousRunner,),
        {"generate": namespace["generate"], "admit_idle": admit_idle},
    )
    replay.candidate_runner = lambda: candidate
    # Retain diagnostic exception details from the reusable harness.
    debug = inspect.getsource(replay.scenario).replace(
        "type(item).__name__", "repr(item)"
    )
    debug = debug.replace(
        'runner.record_transition("cancel_requested", counted=True)',
        'getattr(runner, "record_transition", lambda *a, **kw: None)("cancel_requested", counted=True)',
    )
    env = dict(vars(replay))
    exec(compile(debug, "<repair-screen-scenario>", "exec"), env)
    replay.scenario = env["scenario"]
    cases = [
        dict(profile=p, phase=phase, first_seconds=duration, mode=mode, cancel=False)
        for p in replay.PROFILES
        for phase in [0, 0.32, 0.64, 0.96]
        for duration, mode in [
            (4.8, "continuous"),
            (0.4, "completed_pause"),
            (1.2, "completed_pause"),
        ]
    ]
    cases += [
        dict(
            profile="slow_variable",
            phase=0.32,
            first_seconds=1.2,
            mode="transport_stall",
            cancel=False,
        ),
        dict(
            profile="measured_fast",
            phase=0.32,
            first_seconds=1.2,
            mode="continuous",
            cancel=True,
        ),
    ]
    rows, pairs = [], []
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "synthetic.png"
        Image.new("RGB", (2, 2)).save(image)
        for case in cases:
            before, after = [
                replay.one(image, arm=arm, **case) for arm in ["control", "deadline"]
            ]
            rows += [before, after]
            with (output / "completed.jsonl").open("a", encoding="utf-8") as handle:
                for row in (before, after):
                    handle.write(json.dumps(row) + "\n")
            delta = [
                round(
                    b["arrival_to_publication_ms"] - a["arrival_to_publication_ms"], 2
                )
                for a, b in zip(before["segments"], after["segments"])
                if a["publication"] is not None and b["publication"] is not None
            ]
            pairs.append(
                dict(
                    **case,
                    extra_onset_ms=delta,
                    extra_max_hold_ms=after["max_hold_ms"] - before["max_hold_ms"],
                )
            )
    failures = [
        i
        for i, r in enumerate(rows)
        if not r["exact_pcm_prefix"]
        or not r["contiguous_offsets"]
        or not r["model_positions_contiguous"]
        or r["old_speech_after_cancel"]
        or r["pending_speech"]
        or (not r["cancel"] and not r["all_speech_delivered"])
    ]
    regressions = [
        p
        for p in pairs
        if p["extra_max_hold_ms"] > 0 or any(d > 0.01 for d in p["extra_onset_ms"])
    ]
    first = [p["extra_onset_ms"][0] for p in pairs if p["extra_onset_ms"]]
    summary = dict(
        scope="CPU virtual-clock experiment, not observed GPU/provider/phone latency",
        paired_cases=len(cases),
        runs=len(rows),
        invariant_failures=failures,
        regressed_cases=len(regressions),
        median_first_onset_change_ms=statistics.median(first),
        decision="rejected" if failures or regressions else "eligible_for_GPU_screen",
        pairs=pairs,
    )
    (output / "results.json").write_text(json.dumps(rows, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.baseline, args.output)
