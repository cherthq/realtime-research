"""Compare a renderer on matched private call replays in separate processes.

The model selects its spatial token grid at process startup. A test at the
second resolution therefore shares saved inputs, not warm device state.
"""

import json

import pandas as pd

from phase2 import analyze, sound


def subjects(group):
    return [f"case-{n}-call0{i}" for n in group for i in (2, 7)]


def check_bytes(calibration, test):
    import numpy as np

    from .records.common import cohort

    shifts = [0, 8, 16, 24]
    cohort(calibration, key=subjects([1]), shift=shifts, crf=range(20, 31))
    if (
        not calibration.groupby(["key", "shift"]).base.nunique().eq(1).all()
        or not calibration[["large", "base"]].gt(0).all().all()
    ):
        raise ValueError("Invalid rate selection")
    d = calibration.groupby("crf")[["large", "base"]].sum()
    choice = int(np.log(d.large / d.base).abs().idxmin())
    if test is None:
        return choice
    cohort(
        test,
        key=subjects([2, 3, 4]),
        shift=shifts,
        method=["base", "large", "budget"],
        width=[512, 640],
    )
    groups = test.groupby(["key", "shift"])
    if (
        not np.isfinite(test.select_dtypes("number")).all().all()
        or not test.n.eq(8).all()
        or not test["size"].gt(0).all()
        or not test.crf.eq(np.where(test.method == "budget", choice, 20)).all()
        or not groups.frames.nunique().eq(1).all()
        or not test.groupby(["key", "shift", "method"])[["psnr", "residual", "size"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        or not test["mean"].ge(test.minimum).all()
        or not test.psnr.gt(0).all()
        or not test.residual.ge(0).all()
    ):
        raise ValueError("Invalid code rate comparison")
    return choice


def wire(root):
    from . import score_iqa

    raw = json.loads((root / "rate" / "protocol.json").read_text())
    baseline = pd.DataFrame(raw["rows"])
    a, b = [
        json.loads((root / d / "complete.json").read_text()) for d in ("rate", "wire")
    ]
    table = pd.DataFrame(analyze.rows(root / "wire", "scores.jsonl", "rows"))
    crf = check_bytes(baseline, table)
    if (
        not crf == raw["choice"] == a["crf"] == b["crf"]
        or a["rows"] != len(baseline)
        or a["codec"] != b["codec"]
        or b["weights"] != score_iqa.SHA
    ):
        raise ValueError("Codec, evaluator or byte target changed")
    return {"rate": baseline, "wire": table}


def output_settings(calibration, test):
    """Reconstruct the byte-only CRF choices without reading test quality."""

    methods = ["cubic", "strength", "native640"]
    if set(calibration.method) != set(methods) or not (
        calibration.groupby(["key", "shift"]).base.nunique().eq(1).all()
        and calibration[["base", "large"]].gt(0).all().all()
    ):
        raise ValueError("Inconsistent target size")
    settings = {"base": 20}
    for method in methods:
        settings[method] = check_bytes(calibration[calibration.method == method], None)
    check_readouts(test, settings)
    return settings


def check_readouts(test, settings, *, portraits=False):
    import numpy as np

    from .records.common import cohort

    keys = (
        [f"call{i:02d}" for i in (2, 3, 4, 6, 7, 8, 9, 10)]
        if portraits
        else subjects([2, 3, 4])
    )
    cohort(
        test,
        key=keys,
        shift=[0] if portraits else [0, 8, 16, 24],
        method=list(settings),
        width=[512, 640],
    )
    paired = test.groupby(["key", "shift", "method"])
    measures = [
        "size",
        "psnr",
        "residual",
        "detail",
        "wall",
        "motion",
        "step",
        "clipped",
    ]
    if not (
        test.crf.eq(test.method.map(settings)).all()
        and test.n.eq(8).all()
        and test.groupby(["key", "shift"]).frames.nunique().eq(1).all()
        and paired[measures].nunique().eq(1).all().all()
        and np.isfinite(test.select_dtypes("number")).all().all()
        and test[measures].ge(0).all().all()
        and test["size"].gt(0).all()
        and test["mean"].ge(test.minimum).all()
    ):
        raise ValueError("Display comparison changed rate or samples")


def check_expansion(base, adjusted, people):
    fixed = {"half": 22, "bounded": 22}
    check_readouts(adjusted, fixed)
    check_readouts(
        people, {"base": 20, "cubic": 22, "strength": 22, **fixed}, portraits=True
    )
    if not (
        base.query("method in ['cubic','strength']").crf.eq(22).all()
        and people.frames.nunique() == 1
        and pd.concat([base, adjusted])
        .groupby(["key", "shift"])
        .frames.nunique()
        .eq(1)
        .all()
    ):
        raise ValueError("Unmatched display settings or durations")


def output_rate(root):
    from . import score_iqa

    folder = root / "outputrate"
    raw = json.loads((folder / "protocol.json").read_text())
    calibration = pd.DataFrame(raw["rows"])
    results = pd.DataFrame(analyze.rows(folder, "scores.jsonl", "rows"))
    settings = output_settings(calibration, results)
    done = json.loads((folder / "complete.json").read_text())
    base = json.loads((root / "wire" / "complete.json").read_text())
    if not (
        settings == done["settings"] == raw["settings"]
        and done["codec"] == base["codec"]
        and done["weights"] == score_iqa.SHA
    ):
        raise ValueError("Changed rate, codec or quality probe")
    frames = {"display_rate": calibration, "display_coded": results}
    for job in ("adjusted", "photocheck"):
        info = json.loads((root / job / "complete.json").read_text())
        if info["codec"] != done["codec"] or info["weights"] != done["weights"]:
            raise ValueError("Display test used another codec or evaluator")
        frames[job] = pd.DataFrame(analyze.rows(root / job, "scores.jsonl", "rows"))
    check_expansion(results, frames["adjusted"], frames["photocheck"])
    return frames


def verify_display_path(load):
    from .records.common import cohort

    methods = ["native", "joint", "bounded5"]
    cases = subjects(range(1, 5))
    positions = {"key": cases, "shift": [0, 8, 16, 24]}
    check_readouts(load("display_actual"), {"bounded": 22})
    cohort(load("readout_shape"), method=methods, **positions)
    cohort(load("readout_setup"), key=cases, method=["bounded5"])
    speed = load("readout_speed")
    cohort(speed, method=methods)
    pairs = load("readout_comparison")
    cohort(pairs, **positions)
    if not (
        pairs.same_state.all()
        and pairs.control_pixels.all()
        and pairs.source_pixels.all()
        and pairs.changed.between(0, pairs["values"]).all()
        and pairs["values"].gt(0).all()
        and pairs.max_error.between(0, 255).all()
        and pairs.changed.eq(0).eq(pairs.max_error.eq(0)).all()
        and speed.p95.ge(speed.p50).all()
        and speed.blocks.eq(158).all()
    ):
        raise ValueError("Missed a display readout check")


def display_path(root):
    """Verify the actual two-step worker with and without the new 640 head."""
    from . import panels, score_iqa
    from .records.common import finished, pairing
    from .records.speech import articulation

    folder = root / "outputverify"
    finished(root, "bounded", thermal=True)
    complete = json.loads((folder / "complete.json").read_text())
    base = json.loads((root / "outputrate" / "complete.json").read_text())
    if complete["weights"] != score_iqa.SHA or complete["codec"] != base["codec"]:
        raise ValueError("Use the same codec and evaluator")
    rec = pd.DataFrame(panels.validated(root, "bounded"))
    earlier = pd.DataFrame(panels.validated(root, "stack"))
    by = ["key", "shift"]

    def get(data, method):
        return data.loc[data.method == method].set_index(by).sort_index()

    control = get(rec, "joint")
    study = get(rec, "bounded5")
    if not control[["seed", "offset", "pause", "first_ticks", "noise_sha"]].equals(
        study[["seed", "offset", "pause", "first_ticks", "noise_sha"]]
    ):
        raise ValueError("Readout changed randomness or audio")
    check = (
        pd.DataFrame(analyze.rows(folder, "parity.jsonl")).set_index(by).sort_index()
    )
    if not check.index.equals(control.index):
        raise ValueError("Incomplete display comparison")
    check["same_state"] = control.latent_sha.eq(study.latent_sha)
    check["control_pixels"] = control.full_sha.eq(get(earlier, "joint").full_sha)
    check["source_pixels"] = get(rec, "native").full_sha.eq(
        get(earlier, "native").full_sha
    )
    tables = {
        "readout_comparison": check.reset_index(),
        "readout_speed": pairing(root, "bounded"),
        "readout_shape": articulation(root, "bounded"),
        "readout_setup": pd.DataFrame(analyze.rows(root / "bounded", "heads.jsonl")),
        "display_actual": pd.DataFrame(analyze.rows(folder, "scores.jsonl", "rows")),
    }
    verify_display_path(tables.__getitem__)
    return tables


def read(root, job, mode, size):
    folder = root / job
    protocol = json.loads((folder / "protocol.json").read_text())
    counters = json.loads((folder / "counters.json").read_text())
    if (
        counters["thermal_us"] != {"HW": 0, "SW": 0}
        or counters["replays"] <= 0
        or tuple(protocol.get("resolution", (512, 384))) != size
        or mode not in protocol["methods"]
    ):
        raise ValueError(f"Unexpected execution or geometry in {job}")
    turns = analyze.playback_trials(root, (job,))
    selected = turns[turns["mode"] == mode].copy()
    entries = analyze.rows(root / (job + "-sc"), "movies.jsonl", "clips")
    media = {}
    for row in entries:
        if row["method"] != mode:
            continue
        if (
            row["name"] in media
            or row["job"] != job
            or row["cut_ms"] is not None
            or row["phase"] != protocol["phases"][0]
            or (row.get("width", 512), row.get("height", 384)) != size
        ):
            raise ValueError("Unexpected movie or dimensions")
        media[row["name"]] = dict(row, width=size[0], height=size[1])
    if set(media) != set(protocol["traces"]):
        raise ValueError("Missing movie")
    return protocol, selected, media


def recorded(root, job, row, turns):
    trial = turns[(turns.case == row["name"]) & (turns.phase == row["phase"])]
    if len(trial) != 1:
        raise ValueError("Missing matching audio clock")
    t = trial.iloc[0]
    movie = root / job / f"{row['name']}-{row['phase']}-{row['method']}.mp4"
    return sound.soundtrack(movie)[round((t.marker + t.delay) * 24) :]


def resolution(root):
    small, base, sm = read(root, "gridlow", "carry7", (512, 384))
    large, test, lg = read(root, "gridhigh", "carry7", (640, 480))
    if not small["save_pcm"] or large["compare_pcm"] != "gridlow":
        raise ValueError("Both grids must share the converted waveform")
    if any(small[k] != large[k] for k in ("phases", "traces", "cut_ms")):
        raise ValueError("Different prompts or arrival schedules")
    turns = pd.concat([base.assign(mode="grid512"), test.assign(mode="grid640")])
    analyze.playback_summary(turns, control="grid512")
    audio = []
    for name in sorted(sm):
        pcm = recorded(root, "gridlow", sm[name], base)
        other = recorded(root, "gridhigh", lg[name], test)
        audio.append(dict(name=name, **sound.compare(pcm, other)))
    return {
        "grid_turns": turns.drop(columns="input_sha"),
        "grid_movies": pd.DataFrame([*sm.values(), *lg.values()]).drop(
            columns="cut_ms"
        ),
        "grid_audio": pd.DataFrame(audio),
    }


def acceleration(root):
    """Hold 512 display treatment, PCM and trace fixed across worker versions."""
    original, base, media = read(root, "gridlow", "carry7", (512, 384))
    candidate, new, clips = read(root, "pack", "carry7", (512, 384))
    if (
        not original["save_pcm"]
        or candidate["compare_pcm"] != "gridlow"
        or any(original[k] != candidate[k] for k in ("traces", "phases", "cut_ms"))
    ):
        raise ValueError("Different schedules or audio bank")
    turns = pd.concat([base.assign(mode="stage"), new.assign(mode="packed")])
    analyze.playback_summary(turns, control="stage")

    checks = compare_packets(root, ("gridlow", "carry7"), ("pack", "carry7"))
    audio = []
    for name in sorted(media):
        before = recorded(root, "gridlow", media[name], base)
        after = recorded(root, "pack", clips[name], new)
        audio.append(dict(name=name, **sound.compare(before, after)))
    return {
        "accelerated_turns": turns.drop(columns="input_sha"),
        "accelerated_packets": checks,
        "accelerated_audio": pd.DataFrame(audio),
    }


def compare_packets(root, left, right):
    """Compare actual H.264 data up to the first different issued packet."""

    def packets(job, mode):
        source = analyze.rows(root / job, "playback.jsonl", "turns")
        selected = [r for r in source if r["mode"] == mode]
        result = {(r["name"], r["phase"]): r for r in selected}
        if len(result) != len(selected):
            raise ValueError("Duplicate replay offset")
        return result

    previous = packets(*left)
    current = packets(*right)
    if set(previous) != set(current) or len(previous) != 24:
        raise ValueError("Unpaired packet traces")
    checks = []
    for key, a in previous.items():
        b = current[key]
        if not (a["input_sha"] == b["input_sha"] == a["sent_sha"] == b["sent_sha"]):
            raise ValueError("Audio changed")

        # Compare the common issued sequence. A discarded speculation may
        # have consumed an encoder even for matching speech schedules.
        def progress(trace):
            if len(trace["video_digests"]) != len(trace["packets"]):
                raise ValueError("Missing delivered frames")
            return [(p[0], p[1], p[2], p[6]) for p in trace["packets"]]

        def watermark(row):
            return [
                (z["sent"], z["at"]) for z in row["events"] if z["event"] == "replaced"
            ]

        labels, other = progress(a), progress(b)
        # Diagnostic only. Keep the exact phase pair as the primary control.
        # A second phase of the same input may reach the same branch with
        # the same issued packet count at replacement.
        alternatives = [
            z
            for (name, phase), z in previous.items()
            if name == key[0]
            and phase != key[1]
            and z["input_sha"] == b["input_sha"]
            and progress(z) == other
            and watermark(z) == watermark(b)
        ]
        n = next(
            (i for i, (x, y) in enumerate(zip(labels, other, strict=False)) if x != y),
            min(len(labels), len(other)),
        )
        same = sum(
            x == y
            for x, y in zip(a["video_digests"][:n], b["video_digests"][:n], strict=True)
        )
        checks.append(
            {
                "case": key[0],
                "phase": key[1],
                "packets": len(other),
                "compared": n,
                "equal": same,
                "whole": labels == other,
                "same_watermark": watermark(a) == watermark(b),
                "alternatives": len(alternatives),
                "alt_equal": sum(
                    z["video_digests"] == b["video_digests"] for z in alternatives
                ),
                "pcm_equal": True,
            }
        )
    return pd.DataFrame(checks)
