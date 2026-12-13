"""Private, bounded 25-tick feasibility. No transformer training or deployment."""

import json
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from inputs import ASSETS, digest
from inputs import ROOT as out
from torch import nn

data = ASSETS / "pilot"


def audit_partition(rows):
    if not 16 <= len(rows) <= 32:
        raise ValueError("Expected a bounded 16-32 example pilot")
    partitions = {}
    intervals = {}
    for r in rows:
        for kind, key in (("subject", r["subject"]), ("group", r["recording_group"])):
            k = (kind, key)
            if k in partitions and partitions[k] != r["split"]:
                raise ValueError("Identity/source split leakage")
            partitions[k] = r["split"]
        spans = intervals.setdefault(r["subject"], [])
        if any(r["source_start"] < e and r["source_end"] > s for s, e in spans):
            raise ValueError("Overlapping target contexts")
        spans.append((r["source_start"], r["source_end"]))
    coverage = {
        s: {
            "quiet" if r["kind"] == "listening" else r["kind"]
            for r in rows
            if r["split"] == s
        }
        for s in ("train", "validation")
    }
    if not all(
        {"quiet", "onset", "speaking", "offset"} <= states
        for states in coverage.values()
    ):
        raise ValueError("Missing quiet/speech/transition coverage in a partition")


def temporal_controls(labels):
    # Pool only known labels. Bridge an uncertain boundary only when the
    # confident states on either side differ, attributing the edge to the
    # first known frame on its far side. No invented boundary at frame zero.
    previous = None
    events = []
    for value in labels[:25]:
        onset = value == 1 and previous == 0
        offset = value == 0 and previous == 1
        events.append((value, onset, offset))
        if value is not None:
            previous = value
    features, confidence = [], []
    for start, end in ((0, 1), (1, 9), (9, 17), (17, 25)):
        part = events[start:end]
        valid = [v for v, _, _ in part if v is not None]
        features.append(
            [
                sum(valid) / len(valid) if valid else 0.5,
                any(on for _, on, _ in part),
                any(off for _, _, off in part),
            ]
        )
        confidence.append(len(valid) / (end - start))
    return torch.tensor(features).float().repeat_interleave(192, 0)[None], torch.tensor(
        confidence
    )


def read_batch(args):
    manifest = json.loads(args.manifest.read_text())
    if (
        manifest.get("approval_scope") != "bounded_real_mouth_state_feasibility"
        or manifest.get("training_approved") is not True
    ):
        raise ValueError("Missing real-data feasibility qualification")
    rows = manifest["examples"]
    audit_partition(rows)
    labels = json.loads((args.manifest.parent / "state_targets.json").read_text())
    if labels["manifest_sha256"] != digest(args.manifest):
        raise ValueError("State targets refer to a different manifest")
    aligned = {e["id"]: e for e in labels["examples"]}
    for row in rows:
        if (
            not row["training_approved"]
            or aligned[row["id"]]["split"] != row["split"]
            or len(aligned[row["id"]]["speech_activity"]) != 32
        ):
            raise ValueError("Example or state target is unqualified")
    return manifest, rows, aligned


def decode_pair(path, start_frame):
    # Decode from the beginning and trim by frame/sample index, avoiding keyframe
    # seek error and stream-copy timestamp offsets. Source must already be 25 FPS.
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,start_time,avg_frame_rate,r_frame_rate",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    sound = next(s for s in streams if s["codec_type"] == "audio")
    # Require synchronized zero-origin video and audio. Do
    # not silently discard a source's A/V start offset by counting independently.
    if any(
        abs(float(s.get("start_time", "nan"))) > 1e-6
        or not np.isfinite(float(s.get("start_time", "nan")))
        for s in (video, sound)
    ):
        raise ValueError(
            "Normalize and verify source A/V timestamps before preparing examples"
        )
    info = video
    if info["avg_frame_rate"] != "25/1" or info["r_frame_rate"] != "25/1":
        raise ValueError(
            "Prepare a constant 25 FPS source before selecting frame indices"
        )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={start_frame + 25},setpts=PTS-STARTPTS,scale=512:384",
            "-frames:v",
            "25",
            "-an",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    if len(raw) != 25 * 384 * 512 * 3:
        raise ValueError("Source ended before the 25-frame target")
    # 32 audio steps cover the first 25 video frames plus the same 7-frame
    # arrived lookahead the streaming worker supplies.
    first, last = start_frame * 1920, (start_frame + 32) * 1920
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-af",
            f"aresample=48000,atrim=start_sample={first}:end_sample={last},asetpts=PTS-STARTPTS",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    if len(audio) != 32 * 1920 * 2:
        raise ValueError("Source does not cover the audio lookahead")
    return np.frombuffer(raw, np.uint8).reshape(25, 384, 512, 3).copy(), np.frombuffer(
        audio, "<i2"
    ).copy()


def rows():
    manifest, items, labels = read_batch(
        SimpleNamespace(manifest=data / "manifest.json")
    )
    assert (len(items), sum(r["split"] == "train" for r in items)) == (28, 15)
    for r in items:
        assert digest(data / r["video"]) == r["video_sha256"]
        assert r["approval_scope"] == manifest["approval_scope"]
        lab = labels[r["id"]]
        assert all(
            (x is not None) == v
            for x, v in zip(lab["speech_activity"], lab["state_validity_mask"])
        )
    return items, labels


def features(pcm, look):
    # 40 ms non-overlapping windows. No utterance normalization.
    x = np.asarray(pcm).astype("f").reshape(-1, 1920) / 32768
    power = np.abs(np.fft.rfft(x * np.hanning(1920), axis=-1) / 960) ** 2
    bands = [(2, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 320)]
    z = np.stack([np.mean(x * x, axis=1)] + [power[:, a:b].sum(1) for a, b in bands], 1)
    db = 10 * np.log10(z.clip(1e-10))
    # Compare aligned current energy and a local shape with seven ticks of past.
    c = ((db.clip(-80, 0) + 45) / 20).astype("f")
    a = np.pad(c, ((7, 0), (0, 0)), mode="edge")
    q = np.stack([a[i : i + 25] for i in range(8 + look)], 1)
    return torch.from_numpy(q.reshape(25, -1)), torch.from_numpy(db[:25, 0].astype("f"))


def network(look):
    return nn.Sequential(
        nn.Linear(7 * (8 + look), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 2),
    )


def train():
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True)
    items, labels = rows()
    print("source hashes and split verified", flush=True)
    examples = []
    for row in items:
        _, pcm = decode_pair(data / row["video"], row["start_frame"])
        vals = labels[row["id"]]["speech_activity"][:25]
        y = torch.tensor([float(x if x != None else -1) for x in vals])
        mar = torch.tensor([float(f["mouth_ratio"]) for f in row["frames"][:25]])
        assert torch.isfinite(mar).all()
        examples.append((row, pcm, y, mar))
    tr = torch.tensor([e[0]["split"] == "train" for e in examples])
    y = torch.stack([e[2] for e in examples])
    m = torch.stack([e[3] for e in examples])
    valid = y >= 0
    fit = tr[:, None] & valid

    def report(p, g=None):
        scores = {}
        for s in ["train", "validation"]:
            region = valid & (tr if s == "train" else ~tr)[:, None]
            rec = float((p[region & (y == 1)] >= 0.5).float().mean())
            spec = float((p[region & (y == 0)] < 0.5).float().mean())
            scores[s] = {
                "known": int(region.sum()),
                "speech": rec,
                "quiet": spec,
                "balanced": (rec + spec) / 2,
                "mae": float((g[region] - m[region]).abs().mean())
                if g is not None
                else None,
            }
        return scores

    rms = torch.stack([features(e[1], 0)[1] for e in examples])
    threshold = max(
        range(-70, -14), key=lambda a: report((rms > a).float())["train"]["balanced"]
    )
    results = {
        "rms_threshold": threshold,
        "rms": report((rms > threshold).float()),
        "manifest": digest(data / "manifest.json"),
        "n_train": int(tr.sum()),
        "n_val": int((~tr).sum()),
        "safe_to_deploy": False,
    }
    for look in [0, 7]:
        torch.manual_seed(121317)
        x = torch.stack([features(e[1], look)[0] for e in examples])
        model = network(look)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
        grads = set()
        trace = []
        # Fixed budget to probe fitting, never use validation for early stopping.
        for it in range(201):
            z = model(x)
            p = z[..., 0].sigmoid()
            g = 0.5 * z[..., 1].sigmoid()
            loss = (
                nn.functional.binary_cross_entropy_with_logits(z[..., 0][fit], y[fit])
                + 4 * (g[fit] - m[fit]).abs().mean()
            )
            if it % 20 == 0:
                trace.append(float(loss.detach()))
            if it == 200:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for k, v in model.named_parameters():
                if v.grad is not None and v.grad.norm() > 0:
                    grads.add(k)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        assert grads == set(dict(model.named_parameters()))
        path = out / f"cue{look}.pt"
        torch.save(
            {
                "scope": "bounded_real_mouth_state_feasibility",
                "manifest": results["manifest"],
                "look": look,
                "training_ids": [
                    e[0]["id"] for e in examples if e[0]["split"] == "train"
                ],
                "state": model.state_dict(),
                "safe_to_deploy": False,
            },
            path,
        )
        check = network(look)
        check.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu")["state"]
        )
        assert torch.equal(check(x), z)
        with torch.no_grad():
            tms = []
            for j in range(100):
                pcm = examples[j % 28][1]
                tic = time.perf_counter()
                check(features(pcm, look)[0])
                tms.append((time.perf_counter() - tic) * 1000)
            # Perturb every later sample; output may depend only on observed ticks.
            for k in [1, 8, 16, 22]:
                pcm = examples[0][1].copy()
                pcm[(k + look) * 1920 :] = 1234
                assert torch.equal(features(pcm, look)[0][:k], x[0, :k])
        result = report(p.detach(), g.detach())
        result.update(
            loss=trace,
            parameters=sum(q.numel() for q in model.parameters()),
            gradient_tensors=len(grads),
            exact_reload=True,
            sha=digest(path),
            cpu_ms=list(np.percentile(tms, [50, 95])),
        )
        results[f"cue{look}"] = result
    (out / "complete.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print("Fitted both offline predictors")


if __name__ == "__main__":
    train()
