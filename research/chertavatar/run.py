"""Run one offline experiment per process. Never open a live room or load .env."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = {
    "transfer": "transfer",
    "cue": "cuepilot",
    "pilot": "pilot",
    "parts": "components",
    "motion": "motion",
    **dict.fromkeys(("mixed", "two", "four", "anchor"), "drift"),
}
NEEDS = {
    "pilot": ["cue"],
    "motion": ["cue"],
    "parts": ["pilot", "cue"],
    "anchor": ["mixed", "two"],
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", choices=[*JOBS, "score"])
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--blocks", type=int, default=480, choices=range(1, 481), metavar="1..480"
    )
    args = cli.parse_args()
    job = args.job
    assets = args.assets.resolve(strict=True)
    root = args.output.resolve()
    if root.is_relative_to(HERE.parents[1]):
        cli.error("Choose an output outside the checkout for private results")
    if args.blocks != 480 and JOBS.get(job) != "drift":
        cli.error("--blocks is only for long replay jobs")
    for required in NEEDS.get(job, []):
        if not (root / required / "complete.json").is_file():
            cli.error(f"Run {required} first")
    required = []
    if job not in ("cue", "score"):
        required.append(
            "checkpoints/AvatarForever/avatarforever-ltx-2.3-22b.safetensors"
        )
    if job in ("two", "mixed", "anchor", "transfer", "motion"):
        required.append("sampler.pt")
    if job in ("cue", "pilot", "parts", "motion"):
        required.extend(("pilot/manifest.json", "pilot/state_targets.json"))
    if job in ("pilot", "parts", "motion"):
        required.extend(("mouth/adapter.pt", "mouth/summary.json"))
    if JOBS.get(job) == "drift":
        required.append("drift.pcm")
    if job in ("transfer", "motion") and not (assets / "continuous").is_dir():
        cli.error("Missing the approved continuous input directory")
    for item in required:
        if not (assets / item).is_file():
            cli.error(f"Missing asset {item}")
    if (root / job).exists():
        cli.error("This job already has an output. Use a fresh directory to repeat it.")
    if job == "score":
        for name in ("two", "mixed", "four", "anchor"):
            marker = root / name / "complete.json"
            if marker.is_file() and json.loads(marker.read_text())["chunks"] != 480:
                cli.error(
                    "Score full replays only. Use a separate output for short checks."
                )
    os.umask(0o077)
    env = dict(
        os.environ,
        CHERT_JOB=job,
        CHERT_ASSETS=str(assets),
        CHERT_OUTPUT=str(root),
        CHERT_BLOCKS=str(args.blocks),
        AVATAR_RESOLUTION="512x384",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(HERE.parents[1]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    if job in ("score", "cue"):
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        import fcntl

        env["CUDA_VISIBLE_DEVICES"] = "0"
        lock = Path.home() / ".chertavatar-gpu0.lock"
        handle = lock.open("a")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ]
        ).strip():
            cli.error("GPU 0 busy, stopping without changing other jobs")
    (root / job).mkdir(parents=True, exist_ok=False)
    script = HERE / "replay" / (JOBS.get(job, "score") + ".py")
    subprocess.run(
        [sys.executable, str(script)],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=1200,
    )
    if not (root / job / "complete.json").is_file():
        raise RuntimeError("No completion marker")


if __name__ == "__main__":
    main()
