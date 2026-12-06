"""Bounded transport check. Never reads production PIDs or stops a service."""

import argparse
import json
import os
import selectors
import subprocess
import sys
import time
import uuid
import secrets
from pathlib import Path
from dotenv import load_dotenv

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=int, default=120)
parser.add_argument("--label", required=True)
parser.add_argument("--sync", action="store_true")
parser.add_argument("--min-delay", type=int, default=0)
parser.add_argument("--max-delay", type=int, default=0)
parser.add_argument("--video-delay", type=int, default=200)
parser.add_argument("--candidate", action="store_true")
parser.add_argument("--no-forward-timing", action="store_true")
parser.add_argument("--interrupt", action="store_true")
parser.add_argument("--paired", action="store_true")
parser.add_argument("--stalls", action="store_true")
parser.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--candidate-app", type=Path)
parser.add_argument("--candidate-python-root", type=Path)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parents[2] / ".cache/sync-probes",
)
parser.add_argument("--node", default="node")
args = parser.parse_args()
assert 10 <= args.seconds <= 300
assert not args.interrupt or args.seconds >= 20
assert not args.stalls or args.seconds >= 30
assert args.label.replace("-", "").isalnum()
os.umask(0o077)
root = Path(__file__).resolve().parents[2]
app = args.app.resolve()
here = Path(__file__).resolve().parent
if args.candidate and args.candidate_app is None:
    parser.error("--candidate requires --candidate-app")
output_dir = args.output_dir.resolve()
output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
out = output_dir / args.label
assert not out.with_suffix(".json").exists() and not out.with_suffix(".done").exists()
load_dotenv(app / ".env.local")
env = os.environ.copy()
ident = uuid.uuid4().hex
env.update(
    PROBE_APP=str(args.candidate_app.resolve() if args.candidate else app),
    PROBE_MODULES=str(app),
    PROBE_ROOMS=json.dumps([f"syncprobe-{ident}-{i}" for i in range(2)]),
    PROBE_SECONDS=str(args.seconds),
    PROBE_OUT=str(out),
    PYTHONPATH=str(root),
    PROBE_SYNC="1" if args.sync else "0",
    PROBE_MIN_DELAY=str(args.min_delay),
    PROBE_MAX_DELAY=str(args.max_delay),
    PROBE_VIDEO_DELAY=str(args.video_delay),
    PROBE_FORWARD_TIMING="1" if args.candidate and not args.no_forward_timing else "0",
    PROBE_INTERRUPT="1" if args.interrupt else "0",
    PROBE_STALLS="1" if args.stalls else "0",
)
if args.paired:
    env.update(
        PROBE_PAIRED="1",
        PROBE_PAIR_TOKEN=secrets.token_hex(32),
        PYTHONPATH=os.pathsep.join(
            filter(
                None,
                [
                    str(args.candidate_python_root.resolve())
                    if args.candidate_python_root
                    else "",
                    str(root),
                ],
            )
        ),
    )
with out.with_suffix(".stderr.log").open("w") as log:
    observer = subprocess.Popen(
        [args.node, str(here / "sync-observe.mjs")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
    )
    try:
        selector = selectors.DefaultSelector()
        selector.register(observer.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + 30
        ready = False
        while time.monotonic() < deadline and observer.poll() is None:
            if selector.select(1):
                if observer.stdout.readline().strip() == "READY":
                    ready = True
                    break
        selector.close()
        assert ready, "Observer not ready; inspect private stderr"
        result = subprocess.run(
            [sys.executable, str(here / "sync-publish.py")],
            env=env,
            cwd=root,
            timeout=args.seconds + 30,
            stdout=log,
            stderr=log,
        )
        assert result.returncode == 0, "Publisher failed; inspect private stderr"
        output = observer.communicate(timeout=40)[0]
        assert observer.returncode == 0, "Observer failed; inspect private stderr"
        print(output.strip(), flush=True)
    finally:
        out.with_suffix(".done").touch()
        if observer.poll() is None:
            try:
                observer.wait(timeout=20)
            except subprocess.TimeoutExpired:
                observer.terminate()
                observer.wait(timeout=5)
