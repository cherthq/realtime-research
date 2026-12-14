"""Paired, provider-free replay against the VM's loopback Prompt endpoint."""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from websockets.asyncio.client import connect

from pipeline import overlap
from protocol import PROMPT_MODES

HOST = "127.0.0.1:18771"


async def trial(label, start, output):
    legacy = label == "two-legacy"
    mode = "two" if legacy else label
    async with connect(
        f"ws://{HOST}/prompt/{mode}", origin=f"http://{HOST}", max_size=32 << 20
    ) as socket:
        await socket.send(
            json.dumps(
                {"provider": "fixture", "startMs": start, "legacySchedule": legacy}
            )
        )
        meta = json.loads(await socket.recv())
        movie = await socket.recv()
    assert meta["fixture"] and not meta["truncated"]
    assert meta["deadlineScheduling"] == (not legacy)
    blocks = meta["blocks"]
    sent = 0
    spoken = 0
    sizes = []
    for block in blocks:
        assert block["start"] == sent
        sent += block["frames"]
        if block["speechSamples"]:
            assert block["response"] == spoken
            spoken += block["speechSamples"]
        sizes.append(str(block["frames"]) + ("s" if block["speechSamples"] else ""))
    assert spoken == 6 * 48000
    assert all(b["mode"] == mode for b in blocks)
    assert sizes[0] == "25" and all(b["frames"] == 32 for b in blocks[1:])
    assert abs(sum(meta["timing"].values()) - meta["delayMs"]) < 0.1
    prefix = output / f"{start}-{label}"
    prefix.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    prefix.with_suffix(".mp4").write_bytes(movie)
    wait = meta["replyMs"] - start - meta["timing"]["voice"]
    shared, total = overlap(blocks)
    print(
        start,
        label,
        round(wait),
        round(meta["gapsMs"]),
        f"{shared:.1f}/{total:.1f}",
        " ".join(sizes),
        flush=True,
    )
    speech = next(i for i, b in enumerate(blocks) if b["speechSamples"])
    return (
        wait,
        meta["gapsMs"],
        meta["timing"]["play"],
        sum(b["ms"] for b in blocks[: speech + 1]),
        sum(bool(b.get("deferredIdle")) for b in blocks),
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--starts", nargs="+", type=int, default=[2400, 2720, 3040, 3360]
    )
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--deadline",
        action="store_true",
        help="Compare the old two-step scheduler with the current default (default comparison)",
    )
    comparison.add_argument(
        "--all-models",
        action="store_true",
        help="Run every Prompt renderer with identical fixed audio",
    )
    args = parser.parse_args()
    if len(set(args.starts)) != len(args.starts) or any(
        not 1000 <= n <= 10000 or n % 20 for n in args.starts
    ):
        parser.error("Use distinct multiples of 20 ms from 1000 to 10000.")
    output = (
        Path(__file__).resolve().parents[3]
        / "runs/playground"
        / time.strftime("listening-%Y%m%d-%H%M%S")
    )
    output.mkdir(mode=0o700, parents=True)
    print(output, flush=True)
    print(
        "start_ms mode first_audio_to_play_ms stall_ms cpu_overlap_ms/eligible_ms block_frames (s = speech)",
        flush=True,
    )
    modes = sorted(PROMPT_MODES) if args.all_models else ("two-legacy", "two")
    results = {key: [] for key in modes}
    for i, start in enumerate(args.starts):
        for mode in modes if i % 2 == 0 else modes[::-1]:
            result = await trial(mode, start, output)
            results[mode].append(result)
    for mode, rows in results.items():
        print(
            mode,
            "mean wait ms",
            round(statistics.mean(r[0] for r in rows)),
            "mean playback queue ms",
            round(statistics.mean(r[2] for r in rows)),
            "mean render through reply onset ms",
            round(statistics.mean(r[3] for r in rows)),
            "blocks deferred",
            sum(r[4] for r in rows),
            "total stalls ms",
            round(sum(r[1] for r in rows)),
        )


if __name__ == "__main__":
    asyncio.run(main())
