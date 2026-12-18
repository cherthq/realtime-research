"""Reduce local dispatch and handoff observations without raw speech."""

import argparse
from pathlib import Path

import numpy as np

from .sequence import FS


def receipt(requests, events):
    """Join only the request that actually won each speculative race."""
    candidates = {}
    for p, epoch, off, n, live, count, nonzero, wall in requests:
        if (
            live not in (0, 1)
            or (p - 25 * FS) % (16 * FS)
            or not 0 < n <= 16 * FS
            or count < n
            or off < 0
            or live
            and count < 23 * FS
        ):
            raise ValueError("Invalid input packet")
        extra = min(16 * FS, max(0, count - 23 * FS))
        if not 0 <= nonzero <= extra:
            raise ValueError("Unknown samples in spare region")
        k = p, epoch, off, n
        candidates.setdefault(k, []).append((wall, live, count, nonzero, extra))
    previous = -1
    for e in events:
        if e["event"] != "sent_speech":
            continue
        p = e["sent"] - 16 * FS
        k = p, e["epoch"], e["response_start"], e["samples"]
        if p <= previous or e["prefix_ticks"]:
            raise ValueError("Reordered speech")
        valid = [r for r in candidates.get(k, []) if r[0] <= e["requested"]]
        if not valid:
            raise ValueError("Orphaned speech")
        when, live, count, nz, extra = max(valid)
        if e["requested"] - when >= 0.025 or not (
            e["requested"] <= e["rendered"] <= e["encoded"] <= e["time"]
        ):
            raise ValueError("Uncertain dispatch")
        previous = p
        yield dict(
            tick=p // FS,
            front=int((p // FS - 25) % 32 == 0),
            initial=int(k[2] == 0),
            receiving=live,
            supplied=count,
            extra_ticks=extra // FS,
            nonzero=nz,
        )


def handoff(r):
    """Partition the local display clock exactly at the actual cut."""
    obs = r["wire_seams"]
    origin = obs["origin"]
    raw_cut = obs["cut"]
    cut = np.inf if raw_cut is None else (raw_cut - origin) * 24000
    if (
        np.isfinite(cut)
        and abs(
            cut / 24 - r["delay_ms"] - r["marker_ms"] - r["cut_ms"] - r["cut_error_ms"]
        )
        > 0.022
    ):
        raise ValueError("Wrong mute deadline")
    tail = 0
    total = 0
    pre = 0
    max_overlap = 0.0
    late_encoding = 0
    late_delivery = 0
    first = None
    for sent, packet in zip(obs["sent"], r["packets"], strict=True):
        position, prior, encoded, arrival, done = sent
        tick, n, audio, start, gap, cost, epoch = packet
        if (
            position != tick * FS
            or prior != tail
            or gap < 0
            or prior + gap != start
            or not encoded <= arrival <= done
        ):
            raise ValueError("Packet timing mismatch")
        if gap:
            a, b = origin + prior / 24000, origin + start / 24000
            if (arrival - b) > 0.000022 or (b - done) > 0.000022:
                raise ValueError("Invalid receiver anchor")
            if prior < cut:
                until = min(start, cut)
                pre += until - prior
                if first is None:
                    first = tick
                late_encoding += int(encoded > a)
                late_delivery += int(encoded <= a)
                for left, right, _, _ in obs["slow"]:
                    max_overlap = max(
                        max_overlap,
                        min(origin + until / 24000, right) - max(a, left),
                    )
        total += gap
        tail = start + n * 960
    largest = max(obs["slow"], key=lambda v: v[1] - v[0], default=(0, 0, 0, 0))
    maximum = r["max_poll_interval_ms"]
    if abs(total / 24 - r["gaps_ms"]) > 0.01 or (
        maximum > 25 and abs(1000 * (largest[1] - largest[0]) - maximum) > 1e-5
    ):
        raise ValueError("Missed a receiver stall")
    return dict(
        pre_ms=pre / 24,
        post_ms=(total - pre) / 24,
        first_gap_tick=-1 if first is None else first,
        encoder_late=late_encoding,
        after_encode=late_delivery,
        overlap_ms=max_overlap * 1000,
        poll_ms=maximum,
        long_polls=len(obs["slow"]),
        cpu_in_longest_ms=largest[2] * 1000,
        collected_ms=largest[3] * 1000,
    )


def main():
    from . import playback
    from .tables import save

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("normal")
    parser.add_argument("cuts")
    a = parser.parse_args()
    clocks, receipts = [], []
    for job, cuts in ((a.normal, False), (a.cuts, True)):
        cases = ("pulse", "answer") if cuts else ("answer", "math", "search")
        offset = 0 if cuts else 2
        expected = {(n, i + offset) for n in cases for i in range(0, 32, 4)}
        for r in playback.load(a.root / job).to_dict("records"):
            case = (r["name"], r["phase"])
            if case not in expected or r["mode"] != "base7":
                raise ValueError("Wrong assignment")
            expected.remove(case)
            if cuts:
                planned = [120, 365, 385, 500, 622, 705, 863, 980][case[1] // 4]
                if r["cut_ms"] != planned or r["residual_peak"]:
                    raise ValueError("Wrong cut or speech leakage")
            if cuts != (r["wire_seams"]["cut"] is not None):
                raise ValueError("Missing outcome")
            obs = r["wire_seams"]
            key = dict(job=job, trace=case[0], phase=case[1], cut=int(cuts))
            packets = list(receipt(obs["requests"], r["events"]))
            if len(packets) != sum(x[2] > 0 for x in r["packets"]) or not packets:
                raise ValueError("Missing first or last speech")
            receipts.extend(dict(**key, **x) for x in packets)
            clocks.append(
                dict(
                    **key,
                    **handoff(r),
                    delay_ms=r["delay_ms"],
                    packets=len(packets),
                    pending=len(obs["requests"]) - len(packets),
                    stale_ms=r.get("stale_video_ms", 0.0),
                    clock_error_ms=r.get("cut_error_ms", 0.0),
                )
            )
        if expected:
            raise ValueError("Incomplete screen")
    save(a.output / "dispatch.csv", receipts)
    save(a.output / "polling.csv", clocks)


if __name__ == "__main__":
    main()
