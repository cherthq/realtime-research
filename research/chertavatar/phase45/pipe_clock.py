"""A process-local media clock with real RGB and sound, no physical devices."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from queue import Queue
import socket
import struct
import subprocess
import sys
import threading
import time

FRAME = 384 * 512 * 3
PART = 480 * 2
TICKS = 16
READS = TICKS * 4
PCM_BYTES = PART * READS
BYTES = FRAME * TICKS
MS = 1_000_000
PERIOD = 640 * MS
HEADER = struct.Struct("!QI")


def visible(slot, index):
    return (89 + slot * TICKS + index) % 25 != 24


def receive(peer, size):
    data = bytearray(size)
    remainder = memoryview(data)
    while remainder:
        n = peer.recv_into(remainder)
        if n == 0:
            raise EOFError("Truncated packet")
        remainder = remainder[n:]
    return memoryview(data)


def gather(peer, packets, out):
    try:
        for i in range(packets):
            data = receive(peer, BYTES + PCM_BYTES)
            if i % 2 == 0:
                both = hashlib.sha256()
            both.update(data[:BYTES])
            out.put((data, both.hexdigest(), time.perf_counter_ns()))
    except Exception as exc:
        out.put(exc)


def serve(peer, folder):
    peer.sendall(b"S")
    origin, packets = HEADER.unpack(receive(peer, HEADER.size))
    if not (0 < packets <= 2814 and packets % 2 == 0):
        raise ValueError("Invalid duration")
    inbox = Queue(maxsize=3)
    worker = threading.Thread(target=gather, args=(peer, packets, inbox), daemon=True)
    worker.start()
    voice, screen = hashlib.sha256(), hashlib.sha256()
    records = []
    for i in range(packets):
        item = inbox.get(timeout=15)
        if isinstance(item, Exception):
            raise item
        data, rgb, arrival = item
        first = origin + (i + 1) * PERIOD
        jitters, images = [], []
        for k in range(READS):
            due = first + k * 10 * MS
            wait = due - time.perf_counter_ns()
            while wait > 0:
                time.sleep(wait / 1e9)
                wait = due - time.perf_counter_ns()
            delay = -wait / MS
            jitters.append(delay)
            start = BYTES + k * PART
            voice.update(data[start : start + PART])
            if k % 4 == 0 and visible(i, k // 4):
                start = k // 4 * FRAME
                images.append((time.perf_counter_ns() - due) / MS)
                screen.update(data[start : start + FRAME])
        records.append(
            dict(
                slot=i,
                receive=(arrival - first + PERIOD) / MS,
                rgb=rgb,
                depth=inbox.qsize(),
                shown=len(images),
                audio_max=max(jitters),
                video_max=max(images),
                audio_late=sum(t >= 10 for t in jitters),
                video_late=sum(t >= 40 for t in images),
                reads=len(jitters),
            )
        )
    worker.join(timeout=5)
    if worker.is_alive() or not inbox.empty():
        raise RuntimeError("Receiver did not drain")
    receipt = dict(audio=voice.hexdigest(), display=screen.hexdigest(), packets=records)
    (folder / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")


@contextmanager
def channel(folder, packets):
    """Create an inherited socket pair. No TCP listener, file or pipe for media."""
    if sys.platform != "linux":
        raise RuntimeError("This timing check needs the Linux performance clock")
    a, b = socket.socketpair()
    with a, b:
        a.settimeout(15)
        child = subprocess.Popen(
            [sys.executable, "-m", "phase45.pipe_clock", str(b.fileno()), str(folder)],
            pass_fds=(b.fileno(),),
        )
        b.close()
        try:
            if a.recv(1) != b"S":
                raise RuntimeError("Receiver unavailable")
            origin = time.perf_counter_ns() + 150 * MS
            a.sendall(HEADER.pack(origin, packets))
            yield a, origin
            a.shutdown(socket.SHUT_WR)
            if child.wait(timeout=20):
                raise RuntimeError("Receiver failed")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as conn:
        serve(conn, Path(sys.argv[2]))
