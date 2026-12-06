"""Linux same-boot process receipts for application-owned restart cleanup.

Never signal a bare PID: pin a pidfd, then verify its recorded birth identity.
Unsupported platforms, rebooted hosts and unreadable /proc remain unknown.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
from pathlib import Path
import select
import signal
import sys


class ProcessProofError(RuntimeError):
    pass


def supported():
    return sys.platform == "linux" and (
        (hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"))
        or os.uname().machine == "x86_64"
    )


def _syscall(number, *args):
    # The deployed uv Python omits both helpers. The host's x86_64 kernel
    # headers define open=434, send_signal=424. Do not guess other ABIs.
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise ProcessProofError("No supported pidfd interface")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *args)
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def _open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def _send(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    return _syscall(
        424, ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(0)
    )


def _boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _stat(pid):
    path = Path("/proc") / str(pid)
    # comm may contain spaces or parentheses; fields after its final ')' start
    # at state (3). starttime is field 22, hence index 19 in this suffix.
    raw = (path / "stat").read_text()
    fields = raw[raw.rindex(")") + 2 :].split()
    return dict(
        pid=pid,
        start=int(fields[19]),
        uid=path.stat().st_uid,
        ppid=int(fields[1]),
        state=fields[0],
    )


def capture(pid):
    if not supported():
        raise ProcessProofError("Process receipts require Linux pidfds")
    if type(pid) is not int or pid <= 1:
        raise ProcessProofError("Invalid process identity")
    try:
        value = _stat(pid)
        if value["uid"] != os.getuid() or value["state"] in ("Z", "X", "x"):
            raise ProcessProofError("Process is not a live owned process")
        return {
            k: v
            for k, v in {
                **value,
                "boot": _boot(),
                "namespace": os.stat("/proc/self/ns/pid").st_ino,
            }.items()
            if k != "state"
        }
    except (OSError, ValueError, IndexError) as error:
        raise ProcessProofError("Cannot capture process identity") from error


def _validate(receipt):
    if not supported() or not isinstance(receipt, dict):
        raise ProcessProofError("Missing process receipt")
    if set(receipt) != {"pid", "start", "uid", "ppid", "boot", "namespace"}:
        raise ProcessProofError("Invalid process receipt")
    if any(
        type(receipt[k]) is not int
        for k in ("pid", "start", "uid", "ppid", "namespace")
    ):
        raise ProcessProofError("Invalid numeric process identity")
    if (
        receipt["pid"] <= 1
        or receipt["start"] <= 0
        or receipt["uid"] != os.getuid()
        or receipt["boot"] != _boot()
        or receipt["namespace"] != os.stat("/proc/self/ns/pid").st_ino
    ):
        raise ProcessProofError("Process authority changed")


def _pin(receipt):
    """Return an exact live pidfd, or None when that recorded process is gone."""
    _validate(receipt)
    try:
        fd = _open(receipt["pid"])
    except ProcessLookupError:
        return None
    try:
        try:
            current = _stat(receipt["pid"])
        except FileNotFoundError:
            os.close(fd)
            return None
        if current["start"] != receipt["start"]:
            # PID reuse proves the former process is gone, not authority over
            # its replacement. Close the descriptor without sending a signal.
            os.close(fd)
            return None
        if current["uid"] != receipt["uid"]:
            raise ProcessProofError("Process user changed")
        if select.select([fd], [], [], 0)[0]:
            os.close(fd)
            return None
        return fd
    except BaseException:
        os.close(fd)
        raise


def gone(receipt):
    try:
        fd = _pin(receipt)
        if fd is None:
            return True
        os.close(fd)
        return False
    except (OSError, ValueError, IndexError, ProcessProofError):
        return None


async def retire_renderer(plan, *, grace=2.0):
    """Only after the prior application exits, retire its recorded child.

    The caller must additionally verify its room authority and room absence. This
    function neither allocates resources nor interprets a missing journal as proof.
    """
    try:
        parent, child = plan["application"], plan["renderer"]
        _validate(parent)
        _validate(child)
        if (
            child["ppid"] != parent["pid"]
            or child["pid"] == parent["pid"]
            or child["boot"] != parent["boot"]
        ):
            return False
        if gone(parent) is not True:
            return False
        fd = _pin(child)
        if fd is None:
            return True
        try:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    _send(fd, sig)
                except ProcessLookupError:
                    return True
                deadline = asyncio.get_running_loop().time() + grace
                while asyncio.get_running_loop().time() < deadline:
                    if select.select([fd], [], [], 0)[0]:
                        return True
                    await asyncio.sleep(0.025)
            return bool(select.select([fd], [], [], 0)[0])
        finally:
            os.close(fd)
    except (KeyError, TypeError, OSError, ValueError, IndexError, ProcessProofError):
        return False
