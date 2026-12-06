"""Identify the code actually imported, without exposing host paths or secrets."""

from functools import lru_cache
import hashlib
from pathlib import Path
import sys


def source_release():
    modules = (
        "realtime.app",
        "realtime.worker",
        "realtime.transcripts",
        "realtime.call_overlay",
        "realtime.conversation_timing",
        "realtime.cancel_control",
        "realtime.microphone_queue",
        "realtime.paired_handoff",
        "facetime_runtime.direct",
        "avatar_config_runtime.recording",
        "gpt_live_trial.agent",
        "gpt_live_trial.delegation",
    )
    # App construction may request health before the worker/provider modules
    # are imported. Do not cache that partial inventory forever.
    sources = tuple(
        (name, getattr(sys.modules.get(name), "__file__", None)) for name in modules
    )
    return _manifest(sources)


@lru_cache(maxsize=4)
def _manifest(sources):
    hashes = {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for name, path in sources
        if path
    }
    digest = hashlib.sha256(repr(sorted(hashes.items())).encode()).hexdigest()
    return dict(
        revision="facetime-repair-20261204",
        loaded_source_sha256=digest,
        modules=hashes,
        not_loaded=[name for name, path in sources if not path],
        qualification="server_candidate_not_phone_qualified",
    )
