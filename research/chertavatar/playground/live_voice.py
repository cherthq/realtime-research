"""Select the demo voice at call admission. Run as a module for private setup."""

import asyncio
import getpass
import os
import sys
import tempfile
from pathlib import Path

from realtime.config import Settings

KEY = Path.home() / ".config/chert/playground.key"


def provider():
    override = os.getenv("CHERT_PLAYGROUND_VOICE")
    if override is not None:
        if override not in ("local", "gpt-live"):
            raise ValueError("Unknown playground voice")
        return override
    return "gpt-live" if KEY.is_file() else "local"


def live_settings(key=None):
    if key is None and not os.getenv("CHERT_PLAYGROUND_VOICE"):
        key = KEY.read_text().strip()
    fields = {} if key is None else {"openai_api_key": key}
    settings = Settings(camera_vision=False, web_search_enabled=False, **fields)
    if not settings.openai_api_key.get_secret_value().strip():
        raise ValueError("GPT-Live requires an OpenAI project key")
    return settings


async def enable(key):
    from gpt_live_trial.agent import LiveAgent

    # Check the actual session handshake without sending any caller audio.
    agent = LiveAgent(live_settings(key), None)
    try:
        await agent.start()
    finally:
        await agent.close()
    KEY.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=KEY.parent) as directory:
        tmp = Path(directory) / "key"
        tmp.touch(mode=0o600, exist_ok=False)
        tmp.write_text(key)
        tmp.replace(KEY)


if __name__ == "__main__":
    if not sys.stdin.isatty():
        sys.exit("Use ssh -t for a hidden terminal prompt.")
    print("Setup opens a short, potentially billable GPT-Live session without audio.")
    print(f"On success the key is saved privately in {KEY} for future calls.")
    try:
        asyncio.run(enable(getpass.getpass("OpenAI project key (hidden): ").strip()))
    except Exception as exc:  # noqa: BLE001 - never print credentials or provider payloads
        sys.exit(
            f"Setup failed ({type(exc).__name__}). Check gpt-live-1.1 access and connectivity. Voice unchanged."
        )
    print("GPT-Live verified. Refresh the playground before starting a new call.")
