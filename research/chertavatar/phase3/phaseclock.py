"""Isolate the temporal coordinate used by the two cross-modal paths.

Use only for a single-owner offline diagnostic. The audio latent timestamps
are measured in seconds. Offsetting both ends of each interval moves its
rotary center while preserving the size of every audio interval. The global probe moves audio.
The local probe moves only quiet video intervals. Neither moves the PCM,
self-attention coordinates or playback clock.
"""

from contextlib import contextmanager
from unittest.mock import patch

TICKS = {"align0": 0, "plus2": 2, "minus2": -2, "plus4": 4, "minus4": -4}


# A negative offset to a silent video query samples earlier audio. No offset
# is allowed on a speaking interval. Look at most seven ticks past each
# eight-tick group, always within the same 23-tick packet.
HOLDS = {"hold0": 0, "hold2": 2, "hold4": 4, "hold6": 6}


def quiet_groups(packet):
    import numpy as np

    if packet.dtype != np.int16 or packet.ndim != 2 or packet.shape[0] != 23:
        raise ValueError("Expected sixteen audio ticks plus seven lookahead ticks")
    power = np.mean(np.square(packet.astype(np.float32)), axis=1)
    # The two thresholds leave a conservative margin for low-level speech.
    quiet = power < 32768**2 * 10.0 ** (-48.0 / 10)
    voice = power >= 32768**2 * 10.0 ** (-42.0 / 10)
    return tuple(
        bool(quiet[i : i + 8].all() and voice[i + 8 : i + 15].any()) for i in (0, 8)
    )


def delay_quiet(pos, start, affected, ticks):
    if (
        start not in (0, 16)
        or pos.ndim != 4
        or pos.shape[:2] != (1, 1)
        or pos.shape[-1] != 2
        or pos.shape[2] != 12 * 192
        or len(affected) != 2
        or ticks not in HOLDS.values()
    ):
        raise ValueError("Expected two history blocks and four current video groups")
    if not ticks or not any(affected):
        return pos
    edited = pos.clone()
    for j, applies in enumerate(affected):
        if applies:
            i = 8 + start // 8 + j
            edited[:, :, i * 192 : (i + 1) * 192] -= ticks / 25
    return edited


def quiet_clock(model, method, start, packet):
    affected = quiet_groups(packet)

    def change(pos):
        return delay_quiet(pos, start, affected, HOLDS[method])

    return remap(model.video_args_preprocessor, change)


def clock(model, ticks):
    if type(ticks) is not int or (ticks not in TICKS.values() and not -7 <= ticks < 0):
        raise ValueError("Unsupported offset")
    return remap(
        model.audio_args_preprocessor, lambda pos: pos + ticks / 25 if ticks else pos
    )


@contextmanager
def remap(pre, change):
    simple = pre.simple_preprocessor
    prepare = pre.prepare
    calls = 0

    def prepare_modality(modality, cross_modality=None):
        nonlocal calls
        if cross_modality is None:
            return prepare(modality, cross_modality)
        # Capture after any per-evaluation schedule wrapper was installed.
        # An earlier bound method bypasses both fills and hits for these two calls.
        embed = simple._prepare_positional_embeddings
        count = 0

        def embed_cross(**kw):
            nonlocal count
            count += 1
            pos = kw["positions"]
            if count == 1 and pos is modality.positions:
                return embed(**kw)
            if (
                count != 2
                or pos.shape != modality.positions[:, :1].shape
                or kw["inner_dim"] != pre.audio_cross_attention_dim
                or kw["max_pos"] != [pre.cross_pe_max_pos]
                or not kw["use_middle_indices_grid"]
            ):
                raise ValueError("Unexpected audio positional embedding call")
            kw["positions"] = change(pos)
            return embed(**kw)

        with patch.object(simple, "_prepare_positional_embeddings", embed_cross):
            out = prepare(modality, cross_modality)
        if count != 2:
            raise ValueError("Missing audio self or audiovisual rotation")
        calls += 1
        return out

    with patch.object(pre, "prepare", prepare_modality):
        yield
    if not calls:
        raise ValueError("Audio position intervention was bypassed")
