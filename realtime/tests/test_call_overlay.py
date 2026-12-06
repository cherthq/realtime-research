import numpy as np
from livekit import rtc
from realtime.call_overlay import CallOverlay
from realtime.playback import tag
from realtime.transcripts import TranscriptLedger


def setup():
    now = [10.0]
    ledger = TranscriptLedger()
    overlay = CallOverlay(ledger, 512, 384, clock=lambda: now[0])
    return ledger, overlay, now


def test_playback_not_generation_controls_speaking_and_caption():
    ledger, overlay, _ = setup()
    overlay.connected = True
    overlay.response(2)
    ledger.begin("reply", 2)
    ledger.cue("reply", 4800, "I can see a tomato.")
    assert overlay.view(2, 0, False, True)[:2] == ("Preparing reply", ())
    assert overlay.view(2, 0, True, True)[:2] == ("Speaking", ())
    assert overlay.view(2, 4800, True, True)[1] == ("I",)
    assert overlay.view(2, 48000, True, True)[1] == ("I can see a tomato.",)


def test_silent_preroll_is_preparing_not_speaking():
    _, overlay, _ = setup()
    overlay.connected = True
    overlay.response(2)
    assert overlay.view(2, 0, True, True, audible=False)[0] == "Preparing reply"
    assert overlay.view(2, 1920, True, True, audible=True)[0] == "Speaking"


def test_late_phrase_during_tail_remains_visible_and_future_words_stay_hidden():
    ledger, overlay, now = setup()
    overlay.connected = True
    ledger.begin("reply", 2)
    overlay.view(2, 48000, True, True)
    ledger.cue("reply", 38400, "Those were the last words.")
    ledger.cue("reply", 96000, "Those were the last words. Future words stay hidden.")
    now[0] += 0.1
    assert overlay.view(2, 0, False)[1] == ("Those were the last words.",)
    now[0] += 2.3
    assert overlay.view(2, 0, False)[1] == ()


def test_cancel_drops_old_text_even_with_late_provider_updates():
    ledger, overlay, now = setup()
    overlay.connected = True
    overlay.response(2)
    ledger.begin("old", 2)
    ledger.cue("old", 0, "Old answer")
    assert overlay.view(2, 48000, True, True)[1]
    overlay.cancel(3)
    ledger.cue("old", 48000, "Old answer continues")
    assert overlay.view(3, 0, False)[:2] == ("Interrupted", ())
    now[0] += 0.8
    assert overlay.view(3, 0, False)[0] == "Listening"
    # Internal epoch transitions must not display an interruption.
    overlay.cancel(4, counted=False)
    overlay.response(5)
    assert overlay.view(5, 0, False, True)[0] == "Preparing reply"


def test_overlap_lookup_and_reconnect():
    ledger, overlay, _ = setup()
    assert overlay.view(0, 0, False)[0] == "Connecting"
    overlay.connected = True
    overlay.caller(True)
    assert overlay.view(0, 0, True)[0] == "Speaking · Listening"
    overlay.caller(False)
    ledger.begin_lookup("tool")
    assert overlay.view(0, 0, False)[0] == "Checking sources"
    ledger.end_lookup("tool")
    assert overlay.view(0, 0, False)[0] == "Thinking"
    overlay.reconnecting = True
    assert overlay.view(0, 0, False)[0] == "Reconnecting"


def test_caption_hold_then_fade_without_stale_return():
    ledger, overlay, now = setup()
    overlay.connected = True
    ledger.begin("reply", 1)
    ledger.cue("reply", 0, "Hello there")
    assert overlay.view(1, 48000, True)[1] == ("Hello there",)
    now[0] += 1.9
    assert 0 < overlay.view(1, 0, False)[2] < 1
    now[0] += 0.4
    assert overlay.view(1, 0, False)[1] == ()


def test_incremental_words_revisions_and_maximum_two_lines():
    ledger, overlay, _ = setup()
    ledger.begin("reply", 1)
    ledger.cue("reply", 0, "Hel")
    assert overlay.view(1, 0, True)[1] == ("Hel",)
    ledger.cue("reply", 0, "Hello, this is a long answer " + "words " * 80)
    lines = overlay.view(1, 4800, True)[1]
    assert lines == ("Hello,",)  # no full answer before it plays
    for sample in range(0, 1000000, 1920):
        lines = overlay.view(1, sample, True)[1]
        assert len(lines) <= 2
        assert all(overlay.caption_font.getlength(line) <= 456 for line in lines)
    assert len(overlay._page("https://" + "a" * 500)) <= 2


def test_compositing_preserves_source_face_geometry_and_sample_tag():
    ledger, overlay, _ = setup()
    overlay.connected = True
    ledger.begin("reply", 1)
    ledger.cue("reply", 0, "That looks like a tomato.")
    source = np.full((384, 512, 3), 120, np.uint8)
    frame = tag(
        rtc.VideoFrame(512, 384, rtc.VideoBufferType.RGB24, source.tobytes()),
        1,
        48000,
        True,
    )
    result = overlay.render(frame)
    out = np.frombuffer(result.data, np.uint8).reshape(source.shape)
    assert result.playback_position == frame.playback_position
    assert np.array_equal(np.frombuffer(frame.data, np.uint8), source.ravel())
    assert np.array_equal(out[90:260, 80:430], source[90:260, 80:430])
    assert np.array_equal(out[-48:], source[-48:])  # room for existing branding
    assert not np.array_equal(out, source)


def test_visible_text_is_centered_inside_panels():
    _, overlay, _ = setup()
    for lines, caption in [
        (("Speaking",), False),
        (("Listening",), False),
        (("jumpy, quietly.",), True),
        (("That looks like a tomato.", "What are you making with it?"), True),
    ]:
        tile = overlay._tile(lines, caption)
        ink = (tile[:, :, :3].min(axis=2) > 150) & (tile[:, :, 3] > 200)
        ys, xs = np.where(ink)
        assert abs(int(ys.min()) - (tile.shape[0] - 1 - int(ys.max()))) <= 2
        # Each caption line must be centered, not just the longest line.
        occupied_rows = np.flatnonzero(ink.any(axis=1))
        groups = np.split(occupied_rows, np.where(np.diff(occupied_rows) > 1)[0] + 1)
        for group in groups:
            columns = np.flatnonzero(ink[group].any(axis=0))
            assert (
                abs(int(columns.min()) - (tile.shape[1] - 1 - int(columns.max()))) <= 2
            )
        assert overlay._tile(lines, caption) is tile


def test_changing_captions_can_evict_cached_tiles_without_losing_status_or_media():
    ledger, overlay, now = setup()
    overlay.connected = True
    source = np.full((384, 512, 3), 120, np.uint8)
    for index in range(45):
        overlay.response(index)
        ledger.begin(f"reply-{index}", index)
        ledger.cue(f"reply-{index}", 0, f"Response number {index} is ready.")
        now[0] += 1
        frame = tag(
            rtc.VideoFrame(512, 384, rtc.VideoBufferType.RGB24, source.tobytes()),
            index,
            48000,
            True,
        )
        rendered = overlay.render(frame)
        assert rendered.playback_position == frame.playback_position
        assert len(overlay.tiles) <= 32
        assert len(overlay.native_tiles) <= 32
    assert overlay.snapshot()["failures"] == 0


class DeferredTextWorker:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        self.jobs.append((fn, args, future))
        return future

    def finish(self, index):
        fn, args, future = self.jobs[index]
        future.set_result(fn(*args))


def test_text_preparation_is_bounded_and_skips_obsolete_pages(monkeypatch):
    worker = DeferredTextWorker()
    monkeypatch.setattr("realtime.call_overlay._TEXT_WORKER", worker)
    _, overlay, _ = setup()
    overlay.response(1)
    assert overlay._caption_tile(("First page",)) is None
    for index in range(20):
        assert overlay._caption_tile((f"New page {index}",)) is None
    assert len(worker.jobs) == 1
    worker.finish(0)
    assert overlay._caption_tile(("Latest page",)) is None
    assert len(worker.jobs) == 2
    worker.finish(1)
    assert overlay._caption_tile(("Latest page",)) is not None
    assert overlay.caption_job is None
    assert overlay.snapshot()["preparation_failures"] == 0


def test_cancel_discards_late_prepared_caption_and_keeps_status_immediate(monkeypatch):
    worker = DeferredTextWorker()
    monkeypatch.setattr("realtime.call_overlay._TEXT_WORKER", worker)
    _, overlay, _ = setup()
    overlay.connected = True
    overlay.response(1)
    overlay._caption_tile(("Old answer",))
    overlay.cancel(2)
    worker.finish(0)
    assert overlay._caption_tile(()) is None
    assert overlay.prepared_caption is None
    assert (("Old answer",), True) not in overlay.tiles
    assert overlay.view(2, 0, False)[0] == "Interrupted"
    assert overlay._native_tile(("Interrupted",)) is not None
    overlay.response(3)
    assert overlay._caption_tile(("New answer",)) is None
    worker.finish(1)
    assert overlay._caption_tile(("New answer",)) is not None


def test_background_caption_failure_is_observable_without_stopping_video(monkeypatch):
    worker = DeferredTextWorker()
    monkeypatch.setattr("realtime.call_overlay._TEXT_WORKER", worker)
    _, overlay, _ = setup()
    overlay.response(1)
    overlay._caption_tile(("Caption",))
    worker.jobs[0][2].set_exception(RuntimeError("Synthetic font failure"))
    assert overlay._caption_tile(()) is None
    assert overlay.snapshot()["failures"] == 1
    assert overlay.snapshot()["preparation_failures"] == 1
    pixels = bytes([120]) * (512 * 384 * 3)
    frame = tag(
        rtc.VideoFrame(512, 384, rtc.VideoBufferType.RGB24, pixels), 1, 0, False
    )
    assert overlay.render(frame).playback_position == frame.playback_position
