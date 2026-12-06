"""Phone-sized captions at the paired media boundary, never in model history.

Sample positions are server playout proxies, not handset receipts. GPT-Live's
transcript deltas do not carry word alignments: cue positions are conservative
availability bounds, with a bounded reveal guard for early answer-sized deltas.
That guard is not word alignment. No extra audio is generated.
"""

from collections import deque, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
import re
import time

import numpy as np
from PIL import Image
from livekit import rtc


from realtime.caption_painter import TilePainter, font, paint_caption, worker_init


_TEXT_WORKER = None


def _text_worker(width):
    global _TEXT_WORKER
    if _TEXT_WORKER is None:
        # Spawn a clean CPU-only process; never fork an initialized CUDA context.
        _TEXT_WORKER = ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn"),
            initializer=worker_init,
            initargs=(os.getpid(),),
        )
        _TEXT_WORKER.submit(paint_caption, width, ())
    return _TEXT_WORKER


class CallOverlay:
    def __init__(self, ledger, width, height, clock=time.monotonic):
        self.ledger, self.width, self.height, self.clock = ledger, width, height, clock
        self.caption_font = font(max(15, round(width / 32)))
        self.status_font = font(max(12, round(width / 42)))
        self.caption_shaped_font = font(self.caption_font.size, shaped=True)
        self.status_shaped_font = font(self.status_font.size, shaped=True)
        self.epoch = None
        self.connected = False
        self.reconnecting = False
        self.input_active = False
        self.awaiting_reply = False
        self.preparing = False
        self.interrupted_until = 0
        self.last_lines = ()
        self.last_words_at = 0
        self.last_playing_at = 0
        self.last_audible_at = float("-inf")
        self.last_caption_sample = 0
        self.schedule = []
        self.cue_count = 0
        self.scheduled_words = []
        self.row_id = None
        self.tiles = {}
        self.native_tiles = {}
        self.painter = TilePainter(width)
        self.text_worker = _text_worker(width)
        self.page_text = None
        self.page_offset = 0
        self.text_widths = OrderedDict()
        self.page_lines = ()
        self.cost_ms = deque(maxlen=2048)
        self.failures = 0
        self.last_status = "Connecting"
        self.caption_entered_at = None
        self.status_entered_at = self.clock()
        self.previous_status = None
        self.caption_job = None
        self.caption_job_key = None
        self.prepared_caption = None
        self.preparation_ms = deque(maxlen=512)
        self.preparation_failures = 0
        self.status_tiles = {}
        for status in (
            "Connecting",
            "Reconnecting",
            "Interrupted",
            "Speaking",
            "Speaking · Listening",
            "Listening",
            "Preparing reply",
            "Thinking",
            "Checking sources",
        ):
            value = self._tile((status,))
            self.status_tiles[status] = self.native_tiles[id(value)]

    def caller(self, active):
        self.input_active = active
        if not active:
            self.awaiting_reply = True

    def response(self, epoch):
        self._reset_text(epoch)
        self.preparing = True
        self.awaiting_reply = False

    def cancel(self, epoch, counted=True):
        self._reset_text(epoch)
        self.preparing = self.awaiting_reply = False
        if counted:
            self.interrupted_until = self.clock() + 0.7

    def _reset_text(self, epoch):
        self.epoch = epoch
        self.last_lines = ()
        self.schedule.clear()
        self.scheduled_words.clear()
        self.cue_count = 0
        self.row_id = None
        self.last_audible_at = float("-inf")
        self.last_caption_sample = 0
        self.caption_entered_at = None
        self.prepared_caption = None

    def _words(self, epoch, sample):
        row = next(
            (
                r
                for r in reversed(self.ledger.rows.values())
                if r.get("speaker") == "assistant" and r.get("epoch") == epoch
            ),
            None,
        )
        if not row or row["state"] == "interrupted":
            return ""
        if row["id"] != self.row_id:
            self.schedule.clear()
            self.scheduled_words.clear()
            self.cue_count = 0
            self.row_id = row["id"]
        cues = row.get("cues", [])
        for position, text in cues[self.cue_count :]:
            words = text.split()
            # Cumulative transcript updates may complete a partial final word.
            common = 0
            while (
                common < min(len(words), len(self.scheduled_words))
                and words[common] == self.scheduled_words[common]
            ):
                common += 1
            self.schedule = self.schedule[:common]
            for index, word in enumerate(words[common:], start=common):
                # A late transcript delta describes speech already produced.
                # Inventing 180 ms per word strands the last words beyond the
                # actual audio tail. Display this phrase at its sample boundary;
                # _page keeps the visible result to two lines.
                # The guard is anchored to the response start, not restarted
                # at each late cue. Five words arriving at 800 ms all fit the
                # one-second spoken tail; a full answer at time zero does not.
                due = max(position, index * 8640)
                self.schedule.append((due, word, position))
            self.scheduled_words = words
        self.cue_count = len(cues)
        total = row.get("total")
        return " ".join(
            word
            for due, word, position in self.schedule
            if due <= sample or (total is not None and position <= total <= sample)
        )

    @staticmethod
    def _needs_shaping(text):
        # Keep complex-script/combining-mark shaping; ordinary English captions
        # can use the considerably cheaper FreeType basic layout on Linux.
        return any(
            not (ord(char) < 0x250 or 0x2000 <= ord(char) <= 0x206F) for char in text
        )

    def _face(self, text, caption):
        if self._needs_shaping(text):
            return self.caption_shaped_font if caption else self.status_shaped_font
        return self.caption_font if caption else self.status_font

    def _width(self, text, caption=True):
        key = (text, caption)
        if key not in self.text_widths:
            face = self._face(text, caption)
            self.text_widths[key] = face.getlength(text)
            if len(self.text_widths) > 1024:
                self.text_widths.popitem(last=False)
        self.text_widths.move_to_end(key)
        return self.text_widths[key]

    def _page(self, text):
        if text == self.page_text:
            return self.page_lines
        if not self.page_text or not text.startswith(self.page_text):
            self.page_offset = 0
        width = self.width - 56
        pages, lines, line = [], [], ""
        # Split overlong tokens too, so URLs cannot extend outside the frame.
        tokens = []
        for match in re.finditer(r"\S+", text[self.page_offset :]):
            word = match.group()
            offset = self.page_offset + match.start()
            if self._width(word) <= width:
                tokens.append((word, offset))
                continue
            part = ""
            for char in word:
                if part and self._width(part + char) > width:
                    tokens.append((part, offset))
                    offset += len(part)
                    part = ""
                part += char
            if part:
                tokens.append((part, offset))
        for word, offset in tokens:
            candidate = f"{line} {word}".strip()
            if line and self._width(candidate) > width:
                lines.append(line)
                line = word
                if len(lines) == 2:
                    pages.append(tuple(lines))
                    lines = []
                    self.page_offset = offset
            else:
                line = candidate
        if line:
            lines.append(line)
        self.page_text = text
        self.page_lines = tuple(lines) if lines else (pages[-1] if pages else ())
        return self.page_lines

    def view(self, epoch, sample, playing, pending=False, audible=None):
        now = self.clock()
        if epoch != self.epoch:
            self._reset_text(epoch)
        if playing and audible is not False:
            self.last_audible_at = now
        speaking = playing and self.last_audible_at != float("-inf")
        if self.reconnecting:
            status = "Reconnecting"
        elif not self.connected:
            status = "Connecting"
        elif now < self.interrupted_until:
            status = "Interrupted"
        elif speaking:
            status = "Speaking · Listening" if self.input_active else "Speaking"
        elif self.input_active:
            status = "Listening"
        elif self.preparing and pending:
            status = "Preparing reply"
        elif self.awaiting_reply:
            status = (
                "Checking sources"
                if self.ledger.lookup_state == "checking"
                else "Thinking"
            )
        else:
            status = "Listening"
        if playing:
            self.last_playing_at = now
            self.awaiting_reply = False
            self.last_caption_sample = max(self.last_caption_sample, sample)
        # Late transcript arrivals can update the last delivered phrase during
        # its existing hold, but cannot expose future/cancelled response text.
        if playing or (
            self.last_caption_sample > 0 and now - self.last_playing_at <= 1.8
        ):
            lines = self._page(self._words(epoch, self.last_caption_sample))
            if lines != self.last_lines:
                if not self.last_lines and lines:
                    self.caption_entered_at = now
                self.last_lines, self.last_words_at = lines, now
        if not playing and not pending:
            self.preparing = False
        age = now - max(self.last_words_at, self.last_playing_at)
        opacity = 1.0 if playing or age <= 1.8 else max(0, 1 - (age - 1.8) / 0.4)
        if status != self.last_status:
            self.previous_status = self.last_status
            self.status_entered_at = now
            self.last_status = status
        return status, self.last_lines if opacity else (), opacity

    def _build_tile(self, lines, caption=False):
        return self.painter.tile(lines, caption)

    def _cache_tile(self, key, prepared):
        value, native = prepared
        if len(self.tiles) >= 32:
            old = self.tiles.pop(next(iter(self.tiles)))
            self.native_tiles.pop(id(old), None)
        self.tiles[key] = value
        self.native_tiles[id(value)] = native
        return value

    def _tile(self, lines, caption=False):
        key = (lines, caption)
        if key not in self.tiles:
            self._cache_tile(key, self._build_tile(lines, caption))
        return self.tiles[key]

    def _native_tile(self, lines, caption=False):
        if not caption and len(lines) == 1 and lines[0] in self.status_tiles:
            return self.status_tiles[lines[0]]
        tile = self._tile(lines, caption)
        return self.native_tiles[id(tile)]

    def _caption_tile(self, lines):
        if self.caption_job is not None and self.caption_job.done():
            try:
                prepared, elapsed = self.caption_job.result()
                self.preparation_ms.append(elapsed)
                epoch, completed_lines = self.caption_job_key
                if epoch == self.epoch:
                    self._cache_tile((completed_lines, True), prepared)
                    # A completed previous page is not selected over newer text.
                    if completed_lines == lines:
                        self.prepared_caption = (epoch, prepared[1])
            except Exception:
                self.preparation_failures += 1
                self.failures += 1
            finally:
                self.caption_job = self.caption_job_key = None
        if not lines:
            return None
        key = (lines, True)
        if key in self.tiles:
            self.prepared_caption = (self.epoch, self.native_tiles[id(self.tiles[key])])
        elif self.caption_job is None:
            self.caption_job_key = (self.epoch, lines)
            self.caption_job = self.text_worker.submit(paint_caption, self.width, lines)
        if self.prepared_caption and self.prepared_caption[0] == self.epoch:
            return self.prepared_caption[1]
        return None

    def render(self, frame, pending=False):
        started = self.clock()
        epoch, sample, valid = frame.playback_position
        status, lines, opacity = self.view(
            epoch, sample, valid, pending, getattr(frame, "playback_audible", None)
        )
        # Pillow blends cached masks in native code, avoiding float RGB arrays
        # and multiple temporary allocations for every published frame.
        rgb = Image.frombytes("RGB", (self.width, self.height), bytes(frame.data))
        # Gentle ease-out on entry only; appending a word never flashes the panel.
        now = self.clock()
        enter = min(1, max(0, (now - (self.caption_entered_at or now)) / 0.18))
        enter = 1 - (1 - enter) ** 3
        status_alpha = min(1, max(0, (now - self.status_entered_at) / 0.18))
        status_alpha = 1 - (1 - status_alpha) ** 3
        tiles = [(self._native_tile((status,)), 14, 14, status_alpha)]
        if self.previous_status and status_alpha < 1:
            tiles.insert(
                0,
                (self._native_tile((self.previous_status,)), 14, 14, 1 - status_alpha),
            )
        tile = self._caption_tile(lines)
        if tile is not None:
            tiles.append(
                (
                    tile,
                    (self.width - tile[0].width) // 2,
                    self.height - 48 - tile[0].height + round(2 * (1 - enter)),
                    opacity * enter,
                )
            )
        for (tile, mask), x, y, alpha in tiles:
            if alpha <= 0:
                continue
            if alpha < 1:
                mask = mask.point([round(value * alpha) for value in range(256)])
            rgb.paste(tile, (x, y), mask)
        result = rtc.VideoFrame(
            self.width, self.height, rtc.VideoBufferType.RGB24, rgb.tobytes()
        )
        result.playback_position = frame.playback_position
        result.playback_audible = getattr(frame, "playback_audible", None)
        self.cost_ms.append((self.clock() - started) * 1000)
        return result

    def snapshot(self):
        costs = list(self.cost_ms)
        return dict(
            enabled=True,
            state=self.last_status,
            failures=self.failures,
            presentation="centered-v5-isolated",
            font=self.caption_font.getname()[0],
            sample_count=len(costs),
            render_median_ms=float(np.median(costs)) if costs else None,
            render_p95_ms=float(np.percentile(costs, 95)) if costs else None,
            preparation_failures=self.preparation_failures,
            preparation_p95_ms=float(np.percentile(self.preparation_ms, 95))
            if self.preparation_ms
            else None,
            pending_text_jobs=int(self.caption_job is not None),
            timing="paired_server_frames_approximate_transcript_cues_not_phone_receipts",
        )
