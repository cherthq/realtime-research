"""Bounded CPU text rasterization, isolated from the media publisher's GIL."""

from collections import OrderedDict
from pathlib import Path
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, *, shaped=False):
    for path in (
        Path(__file__).parent / "assets/fonts/InterMedium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if Path(path).is_file():
            face = ImageFont.truetype(
                path, size, layout_engine=None if shaped else ImageFont.Layout.BASIC
            )
            return face
    return ImageFont.load_default(size=size)


def needs_shaping(text):
    return any(not (ord(c) < 0x250 or 0x2000 <= ord(c) <= 0x206F) for c in text)


class TilePainter:
    def __init__(self, width):
        self.width = width
        self.faces = {}
        for caption, size in [
            (True, max(15, round(width / 32))),
            (False, max(12, round(width / 42))),
        ]:
            for shaped in [False, True]:
                self.faces[caption, shaped] = font(size, shaped=shaped)
        self.glyphs = OrderedDict()

    def glyph(self, text, caption):
        key = (text, caption)
        if key not in self.glyphs:
            face = self.faces[caption, needs_shaping(text)]
            image = Image.new("L", (self.width + 16, face.size * 3))
            ImageDraw.Draw(image).text((4, 0), text, font=face, fill=255)
            box = image.getbbox() or (0, 0, max(1, image.width), max(1, image.height))
            self.glyphs[key] = (image.crop(box), box[1])
            if len(self.glyphs) > 64:
                self.glyphs.popitem(last=False)
        self.glyphs.move_to_end(key)
        return self.glyphs[key]

    def tile(self, lines, caption=False):
        step = round(self.faces[caption, False].size * 1.4)
        glyphs = [self.glyph(line, caption) for line in lines]
        top = min(y + i * step for i, (_, y) in enumerate(glyphs))
        bottom = max(y + glyph.height + i * step for i, (glyph, y) in enumerate(glyphs))
        pad_x, pad_y = (16, 12) if caption else (12, 8)
        w = min(self.width - 24, max(g.width for g, _ in glyphs) + 2 * pad_x)
        h = max(28, math.ceil(bottom - top) + 2 * pad_y)
        tile = Image.new("RGBA", (w, h), (20, 20, 22, 0))
        edge = Image.new("L", (w * 2, h * 2))
        ImageDraw.Draw(edge).rounded_rectangle(
            (0, 0, w * 2 - 1, h * 2 - 1),
            radius=(16 if caption else h / 2) * 2,
            fill=190,
        )
        tile.putalpha(edge.resize((w, h), Image.Resampling.LANCZOS))
        origin_y = (h - (bottom - top)) / 2 - top
        for i, (glyph, y) in enumerate(glyphs):
            tile.paste(
                (250, 250, 252, 255),
                (round((w - glyph.width) / 2), round(origin_y + y + i * step)),
                glyph,
            )
        return np.asarray(tile).copy(), (tile.convert("RGB"), tile.getchannel("A"))


_PAINTERS = OrderedDict()


def paint_caption(width, lines):
    started = time.perf_counter()
    if width not in _PAINTERS:
        _PAINTERS[width] = TilePainter(width)
        if len(_PAINTERS) > 2:
            _PAINTERS.popitem(last=False)
    _PAINTERS.move_to_end(width)
    tile = _PAINTERS[width].tile(lines, True) if lines else None
    return tile, (time.perf_counter() - started) * 1000


def worker_init(parent_pid):
    # Linux deployments may terminate the backend instead of running Python's
    # exit hooks. Do not leave the CPU painter alive after its owner disappears.
    if sys.platform == "linux":
        import ctypes
        import signal

        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Could not bind caption worker lifetime")
        if os.getppid() != parent_pid:
            os._exit(0)
