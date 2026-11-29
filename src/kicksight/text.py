"""Text ins Bild schreiben – mit Umlauten (cv2.putText kann das nicht)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/Library/Fonts/Arial Bold.ttf"),
]


@lru_cache(maxsize=16)
def _font(size: int):
    for p in _FONT_CANDIDATES:
        if p.is_file():
            return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def text_size(text: str, size: int) -> tuple[int, int]:
    x0, y0, x1, y1 = _font(size).getbbox(text)
    return x1 - x0, y1 - y0


def draw_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    size: int,
    color: tuple[int, int, int],
    bg: tuple[int, int, int] | None = None,
    pad: int | None = None,
) -> np.ndarray:
    """Schreibt `text` mit linker oberer Ecke bei `org`. BGR rein und raus (Kopie)."""
    pil = Image.fromarray(img[:, :, ::-1])
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    x0, y0, x1, y1 = draw.textbbox(org, text, font=font)
    if bg is not None:
        p = pad if pad is not None else max(4, size // 4)
        draw.rectangle((x0 - p, y0 - p, x1 + p, y1 + p), fill=bg[::-1])
    draw.text(org, text, font=font, fill=color[::-1])
    return np.asarray(pil)[:, :, ::-1].copy()
