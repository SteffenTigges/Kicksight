"""Rahmen um das Spielbild: Überschrift oben, Erklärung + Legende unten – nichts verdeckt das Spiel."""
from __future__ import annotations

import numpy as np

from .text import draw_text, text_size

BAR = (18, 18, 18)
WHITE, GREY, ACCENT = (255, 255, 255), (170, 170, 170), (60, 60, 230)


def bar_heights(h: int) -> tuple[int, int]:
    return int(round(h * 0.10)), int(round(h * 0.17))


def _wrap(text: str, size: int, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        test = f"{cur} {w}".strip()
        if text_size(test, size)[0] <= width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def compose(img: np.ndarray, title: str, caption: str = "", legend: list[str] = (), label: str = "") -> np.ndarray:
    """Spielbild mit Balken oben (Titel) und unten (Bildtext, Legende). Größe hängt nur von `img` ab."""
    h, w = img.shape[:2]
    top, bottom = bar_heights(h)
    out = np.empty((h + top + bottom, w, 3), np.uint8)
    out[:] = BAR
    out[top:top + h] = img
    pad = max(12, w // 60)
    tsize = max(16, int(top * 0.42))
    x = pad
    if label:
        out = draw_text(out, label, (x, (top - tsize) // 2), tsize, WHITE, bg=ACCENT, pad=6)
        x += text_size(label, tsize)[0] + pad * 2
    if title:
        out = draw_text(out, title, (x, (top - tsize) // 2), tsize, WHITE)
    csize = max(14, int(bottom * 0.20))
    y = top + h + max(6, bottom // 10)
    for line in _wrap(caption, csize, w - 2 * pad)[:2]:
        out = draw_text(out, line, (pad, y), csize, WHITE)
        y += int(csize * 1.3)
    if legend:
        lsize = max(12, int(csize * 0.85))
        out = draw_text(out, "   ".join(legend), (pad, y + 2), lsize, GREY)
    return out


def title_card(size: tuple[int, int], heading: str, title: str, caption: str = "") -> np.ndarray:
    """Zwischentafel für das Gesamtvideo (gleiche Größe wie die Clips)."""
    w, h = size
    out = np.empty((h, w, 3), np.uint8)
    out[:] = BAR
    big, mid, small = max(24, h // 14), max(20, h // 20), max(16, h // 30)
    y = int(h * 0.33)
    out = draw_text(out, heading, ((w - text_size(heading, mid)[0]) // 2, y), mid, GREY)
    y += int(mid * 1.8)
    for line in _wrap(title, big, int(w * 0.9))[:2]:
        out = draw_text(out, line, ((w - text_size(line, big)[0]) // 2, y), big, WHITE)
        y += int(big * 1.3)
    y += int(small * 0.8)
    for line in _wrap(caption, small, int(w * 0.8))[:3]:
        out = draw_text(out, line, ((w - text_size(line, small)[0]) // 2, y), small, GREY)
        y += int(small * 1.4)
    return out
