"""Handy-freundlicher PDF-Bericht: Übersicht + eine Seite pro Szene (Standbild + Analyse)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .text import _font

PAGE_W, PAGE_H = 1240, 1754  # A4 bei 150 dpi
MARGIN = 70
INK, GREY, ACCENT = (20, 20, 20), (110, 110, 110), (200, 30, 40)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            test = f"{cur} {w}".strip()
            if draw.textlength(test, font=font) <= width:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


class _Page:
    def __init__(self):
        self.img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        self.draw = ImageDraw.Draw(self.img)
        self.y = MARGIN

    def text(self, text: str, size: int, color=INK, gap: int = 10) -> bool:
        font = _font(size)
        for line in _wrap(self.draw, text, font, PAGE_W - 2 * MARGIN):
            if self.y + size > PAGE_H - MARGIN:
                return False
            self.draw.text((MARGIN, self.y), line, font=font, fill=color)
            self.y += int(size * 1.3)
        self.y += gap
        return True

    def image(self, path: Path):
        im = Image.open(path).convert("RGB")
        w = PAGE_W - 2 * MARGIN
        im = im.resize((w, int(im.height * w / im.width)))
        self.img.paste(im, (MARGIN, self.y))
        self.y += im.height + 24


SECTIONS = (("entstehung", "Entstehung"), ("kipp_moment", "Moment, in dem es kippt"), ("gut", "Gut"),
            ("schlecht", "Schlecht"), ("taktische_idee", "Taktische Idee"))


def make_pdf(scenes: list[tuple[Path, dict, float]], out_path: Path, title: str, notes: list[str] = (),
             formation: tuple[Path, list[str]] | None = None) -> Path:
    """`scenes`: (Standbild, Analyse, Zeit in s). Schreibt ein mehrseitiges PDF."""
    pages = []
    cover = _Page()
    cover.text("KICKSIGHT – SPIELANALYSE", 30, ACCENT, gap=4)
    cover.text(title, 44, gap=30)
    if scenes:
        cover.text("Schlüsselszenen", 34, gap=14)
        for n, (_, a, t) in enumerate(scenes, start=1):
            cover.text(f"{n}.  {int(t // 60):02d}:{int(t % 60):02d}  {a['titel']}", 26, gap=2)
            cover.text(a.get("bildtext", ""), 22, GREY, gap=16)
    else:
        cover.text("Keine aussagekräftigen Szenen gefunden.", 28)
    for note in notes:
        cover.text(note, 22, GREY)
    cover.text("Hinweis: automatische Analyse aus TV-Highlights – Aussagen beziehen sich nur auf die gezeigten "
               "Szenen. Nur für den privaten Gebrauch.", 20, GREY)
    pages.append(cover.img)

    if formation:
        fp = _Page()
        fp.text("Grundformationen (Schätzung)", 36, ACCENT, gap=8)
        fp.text("Aus allen Momenten mit mindestens 9 erkannten Feldspielern eines Teams. Spielrichtung in den "
                "Grafiken immer nach rechts. TV-Bilder zeigen selten alle Spieler – deshalb nur ein Anhaltspunkt.",
                20, GREY, gap=16)
        fp.image(formation[0])
        for line in formation[1]:
            fp.text(line, 24, gap=6)
        pages.append(fp.img)

    for n, (img, a, t) in enumerate(scenes, start=1):
        pg = _Page()
        pg.text(f"Szene {n}  ·  {int(t // 60):02d}:{int(t % 60):02d}  ·  {a.get('phase', '')}", 24, GREY, gap=4)
        pg.text(a["titel"], 36, ACCENT, gap=16)
        pg.image(img)
        pg.text(f"Tortyp: {a.get('tortyp', '')}   ·   Im Fokus: {a.get('team_im_fokus', '')}", 22, GREY, gap=14)
        for key, label in SECTIONS:
            if a.get(key):
                pg.text(label, 28, gap=2)
                if not pg.text(a[key], 25, gap=14):
                    break
        pages.append(pg.img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(out_path, "PDF", resolution=150, save_all=True, append_images=pages[1:])
    return out_path
