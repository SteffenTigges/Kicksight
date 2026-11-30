"""Claudes Zeichenbefehle exakt ins Freeze-Bild umsetzen (Positionen aus den Tracking-Daten)."""
from __future__ import annotations

import cv2
import numpy as np

from .package import team_color
from .pitch import to_pitch
from .text import draw_text, text_size

COLORS = {"rot": (40, 40, 235), "gelb": (0, 220, 255), "weiss": (255, 255, 255)}
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
LAUFWEG_S = 2.0


def _color(name: str | None, det: dict | None, data: dict) -> tuple[int, int, int]:
    if name in COLORS:
        return COLORS[name]
    return team_color(data, det.get("team")) if det else WHITE


def _foot(det: dict) -> tuple[int, int]:
    x1, _, x2, y2 = det["bbox"]
    return int((x1 + x2) / 2), int(y2)


def _dashed(img, pts, color, thick, dash=18, gap=12):
    pts = [np.array(p, float) for p in pts]
    carry = 0.0
    for a, b in zip(pts, pts[1:]):
        seg = b - a
        length = float(np.hypot(*seg))
        if length < 1:
            continue
        d = carry
        while d < length:
            e = min(d + dash, length)
            cv2.line(img, tuple((a + seg * d / length).astype(int)), tuple((a + seg * e / length).astype(int)),
                     color, thick, cv2.LINE_AA)
            d = e + gap
        carry = d - length


def _arrow_head(img, tip, prev, color, size):
    v = np.array(tip, float) - np.array(prev, float)
    n = float(np.hypot(*v))
    if n < 1:
        return
    v /= n
    left = np.array(tip) - v * size + np.array([-v[1], v[0]]) * size * 0.6
    right = np.array(tip) - v * size - np.array([-v[1], v[0]]) * size * 0.6
    cv2.fillPoly(img, [np.array([tip, left, right], np.int32)], color, cv2.LINE_AA)


def _label(img, text, center, size, color=WHITE, bg=BLACK):
    if not text:
        return img
    w, h = text_size(text, size)
    x = int(min(max(4, center[0] - w / 2), img.shape[1] - w - 8))
    y = int(min(max(4, center[1] - h / 2), img.shape[0] - h - 8))
    return draw_text(img, text, (x, y), size, color, bg=bg)


def _window(freeze_idx: int, data: dict, zeitraum: str | None) -> tuple[float, float]:
    fps = float(data["video"]["fps"])
    if zeitraum == "danach":
        return freeze_idx, freeze_idx + LAUFWEG_S * fps
    return freeze_idx - LAUFWEG_S * fps, freeze_idx


def _trail(track_id: int, freeze_idx: int, data: dict, Hinv: np.ndarray, zeitraum: str | None = None,
           shot_id: int | None = None) -> list[tuple[int, int]]:
    lo, hi = _window(freeze_idx, data, zeitraum)
    pts = []
    for f in data["frames"]:
        if lo <= f["index"] <= hi and (shot_id is None or f["shot_id"] == shot_id):
            for d in f["detections"]:
                if d.get("track_id") == track_id and d["cls"] == "player" and d.get("pitch"):
                    pts.append(d["pitch"])
    if len(pts) < 3:
        return []
    return [tuple(p) for p in to_pitch(Hinv, pts).astype(int)]


NUM_GLYPHS = "①②③④⑤⑥⑦⑧⑨"


def _badge(img, n: int, center, size, color):
    """Kleine Nummer im Kreis statt Text im Bild – die Erklärung steht in der Legende unter dem Bild."""
    cx = int(min(max(size, center[0]), img.shape[1] - size))
    cy = int(min(max(size, center[1]), img.shape[0] - size))
    r = int(size * 0.75)
    cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, BLACK, 2, cv2.LINE_AA)
    tw, th = text_size(str(n), size)
    txt = BLACK if sum(color) > 500 else WHITE
    return draw_text(img, str(n), (cx - tw // 2, cy - th // 2 - size // 5), size, txt)


def render_analysis(img: np.ndarray, frame: dict, analysis: dict, numbers: dict[int, int],
                    data: dict) -> tuple[np.ndarray, list[str]]:
    """Zeichnet Claudes Markierungen. Gibt (Bild, Legende) zurück – Texte stehen NICHT im Bild."""
    out = img.copy()
    h, w = out.shape[:2]
    by_tid = {d.get("track_id"): d for d in frame["detections"] if d["cls"] == "player"}
    det_of = {n: by_tid[t] for n, t in numbers.items() if t in by_tid}
    H = np.array(frame["homography"], float) if frame.get("homography") else None
    Hinv = np.linalg.inv(H) if H is not None else None
    thick = max(3, h // 270)
    size = max(16, h // 42)
    labels: list[tuple[str, tuple[float, float], tuple[int, int, int]]] = []  # → nummerierte Legende
    tags: list[tuple[str, tuple[float, float], tuple[int, int, int]]] = []  # kurze Messwerte („24 m“)

    for m in analysis.get("markierungen", []):
        typ = m.get("typ")
        ids = [n for n in m.get("spieler", []) if n in det_of]
        text = m.get("beschriftung", "")
        if typ == "kreis":
            for n in ids:
                d = det_of[n]
                c = _color(m.get("farbe"), d, data)
                x1, _, x2, _ = d["bbox"]
                bw = max(14.0, x2 - x1)
                cv2.ellipse(out, _foot(d), (int(0.75 * bw), max(6, int(0.25 * bw))), 0, 0, 360, c, thick, cv2.LINE_AA)
                if text:
                    labels.append((text, (_foot(d)[0], d["bbox"][1] - size * 1.2), c))
        elif typ == "pfeil" and m.get("von") in det_of and m.get("nach") in det_of:
            a, b = _foot(det_of[m["von"]]), _foot(det_of[m["nach"]])
            c = _color(m.get("farbe"), det_of[m["von"]], data) if m.get("farbe") else (WHITE if m.get("art") == "pass" else COLORS["gelb"])
            v = np.array(b, float) - np.array(a, float)
            end = tuple((np.array(b) - v / max(1.0, np.hypot(*v)) * size).astype(int))
            if m.get("art") == "lauf":
                _dashed(out, [a, end], c, thick)
            else:
                cv2.line(out, a, end, c, thick, cv2.LINE_AA)
            _arrow_head(out, end, a, c, size)
            labels.append((text, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - size), c))
        elif typ == "ballweg" and Hinv is not None:
            from .ballflow import ball_path

            lo, hi = _window(frame["index"], data, m.get("zeitraum") or "danach")
            path = [p for p in ball_path([f for f in data["frames"] if f["shot_id"] == frame["shot_id"]], lo, hi)]
            if len(path) >= 2:
                pts = [tuple(p) for p in to_pitch(Hinv, path).astype(int)]
                c = _color(m.get("farbe") or "weiss", None, data)
                cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, BLACK, thick + 3, cv2.LINE_AA)
                cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, c, thick, cv2.LINE_AA)
                _arrow_head(out, pts[-1], pts[max(0, len(pts) - 4)], c, size)
                labels.append((text, (pts[len(pts) // 2][0], pts[len(pts) // 2][1] - size), c))
        elif typ == "laufweg" and ids and Hinv is not None:
            d = det_of[ids[0]]
            pts = _trail(d["track_id"], frame["index"], data, Hinv, m.get("zeitraum"), frame["shot_id"])
            if pts:
                c = _color(m.get("farbe") or "gelb", d, data)
                _dashed(out, pts, c, thick)
                _arrow_head(out, pts[-1], pts[max(0, len(pts) - 4)], c, size)
                if text:
                    labels.append((text, (pts[len(pts) // 2][0], pts[len(pts) // 2][1] - size), c))
        elif typ == "kette" and len(ids) >= 2:
            key = (lambda n: det_of[n]["pitch"][1]) if all(det_of[n].get("pitch") for n in ids) else (lambda n: _foot(det_of[n])[0])
            pts = [_foot(det_of[n]) for n in sorted(ids, key=key)]
            c = _color(m.get("farbe") or "weiss", det_of[ids[0]], data)
            cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, c, thick, cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, p, thick + 2, c, -1, cv2.LINE_AA)
            mid = pts[len(pts) // 2]
            labels.append((text, (mid[0], mid[1] + size * 1.4), c))
        elif typ == "zone" and len(ids) >= 3:
            pts = np.array([_foot(det_of[n]) for n in ids], np.int32)
            hull = cv2.convexHull(pts)
            c = _color(m.get("farbe") or "rot", det_of[ids[0]], data)
            layer = out.copy()
            cv2.fillPoly(layer, [hull], c, cv2.LINE_AA)
            out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
            cv2.polylines(out, [hull], True, c, max(2, thick - 1), cv2.LINE_AA)
            cx, cy = pts.mean(axis=0)
            labels.append((text, (cx, cy), c))
        elif typ == "abstand" and len(ids) == 2:
            da, db = det_of[ids[0]], det_of[ids[1]]
            if da.get("pitch") and db.get("pitch"):
                a, b = _foot(da), _foot(db)
                c = _color(m.get("farbe") or "weiss", da, data)
                cv2.line(out, a, b, c, max(2, thick - 1), cv2.LINE_AA)
                for p in (a, b):
                    cv2.circle(out, p, thick + 1, c, -1, cv2.LINE_AA)
                dist = float(np.hypot(da["pitch"][0] - db["pitch"][0], da["pitch"][1] - db["pitch"][1]))
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                tags.append((f"{dist:.0f} m", mid, c))
                labels.append((text, (mid[0], mid[1] - size * 1.4), c))

    tag_size = max(14, h // 55)
    for text, pos, c in tags:
        out = _label(out, text, pos, tag_size, color=BLACK if sum(c) > 500 else WHITE, bg=c)
    legend = []
    for text, pos, c in labels:  # zuletzt, damit nichts darüber gezeichnet wird
        if not text:
            continue
        n = len(legend) + 1
        out = _badge(out, n, pos, size, c)
        legend.append(f"{NUM_GLYPHS[n - 1] if n <= len(NUM_GLYPHS) else n} {text}")
    return out, legend
