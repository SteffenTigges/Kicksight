"""Markierungen im Freeze-Bild: Ketten, Abstände in Metern, schattierte Fläche, Überschrift."""
from __future__ import annotations

import cv2
import numpy as np

from .draw import TEAM_COLORS
from .pitch import to_pitch
from .scenes import Scene
from .tactics import depth, team_shape
from .text import draw_text, text_size

RED = (40, 40, 230)
WHITE = (255, 255, 255)


def _img_pts(Hinv: np.ndarray, pts) -> np.ndarray:
    return to_pitch(Hinv, pts).astype(int)


def _label(img, text, center, size, color=WHITE, bg=(0, 0, 0)):
    w, h = text_size(text, size)
    return draw_text(img, text, (int(center[0] - w / 2), int(center[1] - h / 2)), size, color, bg=bg)


def _ellipse(img, det, color):
    x1, _, x2, y2 = det["bbox"]
    w = max(8.0, x2 - x1)
    cv2.ellipse(img, (int((x1 + x2) / 2), int(y2)), (int(0.6 * w), max(4, int(0.2 * w))), 0, -45, 235,
                color, 3, cv2.LINE_AA)


def _arrow_down(img, det, color):
    x1, y1, x2, _ = det["bbox"]
    cx, top = int((x1 + x2) / 2), int(y1) - 10
    cv2.arrowedLine(img, (cx, top - 45), (cx, top), color, 5, cv2.LINE_AA, tipLength=0.4)


def headline(scene: Scene, team_name: str, lateral: bool | None = None) -> str:
    if lateral is None:
        lateral = scene.sub == "lateral"
    team = f"TEAM {team_name.upper()}"
    if scene.kind == "kompakt":
        return f"{team} – KOMPAKT GEGEN DEN BALL"
    where = "IN DER ABWEHRKETTE" if lateral else "ZWISCHEN DEN KETTEN"
    return f"{team} – LÜCKE {where} ({scene.value_m:.0f} m)"


def annotate(frame_img: np.ndarray, frame: dict, scene: Scene, side: str, team_name: str,
             alpha: float = 1.0, team_color: tuple[int, int, int] | None = None) -> np.ndarray:
    if alpha <= 0:
        return frame_img.copy()
    out = frame_img.copy()
    dets = frame["detections"]
    shape = team_shape(frame, scene.team, side) if frame.get("homography") else None
    lateral = False
    if shape is not None:
        Hinv = np.linalg.inv(np.array(frame["homography"], float))
        color = team_color or TEAM_COLORS[scene.team]
        is_gap = scene.kind == "luecke"
        lateral = is_gap and scene.sub == "lateral"
        back = sorted(shape.defenders, key=lambda i: dets[i]["pitch"][1])
        mid = sorted(shape.midfielders, key=lambda i: dets[i]["pitch"][1])
        back_img = _img_pts(Hinv, [dets[i]["pitch"] for i in back])
        mid_img = _img_pts(Hinv, [dets[i]["pitch"] for i in mid]) if mid else np.zeros((0, 2), int)

        # Fläche zwischen den Ketten
        if len(mid_img) >= 2:
            poly = cv2.convexHull(np.vstack([back_img, mid_img]).astype(np.int32))  # nie „Fliege“-förmig
            layer = out.copy()
            cv2.fillPoly(layer, [poly], RED if (is_gap and not lateral) else color, cv2.LINE_AA)
            out = cv2.addWeighted(layer, 0.40 if is_gap else 0.35, out, 0.60 if is_gap else 0.65, 0)

        # Kettenlinien
        for pts in (back_img, mid_img):
            if len(pts) >= 2:
                cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, WHITE, 3, cv2.LINE_AA)
        if lateral and shape.lateral_gap_pair:
            a, b = shape.lateral_gap_pair
            pa, pb = _img_pts(Hinv, [dets[a]["pitch"], dets[b]["pitch"]])
            cv2.line(out, tuple(pa), tuple(pb), RED, 6, cv2.LINE_AA)

        for i in shape.defenders + shape.midfielders:
            _ellipse(out, dets[i], color)

        # Gegenspieler in der Lücke
        if is_gap:
            dd = np.median([depth(dets[i]["pitch"][0], side) for i in shape.defenders])
            md = np.median([depth(dets[i]["pitch"][0], side) for i in shape.midfielders]) if mid else dd + 30
            ys = [dets[i]["pitch"][1] for i in shape.defenders]
            for d in dets:
                if d["cls"] == "player" and d.get("team") == 1 - scene.team and d.get("pitch"):
                    dep = depth(d["pitch"][0], side)
                    in_y = min(ys) - 5 <= d["pitch"][1] <= max(ys) + 5
                    if in_y and (dd + 2 <= dep <= md - 2 if not lateral else abs(dep - dd) <= 6):
                        _arrow_down(out, d, RED)

        # Abstände in Metern
        size = max(14, out.shape[0] // 40)
        for (ia, ib), (pa, pb) in zip(zip(back, back[1:]), zip(back_img, back_img[1:])):
            dist = float(np.hypot(*(np.array(dets[ia]["pitch"]) - np.array(dets[ib]["pitch"]))))
            hl = lateral and shape.lateral_gap_pair == (ia, ib)
            out = _label(out, f"{dist:.0f} m", ((pa + pb) / 2 + [0, size * 1.3]), size,
                         WHITE, bg=RED if hl else (0, 0, 0))
        if len(mid_img):
            cb, cm = back_img.mean(axis=0), mid_img.mean(axis=0)
            out = _label(out, f"{shape.line_gap_m:.0f} m", (cb + cm) / 2, int(size * 1.3), WHITE,
                         bg=RED if (is_gap and not lateral) else (0, 0, 0))

    # Überschrift
    hsize = max(18, out.shape[0] // 24)
    out = draw_text(out, headline(scene, team_name, scene.kind == "luecke" and scene.sub == "lateral"),
                    (hsize, hsize), hsize, WHITE, bg=(0, 0, 0))
    if alpha >= 1:
        return out
    return cv2.addWeighted(out, alpha, frame_img, 1 - alpha, 0)
