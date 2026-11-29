"""Overlays: Ellipsen unter Spielern in Teamfarbe, Ball-Markierung."""
from __future__ import annotations

import cv2
import numpy as np

from .models import TEAM_OTHER, Detection

# BGR
TEAM_COLORS: dict = {
    0: (255, 80, 0),
    1: (0, 0, 255),
    TEAM_OTHER: (0, 255, 255),
    None: (0, 255, 255),
    "ball": (255, 255, 255),
}


def _ellipse(img: np.ndarray, det: Detection) -> None:
    x1, _, x2, _ = det.bbox
    w = max(6.0, x2 - x1)
    cx, cy = det.foot
    color = TEAM_COLORS.get(det.team, TEAM_COLORS[None])
    axes = (int(0.6 * w), max(3, int(0.18 * w)))
    cv2.ellipse(img, (int(cx), int(cy)), axes, 0, -45, 235, color, 2, cv2.LINE_AA)
    if det.track_id is not None:
        label = str(det.track_id)
        scale = 0.4
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        org = (int(cx - tw / 2), int(cy + axes[1] + th + 4))
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _ball(img: np.ndarray, det: Detection) -> None:
    cx, _ = det.center
    top = det.bbox[1]
    tip = (int(cx), int(top - 8))
    pts = np.array([tip, (tip[0] - 7, tip[1] - 12), (tip[0] + 7, tip[1] - 12)], np.int32)
    cv2.fillPoly(img, [pts], TEAM_COLORS["ball"], cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)


def draw_frame(frame: np.ndarray, detections: list[Detection], ball: Detection | None) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        if det.cls == "player":
            _ellipse(out, det)
    if ball is not None:
        _ball(out, ball)
    return out
