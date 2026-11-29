"""2D-Taktikkarte (Radar) von oben."""
from __future__ import annotations

import cv2
import numpy as np

from .draw import TEAM_COLORS
from .models import Detection
from .pitch import PITCH_LENGTH, PITCH_LINES, PITCH_VERTICES, PITCH_WIDTH

MARGIN = 10
BG = (40, 90, 40)
LINE = (220, 220, 220)


def radar_xy(p: tuple[float, float], width: int) -> tuple[int, int]:
    s = width / PITCH_LENGTH
    return int(round(MARGIN + p[0] * s)), int(round(MARGIN + p[1] * s))


def _base(width: int) -> np.ndarray:
    h = round(width * PITCH_WIDTH / PITCH_LENGTH)
    img = np.zeros((h + 2 * MARGIN, width + 2 * MARGIN, 3), np.uint8)
    img[:] = BG
    for a, b in PITCH_LINES:
        cv2.line(img, radar_xy(PITCH_VERTICES[a], width), radar_xy(PITCH_VERTICES[b], width), LINE, 1, cv2.LINE_AA)
    s = width / PITCH_LENGTH
    cv2.circle(img, radar_xy((PITCH_LENGTH / 2, PITCH_WIDTH / 2), width), int(9.15 * s), LINE, 1, cv2.LINE_AA)
    return img


def render_radar(
    players: list[Detection], ball: Detection | None, width: int = 420, calibrated: bool = True
) -> np.ndarray:
    img = _base(width)
    if not calibrated:
        cv2.putText(img, "keine Kalibrierung", (MARGIN + 8, MARGIN + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return img
    for d in players:
        if d.pitch is None:
            continue
        color = TEAM_COLORS[None] if d.role == "referee" else TEAM_COLORS.get(d.team, TEAM_COLORS[None])
        c = radar_xy(d.pitch, width)
        cv2.circle(img, c, 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, c, 5, (0, 0, 0), 1, cv2.LINE_AA)
    if ball is not None and ball.pitch is not None:
        cv2.circle(img, radar_xy(ball.pitch, width), 3, TEAM_COLORS["ball"], -1, cv2.LINE_AA)
    return img
