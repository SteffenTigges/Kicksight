"""Teamnamen aus der Trikotfarbe („Team Rot“)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from typing import Sequence


def color_name(lab: Sequence[float]) -> str:
    """Lab (OpenCV-Skala: L 0–255, a/b um 128) → deutscher Farbname, klein geschrieben."""
    L, a, b = float(lab[0]), float(lab[1]) - 128, float(lab[2]) - 128
    chroma = math.hypot(a, b)
    if L > 200 and chroma < 15:
        return "weiß"
    if L < 50:
        return "schwarz"
    if chroma < 12:
        # Dunkle, kaum farbige Trikots (z. B. Navy unter Flutlicht) wirken im Bild grau
        return "dunkel" if L < 140 else "grau"
    hue = math.degrees(math.atan2(b, a)) % 360
    if L < 90 and chroma < 25 and not hue < 60:
        return "dunkel"  # z. B. Navy, Dunkelviolett unter Flutlicht
    for limit, name in ((20, "pink"), (60, "rot"), (80, "orange"), (110, "gelb"), (170, "grün"),
                        (220, "türkis"), (310, "blau"), (340, "lila"), (360, "pink")):
        if hue < limit:
            return name
    return "rot"


def display_bgr(lab: Sequence[float]) -> tuple[int, int, int]:
    """Trikotfarbe als gut sichtbare Zeichenfarbe (dunkle Farben aufgehellt)."""
    px = np.uint8([[np.clip(np.asarray(lab, float), 0, 255)]])
    hsv = cv2.cvtColor(cv2.cvtColor(px, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    hsv[2] = max(hsv[2], 210)
    if hsv[1] > 40:
        hsv[1] = max(hsv[1], 170)
    bgr = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])
