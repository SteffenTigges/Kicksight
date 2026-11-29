"""Teamnamen aus der Trikotfarbe („Team Rot“)."""
from __future__ import annotations

import math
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
    if L < 90 and chroma < 25 and 200 <= hue <= 320:
        return "dunkelblau"
    for limit, name in ((20, "pink"), (60, "rot"), (80, "orange"), (110, "gelb"), (170, "grün"),
                        (220, "türkis"), (310, "blau"), (340, "lila"), (360, "pink")):
        if hue < limit:
            return name
    return "rot"
