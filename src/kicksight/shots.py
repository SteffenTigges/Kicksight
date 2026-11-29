"""Kameraschnitte und Weitwinkel-Einstellungen erkennen (Streaming, ein Durchlauf)."""
from __future__ import annotations

import cv2
import numpy as np

GRASS_LO = np.array([35, 60, 40], np.uint8)
GRASS_HI = np.array([85, 255, 255], np.uint8)


def grass_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, GRASS_LO, GRASS_HI)


def pitch_ratio(frame: np.ndarray) -> float:
    small = cv2.resize(frame, (160, max(1, frame.shape[0] * 160 // frame.shape[1])))
    return float(np.count_nonzero(grass_mask(small))) / (small.shape[0] * small.shape[1])


def is_wide_shot(frame: np.ndarray, threshold: float = 0.35) -> bool:
    """Weitwinkel = viel Rasen im Bild. Nahaufnahmen, Jubel, Publikum → False."""
    return pitch_ratio(frame) >= threshold


class ShotTracker:
    """Zählt Kameraeinstellungen; neuer Schnitt bei starker Histogramm-Änderung."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.shot_id = -1
        self._prev: np.ndarray | None = None

    def _hist(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (160, max(1, frame.shape[0] * 160 // frame.shape[1])))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        return cv2.normalize(h, h).astype(np.float32)

    def update(self, frame: np.ndarray) -> tuple[int, bool]:
        hist = self._hist(frame)
        cut = False
        if self._prev is None:
            self.shot_id = 0
        else:
            d = cv2.compareHist(self._prev, hist, cv2.HISTCMP_BHATTACHARYYA)
            if d > self.threshold:
                self.shot_id += 1
                cut = True
        self._prev = hist
        return self.shot_id, cut
