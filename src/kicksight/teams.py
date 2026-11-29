"""Teams automatisch über Trikotfarben zuordnen."""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .models import TEAM_OTHER, BBox
from .shots import grass_mask


def to_lab(bgr) -> np.ndarray:
    px = np.uint8([[np.clip(np.asarray(bgr, float), 0, 255)]])
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def jersey_color(frame: np.ndarray, bbox: BBox) -> np.ndarray | None:
    """Median-Farbe (Lab) des Oberkörpers, Rasenpixel ausgeblendet."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 8:
        return None
    H, W = frame.shape[:2]
    cx1, cx2 = int(max(0, x1 + 0.25 * w)), int(min(W, x1 + 0.75 * w))
    cy1, cy2 = int(max(0, y1 + 0.15 * h)), int(min(H, y1 + 0.50 * h))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    keep = grass_mask(crop) == 0
    if np.count_nonzero(keep) < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(float)
    return np.median(lab, axis=0)


class TeamClassifier:
    def __init__(self, warmup_samples: int = 200, other_factor: float = 2.5):
        self.warmup_samples = warmup_samples
        self.other_factor = other_factor
        self._samples: list[np.ndarray] = []
        self.centers: np.ndarray | None = None
        self._limit = 0.0

    @property
    def ready(self) -> bool:
        return len(self._samples) >= self.warmup_samples

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def add_sample(self, color: np.ndarray) -> None:
        self._samples.append(np.asarray(color, float))

    def fit(self) -> None:
        X = np.array(self._samples)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        centers = km.cluster_centers_
        order = np.argsort(-centers[:, 0])  # Team 0 = helleres Trikot (stabile Reihenfolge)
        self.centers = centers[order]
        d = np.min(np.linalg.norm(X[:, None, :] - self.centers[None], axis=2), axis=1)
        # 90. Perzentil statt Median: Schatten und Licht streuen Trikotfarben stark
        self._limit = self.other_factor * max(float(np.percentile(d, 90)), 6.0)

    def predict(self, color: np.ndarray) -> int:
        d = np.linalg.norm(self.centers - np.asarray(color, float), axis=1)
        best = int(np.argmin(d))
        return TEAM_OTHER if d[best] > self._limit else best


class TrackTeamVoter:
    """Glättet die Teamzuordnung pro Track-ID (Mehrheit der letzten Stimmen)."""

    def __init__(self, window: int = 30):
        self._votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=window))

    def vote(self, track_id: int, team: int) -> int:
        q = self._votes[track_id]
        q.append(team)
        vals, counts = np.unique(np.array(q), return_counts=True)
        return int(vals[np.argmax(counts)])
