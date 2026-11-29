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
    """Häufigste Farbe (Lab) im Brustbereich, Rasen ausgeblendet.

    Häufigste statt Durchschnittsfarbe: Arme, Haut, Rückennummern und Trikotmuster
    verfälschen sonst die Farbe (z. B. dunkles Trikot mit rot-weißem Brustmuster).
    """
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 8:
        return None
    H, W = frame.shape[:2]
    cx1, cx2 = int(max(0, x1 + 0.30 * w)), int(min(W, x1 + 0.70 * w))
    cy1, cy2 = int(max(0, y1 + 0.18 * h)), int(min(H, y1 + 0.45 * h))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    keep = grass_mask(crop) == 0
    if np.count_nonzero(keep) < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    if len(lab) < 40 or np.ptp(lab, axis=0).max() < 1:
        return np.median(lab, axis=0).astype(float)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(lab, 2, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    return centers[np.argmax(np.bincount(labels.ravel(), minlength=2))].astype(float)


# Helligkeit (L) zählt weniger als der Farbton (a, b): Schatten/Flutlicht ändern vor allem L
FEATURE_WEIGHTS = np.array([0.3, 1.0, 1.0])


class TeamClassifier:
    def __init__(self, warmup_samples: int = 200, other_factor: float = 2.0):
        self.warmup_samples = warmup_samples
        self.other_factor = other_factor
        self._samples: list[np.ndarray] = []
        self.centers: np.ndarray | None = None
        self._limits = np.zeros(2)

    @property
    def ready(self) -> bool:
        return len(self._samples) >= self.warmup_samples

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def add_sample(self, color: np.ndarray) -> None:
        self._samples.append(np.asarray(color, float) * FEATURE_WEIGHTS)

    def fit(self) -> None:
        X = np.array(self._samples)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        centers = km.cluster_centers_
        order = np.argsort(-centers[:, 0])  # Team 0 = helleres Trikot (stabile Reihenfolge)
        self.centers = centers[order]
        dist = np.linalg.norm(X[:, None, :] - self.centers[None], axis=2)
        label, d = np.argmin(dist, axis=1), np.min(dist, axis=1)
        # Pro Team eigener Grenzwert (90. Perzentil): Trikots streuen je nach Farbe unterschiedlich
        self._limits = np.array([
            self.other_factor * max(float(np.percentile(d[label == k], 90)) if np.any(label == k) else 6.0, 6.0)
            for k in range(2)
        ])
        # Untergrenze: ein Viertel des Abstands zwischen den Teams, damit einzelne Schatten-Ausreißer
        # nicht als „Sonstige“ zählen
        self._limits = np.maximum(self._limits, 0.25 * float(np.linalg.norm(self.centers[0] - self.centers[1])))

    def center_lab(self, team: int) -> np.ndarray:
        return self.centers[team] / FEATURE_WEIGHTS

    def predict(self, color: np.ndarray, allow_other: bool = True) -> int:
        """0/1; 2 (Sonstige) nur wenn `allow_other` und die Farbe zu keinem Team passt."""
        d = np.linalg.norm(self.centers - np.asarray(color, float) * FEATURE_WEIGHTS, axis=1)
        best = int(np.argmin(d))
        return TEAM_OTHER if allow_other and d[best] > self._limits[best] else best


class TrackTeamVoter:
    """Glättet die Teamzuordnung pro Track-ID (Mehrheit der letzten Stimmen)."""

    def __init__(self, window: int = 30):
        self.window = window
        self.reset()

    def reset(self) -> None:
        """Nach einem Kameraschnitt: Track-IDs fangen neu an, alte Stimmen verwerfen."""
        self._votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))

    def current(self, track_id: int) -> int | None:
        """Bisheriges Mehrheitsteam, ohne neue Stimme (z. B. wenn Trikot verdeckt)."""
        q = self._votes.get(track_id)
        if not q:
            return None
        vals, counts = np.unique(np.array(q), return_counts=True)
        return int(vals[np.argmax(counts)])

    def vote(self, track_id: int, team: int) -> int:
        q = self._votes[track_id]
        q.append(team)
        vals, counts = np.unique(np.array(q), return_counts=True)
        return int(vals[np.argmax(counts)])
