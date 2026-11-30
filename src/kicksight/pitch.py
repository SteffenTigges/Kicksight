"""Spielfeld-Kalibrierung: erkannte Spielfeldpunkte → Homographie → Positionen in Metern."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
_PB_W, _PB_L = 40.32, 16.5  # Strafraum
_GB_W, _GB_L = 18.32, 5.5  # Torraum
_CIRCLE = 9.15
_SPOT = 11.0
_L, _W = PITCH_LENGTH, PITCH_WIDTH

# Reihenfolge wie SoccerPitchConfiguration.vertices (roboflow/sports) – muss zum Modell passen
PITCH_VERTICES = np.array([
    (0, 0), (0, (_W - _PB_W) / 2), (0, (_W - _GB_W) / 2), (0, (_W + _GB_W) / 2), (0, (_W + _PB_W) / 2), (0, _W),
    (_GB_L, (_W - _GB_W) / 2), (_GB_L, (_W + _GB_W) / 2),
    (_SPOT, _W / 2),
    (_PB_L, (_W - _PB_W) / 2), (_PB_L, (_W - _GB_W) / 2), (_PB_L, (_W + _GB_W) / 2), (_PB_L, (_W + _PB_W) / 2),
    (_L / 2, 0), (_L / 2, _W / 2 - _CIRCLE), (_L / 2, _W / 2 + _CIRCLE), (_L / 2, _W),
    (_L - _PB_L, (_W - _PB_W) / 2), (_L - _PB_L, (_W - _GB_W) / 2), (_L - _PB_L, (_W + _GB_W) / 2),
    (_L - _PB_L, (_W + _PB_W) / 2),
    (_L - _SPOT, _W / 2),
    (_L - _GB_L, (_W - _GB_W) / 2), (_L - _GB_L, (_W + _GB_W) / 2),
    (_L, 0), (_L, (_W - _PB_W) / 2), (_L, (_W - _GB_W) / 2), (_L, (_W + _GB_W) / 2), (_L, (_W + _PB_W) / 2), (_L, _W),
    (_L / 2 - _CIRCLE, _W / 2), (_L / 2 + _CIRCLE, _W / 2),
], dtype=np.float64)

_EDGES_1 = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (10, 11), (11, 12), (12, 13), (14, 15), (15, 16), (16, 17),
    (18, 19), (19, 20), (20, 21), (23, 24), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (1, 14), (2, 10),
    (3, 7), (4, 8), (5, 13), (6, 17), (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
]
PITCH_LINES: list[tuple[int, int]] = [(a - 1, b - 1) for a, b in _EDGES_1]

KeypointFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def yolo_keypoints(weights: Path, device: str | None = None) -> KeypointFn:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    from .detect import _cuda_available, precision_kwargs

    precision = precision_kwargs(_cuda_available() and device != "cpu")

    def fn(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kw = dict(verbose=False, conf=0.3, **precision)
        if device:
            kw["device"] = device
        res = model.predict(frame, **kw)[0]
        kp = res.keypoints
        if kp is None or kp.xy is None or len(kp.xy) == 0 or kp.conf is None:
            return np.zeros((32, 2)), np.zeros(32)
        xy = kp.xy[0].cpu().numpy() if hasattr(kp.xy[0], "cpu") else np.asarray(kp.xy[0])
        conf = kp.conf[0].cpu().numpy() if hasattr(kp.conf[0], "cpu") else np.asarray(kp.conf[0])
        return xy, conf

    return fn


def to_pitch(H: np.ndarray, points) -> np.ndarray:
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def on_pitch(p, margin: float = 3.0) -> bool:
    x, y = p
    return -margin <= x <= PITCH_LENGTH + margin and -margin <= y <= PITCH_WIDTH + margin


class PitchCalibrator:
    def __init__(
        self,
        keypoint_fn: KeypointFn,
        min_conf: float = 0.5,
        min_points: int = 4,
        max_reproj_m: float = 1.5,
        hold_frames: int = 5,
        min_area_m2: float = 20.0,
    ):
        self.keypoint_fn = keypoint_fn
        self.min_conf = min_conf
        self.min_points = min_points
        self.max_reproj_m = max_reproj_m
        self.hold_frames = hold_frames
        self.min_area_m2 = min_area_m2
        self.reset()

    def reset(self) -> None:
        self._last: np.ndarray | None = None
        self._last_idx = -(10**9)

    def _estimate(self, frame: np.ndarray) -> np.ndarray | None:
        xy, conf = self.keypoint_fn(frame)
        mask = np.asarray(conf) >= self.min_conf
        if mask.sum() < self.min_points:
            return None
        src = np.asarray(xy, np.float64)[mask]
        dst = PITCH_VERTICES[mask]
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.0)
        if H is None or inl is None:
            return None
        inl = inl.ravel().astype(bool)
        if inl.sum() < 4:
            return None
        if np.linalg.det(H[:2, :2]) <= 0:  # Spiegelung → falsch zugeordnete Punkte
            return None
        err = np.linalg.norm(to_pitch(H, src[inl]) - dst[inl], axis=1).mean()
        if err > self.max_reproj_m:
            return None
        hull = cv2.convexHull(dst[inl].astype(np.float32))
        if cv2.contourArea(hull) < self.min_area_m2:  # (fast) kollinear → nicht eindeutig
            return None
        if inl.sum() == 4 and not self._plausible(H, frame.shape):
            # 4 Punkte passen immer exakt → zusätzlich prüfen, ob das Bild sinnvoll aufs Feld fällt
            return None
        return H

    @staticmethod
    def _plausible(H: np.ndarray, shape) -> bool:
        h, w = shape[:2]
        probe = to_pitch(H, [(w / 2, h * 0.95), (w / 2, h / 2), (w * 0.1, h * 0.9), (w * 0.9, h * 0.9)])
        if not all(on_pitch(p, margin=15.0) for p in probe):
            return False
        # Bildbreite unten muss eine realistische Feldbreite abdecken (5–110 m)
        span = float(np.linalg.norm(probe[2] - probe[3]))
        return 5.0 <= span <= 110.0

    def update(self, frame_index: int, frame: np.ndarray) -> np.ndarray | None:
        H = self._estimate(frame)
        if H is not None:
            self._last, self._last_idx = H, frame_index
            return H
        if self._last is not None and frame_index - self._last_idx <= self.hold_frames:
            return self._last
        return None
