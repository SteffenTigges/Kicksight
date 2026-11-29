"""Glättung der Spielerboxen je Track – gegen zitternde Markierungen.

Kameraschwenks werden vorher herausgerechnet (Median-Verschiebung aller Tracks),
sonst würden die Markierungen beim Schwenken den Spielern hinterherhinken.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .models import Detection


class TrackSmoother:
    def __init__(self, alpha: float = 0.35, max_age: int = 15):
        self.alpha = alpha
        self.max_age = max_age
        self.reset()

    def reset(self) -> None:
        # track_id → (geglättete Box, letzte Roh-Box, Frame-Index)
        self._state: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}

    def _camera_shift(self, frame_index: int, tracked: list[Detection]) -> np.ndarray:
        moves = []
        for d in tracked:
            prev = self._state.get(d.track_id)
            if prev is not None and frame_index - prev[2] == 1:
                moves.append(np.asarray(d.bbox, float) - prev[1])
        if len(moves) < 3:
            return np.zeros(4)
        m = np.median(np.array(moves), axis=0)
        return np.array([(m[0] + m[2]) / 2, (m[1] + m[3]) / 2] * 2)  # nur Verschiebung, keine Größe

    def apply(self, frame_index: int, detections: list[Detection]) -> list[Detection]:
        tracked = [d for d in detections if d.cls == "player" and d.track_id is not None]
        shift = self._camera_shift(frame_index, tracked)
        out = []
        for d in detections:
            if d.cls != "player" or d.track_id is None:
                out.append(d)
                continue
            raw = np.asarray(d.bbox, float)
            prev = self._state.get(d.track_id)
            if prev is None or frame_index - prev[2] > self.max_age:
                sm = raw
            else:
                sm = self.alpha * raw + (1 - self.alpha) * (prev[0] + shift)
            self._state[d.track_id] = (sm, raw, frame_index)
            out.append(replace(d, bbox=tuple(float(v) for v in sm)))
        return out
