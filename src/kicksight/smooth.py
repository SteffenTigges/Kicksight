"""Glättung der Spielerboxen je Track – gegen zitternde Markierungen."""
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
        self._state: dict[int, tuple[np.ndarray, int]] = {}

    def apply(self, frame_index: int, detections: list[Detection]) -> list[Detection]:
        out = []
        for d in detections:
            if d.cls != "player" or d.track_id is None:
                out.append(d)
                continue
            raw = np.asarray(d.bbox, float)
            prev = self._state.get(d.track_id)
            if prev is None or frame_index - prev[1] > self.max_age:
                sm = raw
            else:
                sm = self.alpha * raw + (1 - self.alpha) * prev[0]
            self._state[d.track_id] = (sm, frame_index)
            out.append(replace(d, bbox=tuple(float(v) for v in sm)))
        return out
