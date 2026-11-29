"""Erkennung von Spielern und Ball. Modelle liegen hinter der Detector-Schnittstelle."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import Detection

COCO_PERSON, COCO_BALL = 0, 32
PLAYER_NAMES = {"person", "player", "goalkeeper", "referee"}
BALL_NAMES = {"sports ball", "ball"}


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...

    def reset(self) -> None: ...


def _np(x) -> np.ndarray:
    if x is None:
        return None
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


class YoloDetector:
    """Ultralytics YOLO + ByteTrack. Standard: COCO-Modell (person, sports ball)."""

    def __init__(self, weights: str = "yolo11m.pt", device: str | None = None, conf: float = 0.25):
        from ultralytics import YOLO  # erst hier importieren: Tests brauchen kein torch

        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        names = {int(k): str(v).lower() for k, v in dict(self.model.names).items()}
        self.cls_map: dict[int, str] = {}
        for idx, name in names.items():
            if name in BALL_NAMES:
                self.cls_map[idx] = "ball"
            elif name in PLAYER_NAMES:
                self.cls_map[idx] = "player"
        self.classes = sorted(self.cls_map)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        kwargs = dict(persist=True, tracker="bytetrack.yaml", classes=self.classes, conf=self.conf, verbose=False)
        if self.device:
            kwargs["device"] = self.device
        res = self.model.track(frame, **kwargs)[0]
        boxes = res.boxes
        if boxes is None or len(_np(boxes.cls)) == 0:
            return []
        xyxy, cls, conf = _np(boxes.xyxy), _np(boxes.cls), _np(boxes.conf)
        ids = _np(boxes.id)
        out = []
        for i in range(len(cls)):
            kind = self.cls_map.get(int(cls[i]))
            if kind is None:
                continue
            tid = int(ids[i]) if ids is not None else None
            out.append(Detection(tuple(float(v) for v in xyxy[i]), kind, float(conf[i]), tid))
        return out

    def reset(self) -> None:
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:
                pass


class BallSmoother:
    """Ein Ball pro Frame; kurze Lücken werden linear fortgeschrieben."""

    def __init__(self, max_gap: int = 10):
        self.max_gap = max_gap
        self.reset()

    def reset(self) -> None:
        self._last: Detection | None = None
        self._last_idx = -1
        self._vel = (0.0, 0.0)

    def update(self, frame_index: int, detections: list[Detection]) -> Detection | None:
        balls = [d for d in detections if d.cls == "ball"]
        if balls:
            best = max(balls, key=lambda d: d.conf)
            if self._last is not None:
                dt = max(1, frame_index - self._last_idx)
                (x0, y0), (x1, y1) = self._last.center, best.center
                self._vel = ((x1 - x0) / dt, (y1 - y0) / dt)
            self._last, self._last_idx = best, frame_index
            return best
        if self._last is None:
            return None
        gap = frame_index - self._last_idx
        if gap > self.max_gap:
            return None
        dx, dy = self._vel[0] * gap, self._vel[1] * gap
        x1, y1, x2, y2 = self._last.bbox
        return Detection((x1 + dx, y1 + dy, x2 + dx, y2 + dy), "ball", 0.0)
