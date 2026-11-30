"""Erkennung von Spielern und Ball. Modelle liegen hinter der Detector-Schnittstelle."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import Detection

import sys

from .errors import KicksightError

DEFAULT_WEIGHTS = "football-player-detection.pt"
FALLBACK_WEIGHTS = "yolo11m.pt"
# Klassenname → Rolle (alle drei sind cls "player")
ROLE_BY_NAME = {"person": "player", "player": "player", "goalkeeper": "goalkeeper", "referee": "referee"}
BALL_NAMES = {"sports ball", "ball"}


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...

    def reset(self) -> None: ...


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def precision_kwargs(fast: bool) -> dict:
    """Schnellmodus (FP16) passend zur installierten Ultralytics-Version: neu `quantize=16`, alt `half=True`."""
    if not fast:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def _np(x) -> np.ndarray:
    if x is None:
        return None
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


class YoloDetector:
    """Ultralytics YOLO. Spieler: ByteTrack (stabile IDs). Ball: eigene Erkennung ohne Tracker.

    Der Ball läuft bewusst nicht durch ByteTrack: ein kleiner, schneller Ball bekommt dort
    selten einen bestätigten Track und würde fast immer verworfen.
    """

    def __init__(
        self,
        weights: str = DEFAULT_WEIGHTS,
        device: str | None = None,
        conf: float = 0.25,
        ball_conf: float = 0.1,
        imgsz: int = 1280,
    ):
        from ultralytics import YOLO  # erst hier importieren: Tests brauchen kein torch

        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.ball_conf = ball_conf
        self.imgsz = imgsz
        # halbe Genauigkeit: deutlich schneller auf der GPU
        self.precision = precision_kwargs(_cuda_available() and device != "cpu")
        names = {int(k): str(v).lower() for k, v in dict(self.model.names).items()}
        self.roles = {i: ROLE_BY_NAME[n] for i, n in names.items() if n in ROLE_BY_NAME}
        self.player_classes = sorted(self.roles)
        self.ball_classes = sorted(i for i, n in names.items() if n in BALL_NAMES)

    def _common(self) -> dict:
        kw = dict(imgsz=self.imgsz, verbose=False, **self.precision)
        if self.device:
            kw["device"] = self.device
        return kw

    def _boxes(self, res, kind: str, with_ids: bool) -> list[Detection]:
        boxes = res.boxes
        if boxes is None or len(_np(boxes.cls)) == 0:
            return []
        xyxy, conf, cls = _np(boxes.xyxy), _np(boxes.conf), _np(boxes.cls)
        ids = _np(boxes.id) if with_ids else None
        return [
            Detection(
                tuple(float(v) for v in xyxy[i]), kind, float(conf[i]),
                int(ids[i]) if ids is not None else None,
                role=self.roles.get(int(cls[i])) if kind == "player" else None,
            )
            for i in range(len(conf))
        ]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        out: list[Detection] = []
        if self.player_classes:
            res = self.model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=self.player_classes,
                conf=self.conf, **self._common(),
            )[0]
            out += self._boxes(res, "player", with_ids=True)
        if self.ball_classes:
            res = self.model.predict(frame, classes=self.ball_classes, conf=self.ball_conf, **self._common())[0]
            out += self._boxes(res, "ball", with_ids=False)
        return out

    def reset(self) -> None:
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:
                pass


def load_detector(weights: str = DEFAULT_WEIGHTS, device: str | None = None) -> "YoloDetector":
    """Lädt das Fußball-Modell (Download beim ersten Mal); fällt notfalls auf das allgemeine Modell zurück."""
    from .weights import ensure_weights

    try:
        path = ensure_weights(weights)
    except KicksightError:
        if weights != DEFAULT_WEIGHTS:
            raise
        print(
            f"Hinweis: Fußball-Modell nicht verfügbar, nutze allgemeines Modell ({FALLBACK_WEIGHTS}). "
            "Ergebnis ist schlechter (kein Torwart/Schiri, Ball seltener erkannt).",
            file=sys.stderr,
        )
        return YoloDetector(FALLBACK_WEIGHTS, device=device)
    return YoloDetector(str(path), device=device)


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
