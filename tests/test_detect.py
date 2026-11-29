import sys
import types

import numpy as np

from kicksight.detect import BallSmoother, YoloDetector
from kicksight.models import Detection


def ball(x, conf=0.5):
    return Detection((x - 2, 10, x + 2, 14), "ball", conf)


def test_ball_keeps_highest_conf():
    s = BallSmoother()
    out = s.update(0, [ball(0, 0.3), ball(50, 0.8), Detection((0, 0, 5, 5), "player", 0.9)])
    assert out.conf == 0.8 and out.center[0] == 50


def test_ball_extrapolates_gap():
    s = BallSmoother(max_gap=10)
    s.update(0, [ball(0)])
    s.update(1, [ball(10)])
    b = s.update(2, [])
    assert abs(b.center[0] - 20) < 1e-6 and b.conf == 0.0
    for i in range(3, 12):
        b = s.update(i, [])
    assert b is not None
    assert s.update(12, []) is None


class _Boxes:
    def __init__(self, xyxy, cls, conf, ids):
        self.xyxy = np.array(xyxy, float)
        self.cls = np.array(cls, float)
        self.conf = np.array(conf, float)
        self.id = None if ids is None else np.array(ids, float)


class _Res:
    names = {0: "person", 32: "sports ball"}

    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYOLO:
    def __init__(self, weights):
        self.names = _Res.names
        self.predictor = None
        self.kwargs = None
        self.predict_kwargs = None

    def track(self, frame, **kwargs):
        self.kwargs = kwargs
        return [_Res(_Boxes([[0, 0, 10, 20]], [0], [0.9], [3]))]

    def predict(self, frame, **kwargs):
        self.predict_kwargs = kwargs
        return [_Res(_Boxes([[5, 5, 7, 7]], [32], [0.15], None))]


def test_yolo_adapter_maps_classes(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    d = YoloDetector("yolo11m.pt", device="cpu")
    dets = d.detect(np.zeros((20, 20, 3), np.uint8))
    assert [(x.cls, x.track_id) for x in dets] == [("player", 3), ("ball", None)]
    assert d.model.kwargs["persist"] is True and d.model.kwargs["classes"] == [0]
    assert d.model.kwargs["imgsz"] == 1280
    assert d.model.predict_kwargs["classes"] == [32] and d.model.predict_kwargs["conf"] == 0.1
    d.reset()  # darf ohne Predictor nicht abstürzen
