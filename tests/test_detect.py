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
    def __init__(self):
        self.xyxy = np.array([[0, 0, 10, 20], [5, 5, 7, 7]], float)
        self.cls = np.array([0, 32], float)
        self.conf = np.array([0.9, 0.4], float)
        self.id = np.array([3, 4], float)


class _Res:
    boxes = _Boxes()
    names = {0: "person", 32: "sports ball"}


class _FakeYOLO:
    def __init__(self, weights):
        self.names = _Res.names
        self.predictor = None
        self.kwargs = None

    def track(self, frame, **kwargs):
        self.kwargs = kwargs
        return [_Res()]


def test_yolo_adapter_maps_classes(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    d = YoloDetector("yolo11m.pt", device="cpu")
    dets = d.detect(np.zeros((20, 20, 3), np.uint8))
    assert [(x.cls, x.track_id) for x in dets] == [("player", 3), ("ball", 4)]
    assert d.model.kwargs["persist"] is True
    d.reset()  # darf ohne Predictor nicht abstürzen
