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


class _FootballYOLO(_FakeYOLO):
    def __init__(self, weights):
        super().__init__(weights)
        self.names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
        self.weights = weights

    def track(self, frame, **kwargs):
        self.kwargs = kwargs
        return [_Res(_Boxes([[0, 0, 10, 20], [20, 0, 30, 20], [40, 0, 50, 20]], [1, 2, 3], [0.9] * 3, [1, 2, 3]))]

    def predict(self, frame, **kwargs):
        self.predict_kwargs = kwargs
        return [_Res(_Boxes([], [], [], None))]


def test_roles_mapping(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FootballYOLO))
    d = YoloDetector("football-player-detection.pt")
    dets = d.detect(np.zeros((20, 20, 3), np.uint8))
    assert [x.role for x in dets] == ["goalkeeper", "player", "referee"]
    assert all(x.cls == "player" for x in dets)
    assert d.model.kwargs["classes"] == [1, 2, 3] and d.model.predict_kwargs["classes"] == [0]


def test_load_detector_fallback(monkeypatch, capsys):
    from kicksight import detect, weights
    from kicksight.errors import KicksightError

    def boom(name):
        raise KicksightError("kaputt")

    monkeypatch.setattr(weights, "ensure_weights", boom)
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FootballYOLO))
    d = detect.load_detector()
    assert d.model.weights == "yolo11m.pt"
    assert "Fußball-Modell nicht verfügbar" in capsys.readouterr().err


def test_precision_kwargs_new_and_old(monkeypatch):
    from kicksight.detect import precision_kwargs

    assert precision_kwargs(False) == {}
    cfg_new = types.SimpleNamespace(DEFAULT_CFG_DICT={"quantize": None})
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", cfg_new)
    assert precision_kwargs(True) == {"quantize": 16}
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", types.SimpleNamespace(DEFAULT_CFG_DICT={"half": False}))
    assert precision_kwargs(True) == {"half": True}
