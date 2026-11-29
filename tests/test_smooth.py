import numpy as np

from kicksight.models import Detection
from kicksight.smooth import TrackSmoother


def p(x, tid=1):
    return Detection((x, 10, x + 20, 60), "player", 0.9, tid)


def test_first_value_unchanged():
    s = TrackSmoother()
    assert s.apply(0, [p(100)])[0].bbox == (100, 10, 120, 60)


def test_jitter_reduced():
    s = TrackSmoother()
    xs = [s.apply(i, [p(100 if i % 2 else 104)])[0].bbox[2] for i in range(40)]
    assert np.std(xs[20:]) < 1.0


def test_follows_real_motion():
    s = TrackSmoother()
    for i in range(30):
        out = s.apply(i, [p(5 * i)])[0]
    assert abs(out.bbox[0] - 5 * 29) < 15


def test_reset_and_stale():
    s = TrackSmoother(max_age=15)
    s.apply(0, [p(100)])
    s.reset()
    assert s.apply(1, [p(200)])[0].bbox[0] == 200
    assert s.apply(18, [p(300)])[0].bbox[0] == 300


def test_ball_and_untracked_unchanged():
    s = TrackSmoother()
    b = Detection((1, 2, 3, 4), "ball", 0.5)
    q = p(50, tid=None)
    assert s.apply(0, [b, q]) == [b, q]


def test_camera_pan_no_lag():
    # Kamera schwenkt: alle Spieler wandern im Bild 12 px pro Frame, dazu etwas Zittern
    s = TrackSmoother()
    rng = np.random.default_rng(0)
    for i in range(30):
        dets = [p(100 * k + 12 * i + rng.normal(0, 2), tid=k) for k in range(1, 6)]
        out = s.apply(i, dets)
    for k, d in enumerate(out, start=1):
        assert abs(d.bbox[0] - (100 * k + 12 * 29)) < 4
