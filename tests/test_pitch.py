import cv2
import numpy as np

from kicksight.pitch import PITCH_VERTICES, PitchCalibrator, to_pitch

# Meter → Bild: Perspektive auf die linke Spielfeldhälfte (synthetische Kamera)
SRC = np.float32([[0, 0], [52.5, 0], [52.5, 68], [0, 68]])
DST = np.float32([[300, 200], [1600, 180], [1900, 1000], [0, 1050]])
H_TRUE = cv2.getPerspectiveTransform(SRC, DST)


def img(pts_m):
    return cv2.perspectiveTransform(np.asarray(pts_m, np.float32).reshape(-1, 1, 2), H_TRUE).reshape(-1, 2)


def fake_kp(indices, shift=None):
    def fn(frame):
        xy = img(PITCH_VERTICES)
        if shift:
            xy[shift[0]] += shift[1]
        conf = np.zeros(32)
        conf[list(indices)] = 0.9
        return xy, conf

    return fn


FRAME = np.zeros((1080, 1920, 3), np.uint8)
LEFT_HALF = range(0, 17)


def test_vertices_dimensions():
    assert tuple(PITCH_VERTICES[13]) == (52.5, 0)
    assert tuple(PITCH_VERTICES[8]) == (11, 34)
    assert tuple(PITCH_VERTICES[29]) == (105, 68)


def test_recovers_homography():
    H = PitchCalibrator(fake_kp(LEFT_HALF)).update(0, FRAME)
    assert np.allclose(to_pitch(H, img([[30, 20]])), [[30, 20]], atol=0.1)


def test_outlier_rejected():
    H = PitchCalibrator(fake_kp(LEFT_HALF, shift=(9, np.array([80, 0])))).update(0, FRAME)
    assert np.allclose(to_pitch(H, img([[30, 20]])), [[30, 20]], atol=0.3)


def test_too_few_points_none():
    assert PitchCalibrator(fake_kp([0, 1, 13])).update(0, FRAME) is None


def test_collinear_rejected():
    assert PitchCalibrator(fake_kp(range(0, 6))).update(0, FRAME) is None


def test_hold_last_valid():
    good, none = fake_kp(LEFT_HALF), fake_kp([])
    state = {"fn": good}
    cal = PitchCalibrator(lambda f: state["fn"](f), hold_frames=25)  # Wert explizit (Standard ist 5)
    assert cal.update(0, FRAME) is not None
    state["fn"] = none
    assert all(cal.update(i, FRAME) is not None for i in range(1, 26))
    assert cal.update(26, FRAME) is None
    state["fn"] = good
    cal.update(27, FRAME)
    cal.reset()
    state["fn"] = none
    assert cal.update(28, FRAME) is None


def test_four_points_implausible_rejected():
    # 4 Punkte, aber zwei vertauscht (Links/Rechts-Verwechslung) → Unsinn, muss verworfen werden
    def fn(frame):
        xy = img(PITCH_VERTICES)
        xy[[9, 12]] = xy[[12, 9]]
        conf = np.zeros(32)
        conf[[0, 5, 9, 12]] = 0.9
        return xy, conf

    assert PitchCalibrator(fn).update(0, FRAME) is None


def test_four_points_plausible_accepted():
    H = PitchCalibrator(fake_kp([9, 12, 13, 16])).update(0, FRAME)
    assert H is not None
    assert np.allclose(to_pitch(H, img([[30, 20]])), [[30, 20]], atol=0.2)
