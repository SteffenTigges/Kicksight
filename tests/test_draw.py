import numpy as np

from kicksight.draw import TEAM_COLORS, draw_frame
from kicksight.models import Detection


def _near(img, color, tol=40):
    return np.any(np.all(np.abs(img.astype(int) - np.array(color)) < tol, axis=2))


def test_draw_does_not_modify_input():
    f = np.zeros((200, 200, 3), np.uint8)
    before = f.copy()
    draw_frame(f, [Detection((50, 50, 80, 150), "player", 0.9, 1, 0)], None)
    assert np.array_equal(f, before)


def test_ellipse_in_team_color():
    f = np.zeros((200, 200, 3), np.uint8)
    out = draw_frame(f, [Detection((50, 50, 80, 150), "player", 0.9, 1, 1)], None)
    assert _near(out[140:165, 40:90], TEAM_COLORS[1])


def test_ball_marker_above_box():
    f = np.zeros((200, 200, 3), np.uint8)
    out = draw_frame(f, [], Detection((100, 100, 106, 106), "ball", 0.5))
    assert _near(out[80:100, 90:116], TEAM_COLORS["ball"])


def test_no_detections_identical():
    f = np.random.default_rng(0).integers(0, 255, (50, 50, 3), np.uint8)
    assert np.array_equal(draw_frame(f, [], None), f)


def test_no_track_id_text():
    f = np.zeros((200, 200, 3), np.uint8)
    out = draw_frame(f, [Detection((50, 50, 80, 150), "player", 0.9, 7, 1)], None)
    # Ellipse: Mitte y=150, Halbachse ~5 → darunter darf nichts stehen
    assert out[158:180, 40:90].max() == 0


def test_referee_yellow():
    f = np.zeros((200, 200, 3), np.uint8)
    out = draw_frame(f, [Detection((50, 50, 80, 150), "player", 0.9, 1, 0, role="referee")], None)
    assert _near(out[140:165, 40:90], TEAM_COLORS[None])
