import numpy as np

from kicksight.draw import TEAM_COLORS
from kicksight.models import Detection
from kicksight.radar import radar_xy, render_radar


def test_radar_size():
    assert render_radar([], None, 420).shape == (round(420 * 68 / 105) + 20, 440, 3)


def test_player_dot_color():
    d = Detection((0, 0, 1, 1), "player", 0.9, 1, 1, pitch=(30.0, 20.0))
    img = render_radar([d], None, 420)
    x, y = radar_xy((30.0, 20.0), 420)
    assert np.abs(img[y, x].astype(int) - TEAM_COLORS[1]).max() < 30


def test_player_without_pitch_ignored():
    d = Detection((0, 0, 1, 1), "player", 0.9, 1, 1)
    assert np.array_equal(render_radar([d], None, 420), render_radar([], None, 420))


def test_uncalibrated_shows_text():
    assert not np.array_equal(render_radar([], None, 420, calibrated=False), render_radar([], None, 420))
