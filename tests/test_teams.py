import cv2
import numpy as np

from kicksight.teams import TeamClassifier, TrackTeamVoter, jersey_color, to_lab


def _samples(bgr, n, rng):
    base = np.array(bgr, float)
    return [to_lab(np.clip(base + rng.normal(0, 6, 3), 0, 255)) for _ in range(n)]


def test_two_teams_separated():
    rng = np.random.default_rng(0)
    red, white = _samples((30, 30, 220), 100, rng), _samples((240, 240, 240), 100, rng)
    tc = TeamClassifier(warmup_samples=200)
    for c in red + white:
        tc.add_sample(c)
    assert tc.ready
    tc.fit()
    assert {tc.predict(c) for c in white} == {0}
    assert {tc.predict(c) for c in red} == {1}


def test_outlier_is_other():
    rng = np.random.default_rng(1)
    tc = TeamClassifier(warmup_samples=10)
    for c in _samples((30, 30, 220), 50, rng) + _samples((240, 240, 240), 50, rng):
        tc.add_sample(c)
    tc.fit()
    assert tc.predict(to_lab((0, 230, 255))) == 2


def test_jersey_color_ignores_grass():
    f = np.zeros((100, 60, 3), np.uint8)
    f[:] = (40, 140, 40)
    f[10:60, 18:42] = (30, 30, 220)
    c = jersey_color(f, (0, 0, 60, 100))
    assert np.linalg.norm(c - to_lab((30, 30, 220))) < 15


def test_voter_majority():
    v = TrackTeamVoter()
    for t in [0, 0, 1]:
        v.vote(5, t)
    assert v.vote(5, 0) == 0


def test_voter_reset_and_current():
    v = TrackTeamVoter()
    v.vote(3, 1)
    assert v.current(3) == 1
    v.reset()
    assert v.current(3) is None
    assert v.vote(3, 0) == 0
