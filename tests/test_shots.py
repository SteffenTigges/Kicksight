import numpy as np

from conftest import solid
from kicksight.shots import ShotTracker, is_wide_shot, pitch_ratio

GREEN = (40, 140, 40)


def test_pitch_ratio_green():
    assert pitch_ratio(solid(GREEN)) > 0.9
    assert pitch_ratio(solid((128, 128, 128))) < 0.05


def test_is_wide_shot():
    f = solid((128, 128, 128), 100, 100)
    f[:50] = GREEN
    assert is_wide_shot(f)
    g = solid((128, 128, 128), 100, 100)
    g[:20] = GREEN
    assert not is_wide_shot(g)


def test_shot_cut_detected():
    st = ShotTracker()
    frames = [solid(GREEN)] * 10 + [solid((0, 0, 200))] * 10
    out = [st.update(f) for f in frames]
    assert [o[0] for o in out] == [0] * 10 + [1] * 10
    assert [i for i, o in enumerate(out) if o[1]] == [10]


def test_noise_no_cut():
    rng = np.random.default_rng(0)
    st = ShotTracker()
    ids = set()
    for _ in range(20):
        f = np.clip(solid(GREEN).astype(float) + rng.normal(0, 5, (48, 64, 3)), 0, 255).astype(np.uint8)
        ids.add(st.update(f)[0])
    assert ids == {0}
