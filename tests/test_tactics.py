import pytest

from kicksight.tactics import possession, team_sides, team_shape


def det(x, y, team, role="player", cls="player"):
    return {"cls": cls, "role": role if cls == "player" else None, "team": team if cls == "player" else None,
            "pitch": [x, y], "bbox": [0, 0, 1, 1], "conf": 0.9, "track_id": None}


def frame(t, dets):
    return {"index": int(t * 50), "time_s": t, "shot_id": 0, "wide": True, "calibrated": True, "detections": dets}


def test_sides_from_goalkeeper():
    side = team_sides([frame(10, [det(5, 34, 0, "goalkeeper")])])
    assert side(12, 0) == "left" and side(12, 1) == "right"


def test_sides_halftime_switch():
    side = team_sides([frame(10, [det(5, 34, 0, "goalkeeper")]), frame(400, [det(100, 34, 0, "goalkeeper")])])
    assert side(20, 0) == "left" and side(390, 0) == "right"


def test_sides_none():
    assert team_sides([frame(1, [det(30, 30, 0)])])(1, 0) is None


def test_possession_switch_needs_frames():
    fr = [frame(i / 50, [det(30, 30, 0), det(50, 30, 1), det(31, 30, None, cls="ball")]) for i in range(5)]
    fr += [frame((5 + i) / 50, [det(30, 30, 0), det(50, 30, 1), det(51, 30, None, cls="ball")]) for i in range(4)]
    assert possession(fr) == [0] * 7 + [1, 1]


def compact_frame(mid_x=28, mirror=False):
    xs = [(20, y) for y in (20, 30, 40, 50)] + [(mid_x, y) for y in (22, 32, 42, 52)]
    if mirror:
        xs = [(105 - x, y) for x, y in xs]
    return frame(1, [det(x, y, 0) for x, y in xs])


def test_shape_compact():
    s = team_shape(compact_frame(), 0, "left")
    assert s.line_gap_m == pytest.approx(8) and s.back_width_m == pytest.approx(30)
    assert s.max_lateral_gap_m == pytest.approx(10) and s.back_depth_m == pytest.approx(20)


def test_shape_right_side():
    s = team_shape(compact_frame(mirror=True), 0, "right")
    assert s.line_gap_m == pytest.approx(8) and s.back_depth_m == pytest.approx(20)


def test_shape_gap():
    assert team_shape(compact_frame(mid_x=40), 0, "left").line_gap_m == pytest.approx(20)


def test_shape_too_few():
    f = frame(1, [det(20, y, 0) for y in (10, 20, 30, 40, 50)])
    assert team_shape(f, 0, "left") is None


def test_sides_majority_beats_single_wrong_sighting():
    fr = [frame(t, [det(5, 34, 0, "goalkeeper")]) for t in (10, 11, 12)]
    fr.append(frame(13, [det(100, 34, 0, "goalkeeper")]))
    assert team_sides(fr)(13, 0) == "left"


def test_possession_reset_on_cut():
    a = frame(0, [det(30, 30, 0), det(31, 30, None, cls="ball")])
    b = dict(frame(0.02, [det(30, 30, 0)]), shot_id=1)
    assert possession([a, b]) == [0, None]


def test_visible_min_depth():
    from kicksight.tactics import visible_min_depth

    H = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # Bildpixel = Meter
    assert visible_min_depth(H, 105, 68, "left") == 0
    H2 = [[1, 0, 15], [0, 1, 0], [0, 0, 1]]  # Bild zeigt erst ab x = 15 m
    assert visible_min_depth(H2, 45, 68, "left") == 15
