from kicksight.formation import estimate, formation_image, frame_formation, line_counts


def p(x, y, team=0, role="player"):
    return {"cls": "player", "role": role, "team": team, "pitch": [x, y], "track_id": None}


F442 = [p(20, y) for y in (10, 26, 42, 58)] + [p(35, y) for y in (10, 26, 42, 58)] + [p(50, 28), p(50, 40)]


def test_line_counts():
    assert line_counts([20, 21, 19, 20, 35, 36, 34, 35, 50, 51]) == [4, 4, 2]


def test_too_many_or_compressed_rejected():
    eleven = {"detections": F442 + [p(60, 34)]}
    assert frame_formation(eleven, 0, "left") is None
    box = {"detections": [p(5 + (i % 3) * 3, 10 + i * 5) for i in range(10)]}  # alle im eigenen Strafraum
    assert frame_formation(box, 0, "left") is None


def test_frame_formation_both_sides():
    f = {"detections": F442}
    assert frame_formation(f, 0, "left") == "4-4-2"
    mirrored = {"detections": [p(105 - d["pitch"][0], d["pitch"][1]) for d in F442]}
    assert frame_formation(mirrored, 0, "right") == "4-4-2"


def test_too_few_players():
    assert frame_formation({"detections": F442[:7]}, 0, "left") is None


def test_estimate_phases():
    frames = []
    for i in range(20):
        dets = F442 + [p(2, 34, 0, "goalkeeper"), p(103, 34, 1, "goalkeeper"), p(70, 30, 1)]
        ball_x = 50.5 if i < 10 else 70.5  # erst Team 0 am Ball, dann Team 1
        dets = dets + [{"cls": "ball", "pitch": [ball_x, 28.5 if i < 10 else 30], "conf": 0.5}]
        frames.append({"index": i * 2, "time_s": i * 0.08, "shot_id": 0, "calibrated": True, "detections": dets})
    est = estimate({"frames": frames})
    assert est[0]["mit_ball"][0][0] == "4-4-2" and est[0]["gegen_ball"][0][0] == "4-4-2"
    img = formation_image(frames[0], 0, "left", (0, 0, 255))
    assert img.shape[1] == 620
