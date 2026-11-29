from kicksight.scenes import Scene, find_scenes, select_scenes

FPS = 50
H = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def det(x, y, team, role="player", cls="player"):
    return {"cls": cls, "role": role if cls == "player" else None, "team": team if cls == "player" else None,
            "pitch": [x, y], "bbox": [0, 0, 1, 1], "conf": 0.9, "track_id": None}


def make_frame(i, mid_x=28, ball_team=1, homography=True, shot=0):
    dets = [det(20, y, 0) for y in (20, 30, 40, 50)] + [det(mid_x, y, 0) for y in (22, 32, 42, 52)]
    dets += [det(60, y, 1) for y in (20, 34, 48)]
    dets += [det(2, 34, 0, "goalkeeper"), det(103, 34, 1, "goalkeeper")]
    bx = 60 if ball_team == 1 else 20
    dets.append(det(bx + 0.5, 34 if ball_team == 1 else 30, None, cls="ball"))
    return {"index": i, "time_s": i / FPS, "shot_id": shot, "wide": True, "calibrated": True,
            "homography": H if homography else None, "detections": dets}


def data(frames):
    return {"video": {"fps": FPS}, "frames": frames}


def test_find_compact():
    sc = find_scenes(data([make_frame(i) for i in range(0, 100, 2)]))
    k = [s for s in sc if s.kind == "kompakt"]
    assert len(k) == 1 and k[0].team == 0 and k[0].start_frame <= k[0].freeze_frame <= k[0].end_frame


def test_short_window_ignored():
    assert not [s for s in find_scenes(data([make_frame(i) for i in range(0, 30, 2)])) if s.kind == "kompakt"]


def test_in_possession_ignored():
    assert not [s for s in find_scenes(data([make_frame(i, ball_team=0) for i in range(0, 100, 2)])) if s.team == 0]


def test_gap_found():
    sc = [s for s in find_scenes(data([make_frame(i, mid_x=40) for i in range(0, 80, 2)])) if s.kind == "luecke"]
    assert len(sc) == 1 and abs(sc[0].value_m - 20) < 0.5


def test_freeze_needs_homography():
    frames = [make_frame(i, homography=(i >= 60)) for i in range(0, 100, 2)]
    frames[10]["detections"][4]["pitch"][0] = 26  # deutlichster Moment bei Frame 20 – ohne Homographie
    for d in frames[10]["detections"][4:8]:
        d["pitch"][0] = 24
    s = [s for s in find_scenes(data(frames)) if s.kind == "kompakt"][0]
    assert frames[s.freeze_frame // 2]["homography"] is not None


def sc(i, score, kind="kompakt", team=0):
    return Scene(kind, team, i, i + 50, i, 8.0, score)


def test_select_limits():
    many = [sc(i * 1000, 10 - i) for i in range(5)]
    assert len(select_scenes(many, FPS)) == 3
    close = [sc(0, 5), sc(150, 9)]
    assert [s.score for s in select_scenes(close, FPS)] == [9]


def test_partial_view_rejected():
    # Kamera zeigt erst ab 15 m – Abwehr bei 20 m ist evtl. nicht die echte Kette → keine Szene
    frames = [make_frame(i) for i in range(0, 100, 2)]
    for f in frames:
        f["homography"] = [[1, 0, 15], [0, 1, 0], [0, 0, 1]]
    d = {"video": {"fps": FPS, "width": 45, "height": 68}, "frames": frames}
    assert not find_scenes(d)


def test_full_view_accepted():
    d = {"video": {"fps": FPS, "width": 105, "height": 68}, "frames": [make_frame(i) for i in range(0, 100, 2)]}
    assert [s for s in find_scenes(d) if s.kind == "kompakt"]


def test_short_dropouts_do_not_split_scene():
    frames = [make_frame(i) for i in range(0, 100, 2)]
    for f in frames[20:22]:  # 2 Analyse-Frames ohne Ball beim Gegner
        f["detections"] = [d for d in f["detections"] if d["cls"] != "ball"]
        for d in f["detections"][:8]:
            d["pitch"][0] += 30  # Formation kurz unbrauchbar
    assert len([s for s in find_scenes(data(frames)) if s.kind == "kompakt"]) == 1
