from kicksight.sequences import find_sequences, pick_for_analysis

FPS = 25


def fr(i, shot=0, wide=True, cal=True, ball=None):
    dets = [{"cls": "player", "pitch": [50, 30], "team": 0, "role": "player", "track_id": 1, "bbox": [0, 0, 1, 1]}]
    if ball:
        dets.append({"cls": "ball", "pitch": list(ball), "bbox": [0, 0, 1, 1]})
    return {"index": i, "time_s": i / FPS, "shot_id": shot, "wide": wide, "calibrated": cal, "detections": dets}


def data(frames):
    return {"video": {"fps": FPS}, "frames": frames}


def test_closeup_splits_and_short_ignored():
    frames = [fr(i) for i in range(0, 100)] + [fr(i, wide=False) for i in range(100, 130)]
    frames += [fr(i, shot=1) for i in range(130, 180)]  # 2 s → zu kurz
    seqs = find_sequences(data(frames))
    assert len(seqs) == 1 and seqs[0].start_frame == 0 and seqs[0].end_frame == 99


def test_keyframes_in_window():
    s = find_sequences(data([fr(i) for i in range(0, 200)]))[0]
    assert len(s.keyframes) == 8 and s.keyframes == sorted(s.keyframes)
    assert s.keyframes[0] == 0 and s.keyframes[-1] == 199


def test_danger_near_goal():
    near = find_sequences(data([fr(i, ball=(100, 34)) for i in range(100)]))[0]
    mid = find_sequences(data([fr(i, ball=(52, 34)) for i in range(100)]))[0]
    assert near.danger > mid.danger


def test_uncalibrated_ignored():
    assert not find_sequences(data([fr(i, cal=(i % 3 == 0)) for i in range(100)]))


def test_pick_limit_sorted():
    frames = []
    for k in range(5):
        frames += [fr(k * 200 + i, shot=k, ball=(100 - k * 10, 34)) for i in range(100)]
        frames += [fr(k * 200 + 100 + i, shot=k, wide=False) for i in range(100)]
    picked = pick_for_analysis(find_sequences(data(frames)), limit=3)
    assert len(picked) == 3 and [p.start_frame for p in picked] == [0, 200, 400]


def test_buildup_sequences_get_slots():
    def bfr(i, shot, ball_x, owner_x):
        dets = [{"cls": "player", "pitch": [owner_x, 30], "team": 0, "role": "player", "track_id": 1, "bbox": [0, 0, 1, 1]},
                {"cls": "player", "pitch": [3, 34], "team": 0, "role": "goalkeeper", "track_id": 9, "bbox": [0, 0, 1, 1]},
                {"cls": "ball", "pitch": [ball_x, 30], "bbox": [0, 0, 1, 1]}]
        return {"index": i, "time_s": i / FPS, "shot_id": shot, "wide": True, "calibrated": True, "detections": dets}
    frames = []
    for k in range(4):  # 4 gefährliche Szenen am gegnerischen Tor
        frames += [bfr(k * 200 + i, k, 100, 99.5) for i in range(100)] + [fr(k * 200 + 100 + i, shot=k, wide=False) for i in range(100)]
    frames += [bfr(800 + i, 9, 20, 20.5) for i in range(100)]  # Aufbau in der eigenen Hälfte
    seqs = find_sequences(data(frames))
    assert max(s.buildup for s in seqs) > 0.9
    picked = pick_for_analysis(seqs, limit=3, buildup_slots=1)
    assert any(s.shot_id == 9 for s in picked)
