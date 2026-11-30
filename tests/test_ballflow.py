from kicksight.ballflow import ball_events, ball_path, ball_touches, nearest_opponent


def p(tid, team, x, y=30.0):
    return {"cls": "player", "track_id": tid, "team": team, "role": "player", "pitch": [x, y]}


def fr(i, ball_x, players):
    dets = list(players) + [{"cls": "ball", "pitch": [ball_x, 30.0], "conf": 0.5}]
    return {"index": i, "detections": dets}


PL = [p(1, 0, 10), p(2, 0, 30), p(3, 1, 50)]


def test_pass_and_turnover():
    frames = [fr(i, 10.5, PL) for i in range(0, 8, 2)]          # Spieler 1 hat den Ball
    frames += [fr(i, 20, PL) for i in range(8, 12, 2)]           # Ball unterwegs
    frames += [fr(i, 30.5, PL) for i in range(12, 20, 2)]        # Spieler 2
    frames += [fr(i, 49.5, PL) for i in range(20, 28, 2)]        # Gegner 3
    t = ball_touches(frames)
    assert [x.track_id for x in t] == [1, 2, 3]
    ev = ball_events(t)
    assert [(e.kind, e.from_tid, e.to_tid) for e in ev] == [("pass", 1, 2), ("wechsel", 2, 3)]
    assert len(ball_path(frames, ev[0].start, ev[0].end)) >= 3


def test_single_frame_noise_ignored():
    frames = [fr(i, 10.5, PL) for i in range(0, 10, 2)]
    frames[2] = fr(4, 30.5, PL)  # ein einzelnes Bild beim Mitspieler
    assert [x.track_id for x in ball_touches(frames)] == [1]


def test_nearest_opponent():
    f = {"detections": PL}
    d, dist = nearest_opponent(f, PL[1])
    assert d["track_id"] == 3 and abs(dist - 20) < 1e-6
