import numpy as np

from kicksight.drawing import render_analysis

FPS = 25
H = [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1]]  # Bildpixel → Meter (Faktor 0,1)


def det(tid, x, y, team=0):
    return {"cls": "player", "track_id": tid, "team": team, "role": "player", "pitch": [x * 0.1, y * 0.1],
            "bbox": [x - 10, y - 50, x + 10, y]}


def frame(i, dets, homography=True):
    return {"index": i, "time_s": i / FPS, "shot_id": 0, "wide": True, "calibrated": homography,
            "homography": H if homography else None, "detections": dets}


DETS = [det(1, 200, 300), det(2, 400, 300), det(3, 300, 400), det(4, 600, 350, 1)]
def with_ball(f, x):
    f = dict(f, detections=f["detections"] + [{"cls": "ball", "conf": 0.5, "pitch": [x * 0.1, 30.0], "bbox": [x, 298, x + 4, 302]}])
    return f


DATA = {"video": {"fps": FPS, "width": 800, "height": 500},
        "teams": {"0": {"lab": [110, 165, 154], "name": "rot"}, "1": {"lab": [240, 128, 128], "name": "weiß"}},
        "frames": [frame(i, [det(1, 150 + i * 2, 300)] + DETS[1:]) for i in range(0, 26, 2)] + [frame(26, DETS)]}
NUM = {1: 1, 2: 2, 3: 3, 4: 4}
IMG = np.full((500, 800, 3), 60, np.uint8)


def run(marks, f=None):
    return render_analysis(IMG, f or DATA["frames"][-1], {"titel": "", "bildtext": "", "markierungen": marks}, NUM, DATA)[0]


def changed(out):
    return np.abs(out.astype(int) - IMG).sum() > 1000


def test_each_type_draws():
    for m in [{"typ": "kreis", "spieler": [1]}, {"typ": "pfeil", "von": 1, "nach": 2, "art": "pass"},
              {"typ": "pfeil", "von": 1, "nach": 4, "art": "lauf"}, {"typ": "laufweg", "spieler": [1]},
              {"typ": "kette", "spieler": [1, 2, 3]}, {"typ": "zone", "spieler": [1, 2, 3], "farbe": "rot"},
              {"typ": "abstand", "spieler": [1, 2]}]:
        assert changed(run([m])), m


def test_unknown_number_ignored():
    assert not changed(run([{"typ": "kreis", "spieler": [99]}, {"typ": "pfeil", "von": 1, "nach": 77}]))


def test_without_homography_skips_metric():
    f = dict(DATA["frames"][-1], homography=None)
    for d in f["detections"]:
        d = dict(d, pitch=None)
    out = run([{"typ": "laufweg", "spieler": [1]}], f)
    assert not changed(out)


def test_labels_become_legend_not_text():
    before = IMG.copy()
    out, legend = render_analysis(IMG, DATA["frames"][-1], {"titel": "TEAM ROT – KONTER", "bildtext": "Lücke",
                                  "markierungen": [{"typ": "kreis", "spieler": [1], "beschriftung": "frei!"},
                                                   {"typ": "abstand", "spieler": [1, 2], "beschriftung": "zu weit"}]},
                                  NUM, DATA)
    assert legend == ["① frei!", "② zu weit"]
    assert changed(out) and np.array_equal(IMG, before)


def test_no_title_in_picture():
    out, legend = render_analysis(IMG, DATA["frames"][-1], {"titel": "TEAM ROT", "bildtext": "Text", "markierungen": []},
                                  NUM, DATA)
    assert np.array_equal(out, IMG) and legend == []


def test_compose_bars_keep_picture():
    from kicksight.layout import bar_heights, compose

    out = compose(IMG, "TEAM ROT – KONTER", "Bildtext unten", ["① frei!"], label="1")
    top, bottom = bar_heights(IMG.shape[0])
    assert out.shape == (IMG.shape[0] + top + bottom, IMG.shape[1], 3)
    assert np.array_equal(out[top:top + IMG.shape[0]], IMG)  # Spielbild unverändert, Text nur in den Balken


def test_ballweg_after_freeze_from_data():
    frames = [with_ball(frame(i, DETS), 200 + i * 10) for i in range(0, 52, 2)]
    data = dict(DATA, frames=frames)
    f = frames[0]
    out, _ = render_analysis(IMG, f, {"markierungen": [{"typ": "ballweg", "zeitraum": "danach"}]}, NUM, data)
    assert changed(out)
    out2, _ = render_analysis(IMG, f, {"markierungen": [{"typ": "ballweg", "zeitraum": "davor"}]}, NUM, data)
    assert not changed(out2)  # vor dem ersten Bild gibt es keinen Ballweg
