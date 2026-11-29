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
DATA = {"video": {"fps": FPS, "width": 800, "height": 500},
        "teams": {"0": {"lab": [110, 165, 154], "name": "rot"}, "1": {"lab": [240, 128, 128], "name": "weiß"}},
        "frames": [frame(i, [det(1, 150 + i * 2, 300)] + DETS[1:]) for i in range(0, 26, 2)] + [frame(26, DETS)]}
NUM = {1: 1, 2: 2, 3: 3, 4: 4}
IMG = np.full((500, 800, 3), 60, np.uint8)


def run(marks, f=None):
    return render_analysis(IMG, f or DATA["frames"][-1], {"titel": "", "bildtext": "", "markierungen": marks}, NUM, DATA)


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


def test_titles_and_input_untouched():
    before = IMG.copy()
    out = render_analysis(IMG, DATA["frames"][-1], {"titel": "TEAM ROT – KONTER", "bildtext": "Lücke hinter der Kette",
                                                    "markierungen": []}, NUM, DATA)
    assert changed(out) and np.array_equal(IMG, before)
