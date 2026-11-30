import json

import numpy as np

from conftest import solid
from kicksight.package import build_package, draw_numbers, number_map
from kicksight.sequences import Sequence

FPS = 25


def det(tid, x, team=0, role="player"):
    return {"cls": "player", "track_id": tid, "team": team, "role": role, "pitch": [x, 30.0],
            "bbox": [x * 3, 60, x * 3 + 12, 100], "conf": 0.9}


def frame(i, dets):
    return {"index": i, "time_s": i / FPS, "shot_id": 0, "wide": True, "calibrated": True, "detections": dets}


def data(frames):
    return {"video": {"fps": FPS, "width": 320, "height": 160},
            "teams": {"0": {"lab": [110, 165, 154], "name": "rot"}, "1": {"lab": [240, 128, 128], "name": "weiß"}},
            "frames": frames}


def test_number_map_stable():
    d = data([frame(0, [det(7, 10), det(3, 20)]), frame(10, [det(3, 25), det(9, 30, 1)])])
    seq = Sequence(0, 0, 10, [0, 10], 1.0)
    assert number_map(d, seq) == {1: 3, 2: 7, 3: 9}


def test_untracked_no_number():
    d = data([frame(0, [det(None, 10), det(4, 20)])])
    assert number_map(d, Sequence(0, 0, 0, [0], 1.0)) == {1: 4}


def test_badge_in_team_color():
    d = data([frame(0, [det(4, 30)])])
    img = np.zeros((160, 320, 3), np.uint8)
    out = draw_numbers(img, d["frames"][0], {1: 4}, d)
    assert out[30:60, 85:110].reshape(-1, 3)[:, 2].max() > 180  # rot im Badge über dem Kopf


def test_build_package(tmp_path, make_video):
    v = make_video(tmp_path / "v.mp4", [solid((40, 140, 40), 320, 160)] * 50, fps=FPS)
    frames = [frame(i, [det(1, 10 + i * 0.1), det(2, 40, 1), det(3, 60, 1, "goalkeeper")]) for i in range(0, 50, 2)]
    frames[0]["detections"].append({"cls": "ball", "pitch": [12.0, 30.0], "bbox": [0, 0, 1, 1]})
    seq = Sequence(0, 0, 48, [0, 24, 48], 1.0)
    out = build_package(v, data(frames), seq, tmp_path / "pkt")
    assert (out / "bild1.jpg").is_file() and (out / "bild3.jpg").is_file()
    d = json.loads((out / "daten.json").read_text(encoding="utf-8"))
    assert d["teams"] == ["rot", "weiß"] and len(d["bilder"]) == 3
    assert {s["nr"] for s in d["bilder"][0]["spieler"]} == {1, 2, 3}
    assert any(s["rolle"] == "Torwart" for s in d["bilder"][0]["spieler"])
    assert "ballverlauf_laut_daten" in d and "paesse_und_ballverluste_laut_daten" in d
    first = {s["nr"]: s for s in d["bilder"][0]["spieler"]}
    assert first[1]["naechster_gegner"]["nr"] in (2, 3)
