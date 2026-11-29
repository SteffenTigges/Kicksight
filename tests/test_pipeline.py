import json

import numpy as np

from conftest import solid
from kicksight.models import Detection
from kicksight.pipeline import run_analysis
from kicksight.teams import TeamClassifier
from kicksight.video import probe

GREEN = (40, 140, 40)
RED_BOX = (20, 20, 50, 90)
WHITE_BOX = (100, 20, 130, 90)


def pitch_frame():
    f = solid(GREEN, 160, 120)
    f[20:90, 20:50] = (30, 30, 220)
    f[20:90, 100:130] = (240, 240, 240)
    return f


class FakeDetector:
    def __init__(self, empty=False):
        self.calls = 0
        self.resets = 0
        self.empty = empty

    def detect(self, frame):
        self.calls += 1
        if self.empty:
            return []
        return [
            Detection(RED_BOX, "player", 0.9, 1),
            Detection(WHITE_BOX, "player", 0.9, 2),
            Detection((70, 100, 74, 104), "ball", 0.6),
        ]

    def reset(self):
        self.resets += 1


def _run(tmp_path, video, det, **kw):
    return run_analysis(str(video), out_dir=tmp_path / "out", detector=det, cache_dir=tmp_path / "cache", **kw)


def test_end_to_end_umlaut_path(tmp_path, make_video):
    v = make_video(tmp_path / "Bayern – Dortmund Höhepunkte.mp4", [pitch_frame()] * 40)
    out = _run(tmp_path, v, FakeDetector(), team_classifier=TeamClassifier(warmup_samples=20))
    assert out.name == "Bayern – Dortmund Höhepunkte"
    info = probe(out / "analyse.mp4")
    assert info.frame_count == 40 and info.width % 2 == 0 and info.height % 2 == 0
    data = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    assert len(data["frames"]) == 40
    last = {d["track_id"]: d["team"] for d in data["frames"][-1]["detections"] if d["cls"] == "player"}
    assert last[2] == 0 and last[1] == 1  # weiß = Team 0, rot = Team 1


def test_closeup_frames_untouched(tmp_path, make_video):
    v = make_video(tmp_path / "nah.mp4", [solid((128, 128, 128), 160, 120)] * 10)
    det = FakeDetector()
    out = _run(tmp_path, v, det)
    data = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    assert all(not f["wide"] and f["detections"] == [] for f in data["frames"])
    assert det.calls == 0


def test_no_detections_still_outputs(tmp_path, make_video):
    v = make_video(tmp_path / "leer.mp4", [pitch_frame()] * 10)
    out = _run(tmp_path, v, FakeDetector(empty=True))
    assert (out / "analyse.mp4").is_file() and (out / "tracks.json").is_file()


def test_cut_resets_detector(tmp_path, make_video):
    frames = [pitch_frame()] * 5 + [solid((0, 0, 200), 160, 120)] * 5 + [pitch_frame()] * 5
    det = FakeDetector()
    _run(tmp_path, make_video(tmp_path / "cut.mp4", frames), det)
    assert det.resets >= 2


class SwapDetector(FakeDetector):
    """Nach dem Schnitt vergibt der Tracker die IDs neu: ID 1 ist jetzt der weiße Spieler."""

    def detect(self, frame):
        self.calls += 1
        a, b = (1, 2) if self.resets == 0 else (2, 1)
        return [Detection(RED_BOX, "player", 0.9, a), Detection(WHITE_BOX, "player", 0.9, b)]


def test_team_votes_reset_after_cut(tmp_path, make_video):
    frames = [pitch_frame()] * 30 + [solid((0, 0, 200), 160, 120)] * 3 + [pitch_frame()] * 3
    det = SwapDetector()
    out = _run(tmp_path, make_video(tmp_path / "swap.mp4", frames), det,
               team_classifier=TeamClassifier(warmup_samples=10))
    data = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    first_after = data["frames"][34]["detections"]
    teams = {d["track_id"]: d["team"] for d in first_after}
    assert teams[1] == 0 and teams[2] == 1  # ID 1 = weiß = Team 0, sofort richtig
