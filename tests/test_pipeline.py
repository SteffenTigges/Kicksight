import pytest
from pathlib import Path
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


@pytest.fixture(autouse=True)
def _no_real_claude_or_cloud(monkeypatch):
    """Tests dürfen nie das echte Claude Code aufrufen oder in ein echtes OneDrive schreiben."""
    import kicksight.analyst as an

    monkeypatch.setattr(an, "find_claude", lambda: None)
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("kicksight.sync.Path.home", lambda: Path("/nonexistent-home"))


def _run(tmp_path, video, det, **kw):
    kw.setdefault("analysis_fps", 25.0)  # Testvideos haben 25 fps → jedes Bild auswerten
    return run_analysis(str(video), out_dir=tmp_path / "out", detector=det, cache_dir=tmp_path / "cache", **kw)


def test_end_to_end_umlaut_path(tmp_path, make_video):
    v = make_video(tmp_path / "Bayern – Dortmund Höhepunkte.mp4", [pitch_frame()] * 40)
    out = _run(tmp_path, v, FakeDetector(), team_classifier=TeamClassifier(warmup_samples=20))
    assert out.name == "Bayern – Dortmund Höhepunkte"
    assert not (out / "analyse.mp4").exists()  # Gesamtvideo wird nicht mehr neu gespeichert (spart Zeit)
    data = json.loads((out / "daten" / "tracks.json").read_text(encoding="utf-8"))
    assert len(data["frames"]) == 40
    last = {d["track_id"]: d["team"] for d in data["frames"][-1]["detections"] if d["cls"] == "player"}
    assert last[2] == 0 and last[1] == 1  # weiß = Team 0, rot = Team 1
    assert data["teams"]["1"]["name"] == "rot" and data["teams"]["0"]["name"] == "weiß"


def test_closeup_frames_untouched(tmp_path, make_video):
    v = make_video(tmp_path / "nah.mp4", [solid((128, 128, 128), 160, 120)] * 10)
    det = FakeDetector()
    out = _run(tmp_path, v, det)
    data = json.loads((out / "daten" / "tracks.json").read_text(encoding="utf-8"))
    assert all(not f["wide"] and f["detections"] == [] for f in data["frames"])
    assert det.calls == 0


def test_no_detections_still_outputs(tmp_path, make_video):
    v = make_video(tmp_path / "leer.mp4", [pitch_frame()] * 10)
    out = _run(tmp_path, v, FakeDetector(empty=True))
    assert (out / "daten" / "tracks.json").is_file() and (out / "szenen" / "texte" / "uebersicht.txt").is_file()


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
    data = json.loads((out / "daten" / "tracks.json").read_text(encoding="utf-8"))
    first_after = data["frames"][34]["detections"]
    teams = {d["track_id"]: d["team"] for d in first_after}
    assert teams[1] == 0 and teams[2] == 1  # ID 1 = weiß = Team 0, sofort richtig


# --- Stufe 2 ---
import cv2

from kicksight.pitch import PITCH_VERTICES
from kicksight.video import read_frames

H_IMG = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [105, 0], [105, 68], [0, 68]]), np.float32([[0, 0], [160, 0], [160, 120], [0, 120]])
)


def kp_good(frame):
    xy = cv2.perspectiveTransform(PITCH_VERTICES.reshape(-1, 1, 2).astype(np.float32), H_IMG).reshape(-1, 2)
    return xy, np.full(32, 0.9)


def kp_none(frame):
    return np.zeros((32, 2)), np.zeros(32)


def _load(out):
    return json.loads((out / "daten" / "tracks.json").read_text(encoding="utf-8"))


def test_pitch_positions_written(tmp_path, make_video):
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 20), FakeDetector(), keypoint_fn=kp_good)
    data = _load(out)
    last = data["frames"][-1]
    assert last["calibrated"] is True
    assert np.array(last["homography"]).shape == (3, 3)
    for d in last["detections"]:
        x, y = d["pitch"]
        assert 0 <= x <= 105 and 0 <= y <= 68


def test_no_calibration_ok(tmp_path, make_video):
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 10), FakeDetector(), keypoint_fn=kp_none)
    last = _load(out)["frames"][-1]
    assert last["calibrated"] is False and all(d["pitch"] is None for d in last["detections"])


def test_50fps_every_second_frame(tmp_path, make_video):
    det = FakeDetector()
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 40, fps=50), det)
    assert det.calls == 20
    assert len(_load(out)["frames"]) == 20


def test_default_analysis_rate_halves_work(tmp_path, make_video):
    det = FakeDetector()
    run_analysis(str(make_video(tmp_path / "v.mp4", [pitch_frame()] * 40, fps=50)), out_dir=tmp_path / "out",
                 detector=det, cache_dir=tmp_path / "c", publish_cloud=False)
    assert det.calls == 10  # 12,5 Analysebilder pro Sekunde


def test_debug_flag(tmp_path, make_video):
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 10), FakeDetector(),
               keypoint_fn=kp_good, debug=True)
    assert not (out / "debug" / "analyse_debug.mp4").exists() and (out / "debug.zip").is_file()
    assert list((out / "debug" / "stills").glob("*.jpg"))
    out2 = _run(tmp_path, make_video(tmp_path / "w.mp4", [pitch_frame()] * 10), FakeDetector(),
                keypoint_fn=kp_good, debug=True, debug_video=True)
    assert (out2 / "debug" / "analyse_debug.mp4").is_file()


class RefDetector(FakeDetector):
    def detect(self, frame):
        return super().detect(frame) + [Detection((60, 20, 80, 90), "player", 0.9, 9, role="referee")]


def test_referee_not_in_teams(tmp_path, make_video):
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 30), RefDetector(),
               team_classifier=TeamClassifier(warmup_samples=10))
    refs = [d for f in _load(out)["frames"] for d in f["detections"] if d.get("role") == "referee"]
    assert refs and all(d["team"] == 2 for d in refs)


class KeeperDetector(FakeDetector):
    def detect(self, frame):
        # Torwart in Grau ganz links, neben dem roten Spieler (x 20–50)
        return super().detect(frame) + [Detection((0, 20, 15, 90), "player", 0.9, 5, role="goalkeeper")]


def test_goalkeeper_gets_nearest_team(tmp_path, make_video):
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 30), KeeperDetector(),
               team_classifier=TeamClassifier(warmup_samples=10))
    keeper = [d for d in _load(out)["frames"][-1]["detections"] if d.get("role") == "goalkeeper"][0]
    assert keeper["team"] == 1  # rot = Team 1


class CrashDetector(FakeDetector):
    def detect(self, frame):
        if self.calls >= 5:
            raise RuntimeError("CUDA out of memory")
        return super().detect(frame)


def test_debug_zip_written_on_crash(tmp_path, make_video):
    import pytest

    with pytest.raises(RuntimeError):
        _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 20), CrashDetector(), debug=True)
    zp = tmp_path / "out" / "v" / "debug.zip"
    import zipfile

    log = zipfile.ZipFile(zp).read("debug/log.txt").decode("utf-8")
    assert "ABBRUCH" in log and "CUDA" in log


# --- Stufe 3a ---
H_BIG = cv2.getPerspectiveTransform(np.float32([[0, 0], [105, 0], [105, 68], [0, 68]]),
                                    np.float32([[0, 0], [640, 0], [640, 360], [0, 360]]))


def kp_big(frame):
    xy = cv2.perspectiveTransform(PITCH_VERTICES.reshape(-1, 1, 2).astype(np.float32), H_BIG).reshape(-1, 2)
    return xy, np.full(32, 0.9)


def _box(x, y, w=10, h=26):
    px, py = cv2.perspectiveTransform(np.float32([[[x, y]]]), H_BIG)[0, 0]
    return (float(px - w / 2), float(py - h), float(px + w / 2), float(py))


RED_POS = [(20, y) for y in (20, 30, 40, 50)] + [(27, y) for y in (22, 32, 42, 52)]
WHITE_POS = [(60, y) for y in (10, 20, 30, 40, 50, 60)] + [(45, 30), (45, 45)]


class MatchDetector(FakeDetector):
    def detect(self, frame):
        self.calls += 1
        dets = [Detection(_box(x, y), "player", 0.9, k + 1, role="player") for k, (x, y) in enumerate(RED_POS)]
        dets += [Detection(_box(x, y), "player", 0.9, 20 + k, role="player") for k, (x, y) in enumerate(WHITE_POS)]
        dets += [Detection(_box(2, 34), "player", 0.9, 40, role="goalkeeper"),
                 Detection(_box(103, 34), "player", 0.9, 41, role="goalkeeper")]
        bx1, by1, bx2, by2 = _box(60.5, 30, 4, 4)
        dets.append(Detection((bx1, by1, bx2, by2), "ball", 0.8))
        return dets


def match_frame():
    f = solid(GREEN, 640, 360)
    for pos, col in ((RED_POS + [(2, 34)], (30, 30, 220)), (WHITE_POS + [(103, 34)], (240, 240, 240))):
        for x, y in pos:
            x1, y1, x2, y2 = map(int, _box(x, y))
            f[y1:y2, x1:x2] = col
    return f


ANALYSE = {"relevant": True, "wichtigkeit": 4, "titel": "TEAM ROT – KOMPAKTER BLOCK", "phase": "Organisierte Verteidigung",
           "tortyp": "kein Torabschluss", "team_im_fokus": "Team Rot", "freeze_bild": 3,
           "bildtext": "Die Ketten stehen eng.", "entstehung": "Ruhiger Aufbau.", "kipp_moment": "", "gut": "Eng.",
           "schlecht": "", "taktische_idee": "Mitte zu.", "markierungen": [{"typ": "kette", "spieler": [1, 2, 3, 4]}]}


def _fake_claude(monkeypatch, answer):
    import kicksight.analyst as an

    monkeypatch.setattr(an, "find_claude", lambda: "claude")
    monkeypatch.setattr(an, "analyse", lambda pkg, claude, timeout=300: answer)


def test_scenes_rendered(tmp_path, make_video, monkeypatch):
    _fake_claude(monkeypatch, ANALYSE)
    v = make_video(tmp_path / "spiel.mp4", [match_frame()] * (6 * 25), fps=25)
    out = _run(tmp_path, v, MatchDetector(), keypoint_fn=kp_big, team_classifier=TeamClassifier(warmup_samples=20),
               publish_cloud=False)
    names = sorted(p.name for p in (out / "szenen").iterdir())
    assert any(n.startswith("01_team-rot-kompakter-block") and n.endswith(".mp4") for n in names), names
    assert not any(n.endswith(".txt") for n in names)  # Texte liegen im Unterordner
    assert len(list((out / "szenen" / "texte").glob("01_*.txt"))) == 1
    assert (out / "szenen" / "00_gesamtanalyse.mp4").is_file()
    assert "TEAM ROT – KOMPAKTER BLOCK" in (out / "szenen" / "texte" / "uebersicht.txt").read_text(encoding="utf-8")
    assert (out / "daten" / "analysen.json").is_file()
    assert (out / "szenen" / "00_analyse.pdf").read_bytes().startswith(b"%PDF")


def test_irrelevant_scenes_skipped(tmp_path, make_video, monkeypatch):
    _fake_claude(monkeypatch, dict(ANALYSE, relevant=False))
    v = make_video(tmp_path / "spiel.mp4", [match_frame()] * (6 * 25), fps=25)
    out = _run(tmp_path, v, MatchDetector(), keypoint_fn=kp_big, publish_cloud=False)
    assert "Keine aussagekräftigen Szenen" in (out / "szenen" / "texte" / "uebersicht.txt").read_text(encoding="utf-8")


def test_without_claude_hint(tmp_path, make_video, monkeypatch):
    import kicksight.analyst as an

    monkeypatch.setattr(an, "find_claude", lambda: None)
    out = _run(tmp_path, make_video(tmp_path / "v.mp4", [pitch_frame()] * 10), FakeDetector(), keypoint_fn=kp_none,
               publish_cloud=False)
    assert "Claude Code ist nicht installiert" in (out / "szenen" / "texte" / "uebersicht.txt").read_text(encoding="utf-8")


def test_onedrive_publish(tmp_path, make_video, monkeypatch):
    _fake_claude(monkeypatch, ANALYSE)
    monkeypatch.setenv("OneDrive", str(tmp_path / "od"))
    (tmp_path / "od").mkdir()
    v = make_video(tmp_path / "spiel.mp4", [match_frame()] * (6 * 25), fps=25)
    _run(tmp_path, v, MatchDetector(), keypoint_fn=kp_big, team_classifier=TeamClassifier(warmup_samples=20))
    assert list((tmp_path / "od" / "Kicksight" / "spiel").glob("*.mp4"))


def test_repeated_failure_aborts_with_note(tmp_path, make_video, monkeypatch):
    import kicksight.analyst as an

    calls = []

    def boom(pkg, claude, timeout=300):
        calls.append(1)
        raise an.AnalysisFailed("unknown option --json-schema")

    monkeypatch.setattr(an, "find_claude", lambda: "claude")
    monkeypatch.setattr(an, "analyse", boom)
    frames = []
    for k in range(5):  # 5 Sequenzen, getrennt durch Nahaufnahmen
        frames += [match_frame()] * (4 * 25) + [solid((128, 128, 128), 640, 360)] * 25
    out = _run(tmp_path, make_video(tmp_path / "s.mp4", frames, fps=25), MatchDetector(), keypoint_fn=kp_big,
               publish_cloud=False)
    assert 3 <= len(calls) <= 5  # parallel: bereits laufende Analysen dürfen noch fertig werden
    assert "dreimal denselben Fehler" in (out / "szenen" / "texte" / "uebersicht.txt").read_text(encoding="utf-8")


def test_resume_skips_video_and_reuses_claude(tmp_path, make_video, monkeypatch):
    import kicksight.analyst as an

    calls = []

    def fake(pkg, claude, timeout=300):
        calls.append(pkg)
        return ANALYSE

    monkeypatch.setattr(an, "find_claude", lambda: "claude")
    monkeypatch.setattr(an, "analyse", fake)
    v = make_video(tmp_path / "spiel.mp4", [match_frame()] * (6 * 25), fps=25)
    det = MatchDetector()
    _run(tmp_path, v, det, keypoint_fn=kp_big, team_classifier=TeamClassifier(warmup_samples=20), publish_cloud=False)
    first_calls, first_det = len(calls), det.calls
    assert first_calls >= 1
    det2 = MatchDetector()
    out = _run(tmp_path, v, det2, keypoint_fn=kp_big, publish_cloud=False)
    assert det2.calls == 0  # Videoanalyse übersprungen
    assert len(calls) == first_calls  # nichts erneut an Claude geschickt
    assert list((out / "szenen").glob("01_*.mp4"))
    det3 = MatchDetector()
    _run(tmp_path, v, det3, keypoint_fn=kp_big, team_classifier=TeamClassifier(warmup_samples=20),
         publish_cloud=False, force=True)
    assert det3.calls > 0 and len(calls) > first_calls  # --neu: alles frisch


def test_legacy_full_run_is_reused(tmp_path):
    from kicksight.pipeline import _load_existing

    rd = tmp_path / "spiel"
    (rd / "daten").mkdir(parents=True)
    full = {"analysis_step": 4, "video": {"frame_count": 400}, "frames": [{"index": i} for i in range(0, 400, 4)]}
    (rd / "daten" / "tracks.json").write_text(json.dumps(full))
    assert _load_existing(rd, None, 4) is not None
    assert _load_existing(rd, 120.0, 4) is None  # Kurztest → nicht übernehmen
    short = dict(full, frames=full["frames"][:20])
    (rd / "daten" / "tracks.json").write_text(json.dumps(short))
    assert _load_existing(rd, None, 4) is None
