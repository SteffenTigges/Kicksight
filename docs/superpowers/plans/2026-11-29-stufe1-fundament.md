# Stufe 1 – Fundament Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `kicksight analyse <link-oder-datei>` erzeugt `output/<name>/analyse.mp4` (Spieler-Ellipsen in Teamfarben, Ball markiert, keine Overlays in Nahaufnahmen) und `tracks.json`.

**Architecture:** Streaming-Pipeline Frame für Frame: Eingabe → Szenen/Weitwinkel-Check → Detector (Protokoll; YOLO-Adapter) → Team-Klassifikation → Zeichnen → H.264-Writer. Modelle sind hinter `Detector` versteckt; Tests nutzen einen `FakeDetector` und synthetische Videos.

**Tech Stack:** Python ≥3.11, ultralytics, opencv-python, numpy, scikit-learn, yt-dlp, imageio-ffmpeg, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-kicksight-design.md`

## Global Constraints

- Python ≥ 3.11; Layout `src/kicksight/`, Tests in `tests/`.
- Alle Pfade über `pathlib`; Dateinamen mit Umlauten/Leerzeichen müssen funktionieren (Windows).
- Nutzer-Meldungen auf Deutsch; Fehler als `KicksightError(message)` und in der CLI ohne Traceback, Exit-Code 1.
- Ausgabevideo: H.264, `yuv420p`, `-movflags +faststart`, gerade Breite/Höhe.
- Tests dürfen weder Netzwerk noch GPU noch Modellgewichte brauchen.
- Teamfarben (BGR) fürs Zeichnen: Team 0 `(255, 80, 0)`, Team 1 `(0, 0, 255)`, Sonstige `(0, 255, 255)`, Ball `(255, 255, 255)`.

## Review Focus

- Nahaufnahme/Wiederholung ohne Rasen → Frame unverändert durchreichen, Klassifikator nicht mit diesen Crops trainieren (Task 4, 6, 8).
- Video ganz ohne Erkennungen bzw. < 1 s lang → trotzdem gültiges `analyse.mp4` und `tracks.json` (Task 8).
- Ungültiger Link / Download scheitert / Datei fehlt → deutsche Fehlermeldung, Exit 1 (Task 3).
- Ungerade Auflösung (z. B. 853×480) → Writer padded auf gerade Maße statt ffmpeg-Absturz (Task 2).
- Pfad mit Umlauten und Leerzeichen (`Bayern – Dortmund Höhepunkte.mp4`) → funktioniert end-to-end (Task 8).

---

### Task 1: Projektgerüst, Datenmodell, CLI-Hülle

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/kicksight/__init__.py`, `src/kicksight/models.py`, `src/kicksight/errors.py`, `src/kicksight/cli.py`
- Test: `tests/test_cli.py`, `tests/test_models.py`

**Interfaces:**
- Produces:
  - `class KicksightError(Exception)` in `errors.py`
  - `models.py` dataclasses:
    - `Detection(bbox: tuple[float,float,float,float], cls: Literal["player","ball"], conf: float, track_id: int | None = None, team: int | None = None)` — `team`: 0, 1 oder 2 (=Sonstige); Property `foot -> tuple[float,float]` = (Mitte x, y2).
    - `FrameResult(index: int, time_s: float, shot_id: int, wide: bool, detections: list[Detection])` mit `to_dict() -> dict`.
  - `cli.main(argv: list[str] | None = None) -> int`; Subcommand `analyse SOURCE [--out DIR=output] [--max-seconds FLOAT] [--weights PATH] [--device STR]`; Konsolen-Script `kicksight = kicksight.cli:main`.

- [ ] **Step 1: Tests schreiben**
  - `test_foot_point`: `Detection((10,20,30,60),"player",0.9).foot == (20.0, 60.0)`
  - `test_frame_to_dict_roundtrip_keys`: `to_dict()` enthält `index,time_s,shot_id,wide,detections`; Detection-Dict enthält `bbox,cls,conf,track_id,team`.
  - `test_cli_help`: `main(["--help"])` wirft `SystemExit(0)`.
  - `test_cli_error_message(monkeypatch, capsys)`: `kicksight.cli.run_analysis` gepatcht auf `raise KicksightError("Datei nicht gefunden")` → `main(["analyse","x.mp4"]) == 1`, stderr enthält `Fehler: Datei nicht gefunden`, kein `Traceback`.
- [ ] **Step 2:** `pytest -q` → FAIL (Modul fehlt)
- [ ] **Step 3:** Implementieren. `cli.main` ruft `run_analysis(source, out_dir, max_seconds, weights, device)` (Import aus `pipeline`, im Test gepatcht; bis Task 8 Platzhalter, der `NotImplementedError` wirft). `.gitignore`: `output/`, `cache/`, `*.pt`, `__pycache__/`, `.venv/`.
- [ ] **Step 4:** `pip install -e ".[dev]" && pytest -q` → PASS
- [ ] **Step 5:** Commit `feat: Projektgerüst, Datenmodell, CLI`

### Task 2: Video lesen und schreiben

**Files:**
- Create: `src/kicksight/video.py`
- Test: `tests/test_video.py`, `tests/conftest.py` (Fixture `make_video(path, frames: list[np.ndarray], fps=25)` schreibt mit OpenCV `mp4v`)

**Interfaces:**
- Produces:
  - `VideoInfo(width: int, height: int, fps: float, frame_count: int)`
  - `probe(path: Path) -> VideoInfo` — `KicksightError("Video konnte nicht geöffnet werden: …")` wenn unlesbar.
  - `read_frames(path: Path, max_seconds: float | None = None) -> Iterator[tuple[int, np.ndarray]]`
  - `class VideoWriter(path: Path, fps: float, size: tuple[int,int])` als Context-Manager, `write(frame: np.ndarray)`. Nutzt `imageio_ffmpeg.write_frames` mit `codec="libx264"`, `pix_fmt_out="yuv420p"`, `output_params=["-movflags","+faststart"]`, `macro_block_size=1`; padded Frames unten/rechts schwarz auf gerade Maße.

- [ ] **Step 1: Tests**
  - `test_probe_and_read`: 30 Frames 64×48 → `probe` liefert 64,48,25,30; `read_frames` liefert 30 Frames.
  - `test_max_seconds`: 50 Frames @25fps, `max_seconds=1.0` → 25 Frames.
  - `test_writer_h264_even_size`: 10 Frames 853×480 schreiben → `probe(out).width == 854`; ffprobe via `imageio_ffmpeg.get_ffmpeg_exe()` `-i` Ausgabe enthält `h264` und `yuv420p`.
  - `test_probe_missing_file`: `pytest.raises(KicksightError)`.
- [ ] **Step 2:** FAIL prüfen
- [ ] **Step 3:** Implementieren
- [ ] **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: Video-I/O mit handytauglichem H.264`

### Task 3: Eingabe (Datei oder YouTube-Link)

**Files:**
- Create: `src/kicksight/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Produces: `fetch_video(source: str, cache_dir: Path) -> Path`
  - Existierende Datei → Pfad zurück.
  - Beginnt mit `http://`/`https://` → `yt_dlp.YoutubeDL({"format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b", "outtmpl": str(cache_dir / "%(title).80s [%(id)s].%(ext)s"), "merge_output_format": "mp4", "quiet": True, "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe()})`; bereits im Cache (Datei mit `[<id>]` im Namen) → kein erneuter Download.
  - Sonst → `KicksightError("Datei nicht gefunden: <source>")`.
  - Jede `yt_dlp.utils.DownloadError` → `KicksightError("Download fehlgeschlagen: <Grund>. Prüfe den Link oder lade das Video manuell herunter.")`.

- [ ] **Step 1: Tests** (yt_dlp per `monkeypatch` durch Fake-Klasse ersetzt)
  - `test_local_file_with_umlaut(tmp_path)`: Datei `Höhepunkte Bayern – BVB.mp4` → derselbe Pfad.
  - `test_missing_file`: `KicksightError`, Meldung beginnt mit `Datei nicht gefunden`.
  - `test_url_download_calls_ytdlp`: Fake gibt Info `{"id":"abc","title":"T"}` und legt Datei an → Rückgabepfad existiert, enthält `[abc]`.
  - `test_url_cached_no_second_download`: zweiter Aufruf ruft `download` nicht erneut auf.
  - `test_download_error_message`: Fake wirft `DownloadError("Video unavailable")` → Meldung enthält `Download fehlgeschlagen`.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Eingabe per Datei oder YouTube-Link`

### Task 4: Szenenschnitte und Weitwinkel-Erkennung

**Files:**
- Create: `src/kicksight/shots.py`
- Test: `tests/test_shots.py`

**Interfaces:**
- Produces:
  - `pitch_ratio(frame: np.ndarray) -> float` — Anteil Pixel mit HSV H∈[35,85], S≥60, V≥40 (OpenCV-Skala).
  - `is_wide_shot(frame, threshold: float = 0.35) -> bool`
  - `class ShotTracker(threshold: float = 0.5)` mit `update(frame) -> tuple[int, bool]` = (shot_id, neuer_schnitt). Schnitt wenn Bhattacharyya-Distanz der HSV-Histogramme (H 32 Bins, S 32 Bins, auf 160px Breite verkleinert) zum Vorframe > threshold. Streaming, kein zweiter Videodurchlauf (PySceneDetect entfällt damit; aus Abhängigkeiten streichen).

- [ ] **Step 1: Tests**
  - `test_pitch_ratio_green`: Frame komplett BGR `(40,140,40)` → `> 0.9`; komplett grau `(128,128,128)` → `< 0.05`.
  - `test_is_wide_shot`: 50 % grün → True; 20 % grün → False.
  - `test_shot_cut_detected`: 10 grüne Frames, dann 10 rote → shot_ids `[0]*10 + [1]*10`, `neuer_schnitt` nur an Index 10 True.
  - `test_noise_no_cut`: 20 grüne Frames mit Gauß-Rauschen σ=5 → nur ein Shot.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Schnitt- und Weitwinkel-Erkennung`

### Task 5: Detector-Schnittstelle, YOLO-Adapter, Ball-Glättung

**Files:**
- Create: `src/kicksight/detect.py`
- Test: `tests/test_detect.py`

**Interfaces:**
- Produces:
  - `class Detector(Protocol)`: `detect(frame: np.ndarray) -> list[Detection]`; `reset() -> None` (bei neuem Schnitt, setzt Tracker zurück).
  - `class YoloDetector(weights: str = "yolo11m.pt", device: str | None = None, conf: float = 0.25)` — `model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0, 32], conf=conf, verbose=False)`; COCO 0 → `"player"`, 32 → `"ball"`; bei eigenen Gewichten Klassennamen `player/goalkeeper/referee/ball` per Name mappen (goalkeeper/referee → `"player"`). `reset()` setzt `persist`-Zustand zurück (`model.predictor.trackers[0].reset()` falls vorhanden). Import von ultralytics erst im Konstruktor.
  - `class BallSmoother(max_gap: int = 10)` mit `update(frame_index: int, detections: list[Detection]) -> Detection | None`: behält pro Frame nur den Ball mit höchster `conf`; fehlt er, wird bis `max_gap` Frames die letzte Position linear mit der letzten Geschwindigkeit fortgeschrieben (`conf=0.0`), danach `None`. `reset()` leert den Zustand.

- [ ] **Step 1: Tests**
  - `test_ball_keeps_highest_conf`: zwei Bälle conf 0.3/0.8 → zurück der mit 0.8.
  - `test_ball_extrapolates_gap`: Ball bei x=0 (Frame 0), x=10 (Frame 1), dann leere Frames → Frame 2 Mitte x≈20, `conf == 0.0`; nach 11 leeren Frames `None`.
  - `test_yolo_adapter_maps_classes`: Fake-`ultralytics.YOLO` per `monkeypatch.setitem(sys.modules, ...)`, Ergebnis mit Klassen 0 und 32 und Track-IDs → `Detection`-Liste mit `cls` `player`/`ball` und `track_id`.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Detector-Schnittstelle, YOLO-Adapter, Ball-Glättung`

### Task 6: Team-Klassifikation über Trikotfarben

**Files:**
- Create: `src/kicksight/teams.py`
- Test: `tests/test_teams.py`

**Interfaces:**
- Produces:
  - `jersey_color(frame: np.ndarray, bbox) -> np.ndarray | None` — Oberkörper-Ausschnitt (y 15–50 %, x 25–75 % der Box), Rasenpixel (Maske aus Task 4) entfernt, Median in Lab; `None` wenn < 20 Pixel übrig.
  - `class TeamClassifier(warmup_samples: int = 200, other_factor: float = 2.5)`:
    - `add_sample(color)`; `ready -> bool`; `fit()` — KMeans k=2 (`n_init=10, random_state=0`) auf Lab-Farben; Team 0 = Cluster mit hellerer L-Komponente (stabile Reihenfolge).
    - `predict(color) -> int` — 0/1; 2 wenn Abstand zum nächsten Zentrum > `other_factor` × 90.-Perzentil-Abstand (mind. 6) der Trainingssamples zu ihrem Zentrum.
  - `class TrackTeamVoter()`: `vote(track_id, team) -> int` liefert Mehrheitsteam der letzten 30 Stimmen dieses Tracks.

- [ ] **Step 1: Tests**
  - `test_two_teams_separated`: 100 Samples um Rot, 100 um Weiß (Rauschen) → nach `fit()` alle Weiß-Samples gleiches Team, alle Rot-Samples das andere; Weiß = Team 0.
  - `test_outlier_is_other`: nach Fit wird reines Gelb → 2.
  - `test_jersey_color_ignores_grass`: Box mit rotem Rechteck auf grünem Grund → Farbe nahe Rot in Lab (ΔE < 15).
  - `test_voter_majority`: Stimmen `[0,0,1,0]` → 0.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Teams über Trikotfarben`

### Task 7: Overlays zeichnen

**Files:**
- Create: `src/kicksight/draw.py`
- Test: `tests/test_draw.py`

**Interfaces:**
- Produces:
  - `TEAM_COLORS: dict[int | None, tuple[int,int,int]]` (Werte aus Global Constraints; `None` → Sonstige-Farbe).
  - `draw_frame(frame: np.ndarray, detections: list[Detection], ball: Detection | None) -> np.ndarray` — gibt Kopie zurück. Spieler: halbe Ellipse (`cv2.ellipse`, Winkel −45…235) unter `foot`, Achsen (0.6·Breite, 0.18·Breite), Dicke 2, antialiased; Track-ID klein unter der Ellipse. Ball: gefülltes Dreieck mit Spitze 8 px über der Box-Oberkante.

- [ ] **Step 1: Tests**
  - `test_draw_does_not_modify_input`: Eingabe-Array bleibt gleich.
  - `test_ellipse_in_team_color`: schwarzer Frame, Spieler Team 1 → im Bereich unter `foot` existieren Pixel nahe `(0,0,255)`.
  - `test_ball_marker_above_box`: Pixel nahe Weiß oberhalb der Ball-Box.
  - `test_no_detections_identical`: leere Liste, `ball=None` → Ausgabe == Eingabe.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Overlays (Ellipsen, Ball)`

### Task 8: Pipeline, `tracks.json`, Ende-zu-Ende, README

**Files:**
- Create: `src/kicksight/pipeline.py`, `README.md`
- Modify: `src/kicksight/cli.py` (echtes `run_analysis` importieren)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: alles aus Task 2–7.
- Produces: `run_analysis(source: str, out_dir: Path = Path("output"), max_seconds: float | None = None, weights: str = "yolo11m.pt", device: str | None = None, detector: Detector | None = None, cache_dir: Path = Path("cache")) -> Path` — gibt den Ergebnisordner zurück.

Ablauf pro Frame: `ShotTracker.update` → bei neuem Schnitt `detector.reset()`, `BallSmoother.reset()` → `wide = is_wide_shot` → wenn nicht `wide`: Frame unverändert schreiben, `FrameResult` mit leeren Detections → sonst detect, Trikotfarben sammeln (nur Weitwinkel) bis `ready`, dann `fit()` einmal; danach `predict` + `TrackTeamVoter` → `draw_frame` → schreiben. Frames vor dem Fit werden mit `team=None` gezeichnet. Ergebnisordner = `out_dir / <Videodateiname ohne Endung>`. `tracks.json` = `{"source", "video": VideoInfo als dict, "frames": [FrameResult.to_dict()]}`, `ensure_ascii=False`. Fortschritt alle 100 Frames auf stderr: `Frame 300/1500 (20 %)`.

- [ ] **Step 1: Tests** (mit `FakeDetector`, der pro Frame zwei Spieler + Ball liefert, und `make_video`)
  - `test_end_to_end_umlaut_path`: Video `Bayern – Dortmund Höhepunkte.mp4`, 40 grüne Frames mit einem roten und einem weißen Rechteck → Ordner enthält `analyse.mp4` (probe: 40 Frames, gerade Maße) und `tracks.json` mit 40 Frames; `TeamClassifier(warmup_samples=20)` per Parameter oder Monkeypatch, sodass späte Frames `team` 0/1 haben.
  - `test_closeup_frames_untouched`: 10 graue Frames → alle `wide == False`, keine Detections, FakeDetector wurde nicht aufgerufen.
  - `test_no_detections_still_outputs`: Detector liefert immer `[]`, Video 10 Frames → beide Dateien existieren.
  - `test_cut_resets_detector`: grün→rot→grün → `FakeDetector.reset` mindestens 2× aufgerufen.
- [ ] **Step 2–4:** FAIL → implementieren → PASS (`pytest -q` gesamt grün)
- [ ] **Step 5:** README (Deutsch, für Nicht-Programmierer): Python 3.12 installieren, `git clone`, `python -m venv .venv`, PyTorch mit CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu124`), `pip install -e .`, Beispiel `kicksight analyse "https://youtu.be/…"`, Hinweis auf YouTube-Nutzungsbedingungen, Ergebnisordner, Dateien per Kabel/Cloud aufs Handy (QR-Code folgt in Stufe 5).
- [ ] **Step 6:** Commit `feat: Pipeline Ende-zu-Ende + README`
