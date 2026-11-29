# Stufe 2 – Ruhe & Spielfeld Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ruhige, glatte Positionen ohne Track-IDs; Fußball-Modelle (Spieler/Torwart/Schiri/Ball + Spielfeldpunkte) mit automatischem Download; jede Weitwinkel-Position in Metern auf einem 105×68-m-Feld; `analyse.mp4` ohne Dauer-Overlays; `--debug` erzeugt ein Kontrollvideo mit Radar und ein `debug.zip` zum Zurückschicken.

**Architecture:** Bestehende Streaming-Pipeline aus Stufe 1. Neu: `weights.py` (Download), `smooth.py` (Glättung je Track), `pitch.py` (Keypoints → Homographie → Meter), `radar.py` (2D-Karte), `debug.py` (Kontrollausgaben). Modelle bleiben hinter injizierbaren Schnittstellen, Tests laufen ohne GPU/Netz.

**Tech Stack:** wie Stufe 1 + `gdown` (Google-Drive-Download).

**Spec:** `docs/superpowers/specs/2026-11-29-spielanalyse-design.md` (Stufe 2), Basis `docs/superpowers/plans/2026-11-29-stufe1-fundament.md`.

## Global Constraints

- Alle Constraints aus Stufe 1 gelten weiter (pathlib, deutsche Meldungen, `KicksightError`, H.264/yuv420p/faststart, Tests ohne Netz/GPU/Gewichte).
- Spielfeld: 105 m × 68 m, Ursprung links oben (x entlang Länge, y entlang Breite); Strafraum 16,5 × 40,32 m; Torraum 5,5 × 18,32 m; Mittelkreis r = 9,15 m; Elfmeterpunkt 11 m.
- Keypoint-Reihenfolge = `SoccerPitchConfiguration.vertices` aus roboflow/sports (32 Punkte, Index 0–31), nur mit den echten Maßen oben.
- Modell-Downloads (Google Drive via gdown):
  - `football-player-detection.pt` → `https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q`
  - `football-pitch-detection.pt` → `https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf`
  - Ablage: `~/.kicksight/models/`
- Keine Track-IDs mehr in irgendeinem Video.
- `analyse.mp4` enthält in Stufe 2 keine Overlays. Rohdaten nach `daten/tracks.json` (nicht mehr im Ergebnis-Hauptordner).
- Analyse-Takt: höchstens 25 Analyse-Frames pro Sekunde; bei 50-fps-Videos wird jeder 2. Frame analysiert, das Video selbst behält alle Frames.

## Review Focus

- Kalibrierung unmöglich (Nahaufnahme am Strafraum, < 4 sichere Punkte) → `pitch=None`, `calibrated=False`, kein Absturz, Radar zeigt „keine Kalibrierung“ (Task 3, 6).
- Google-Drive-Download scheitert (Kontingent „too many users“, offline) → Spielermodell fällt mit deutscher Warnung auf `yolo11m.pt` zurück, Kalibrierung wird mit Warnung abgeschaltet, Analyse läuft weiter (Task 1, 6).
- Entartete Homographie (alle Punkte fast auf einer Linie, Spiegelung) → verworfen, letzte gültige des Shots wird bis 25 Frames weiterverwendet (Task 3).
- 50-fps-Video → nur jeder 2. Frame analysiert, `analyse.mp4` hat trotzdem alle Frames (Task 6).
- Track verschwindet und neue ID taucht auf / Schnitt → Glättung übernimmt keine alten Werte (Task 2).

---

### Task 1: Modell-Download und Fußball-Detector mit Rollen

**Files:**
- Create: `src/kicksight/weights.py`
- Modify: `src/kicksight/models.py`, `src/kicksight/detect.py`, `pyproject.toml` (+`gdown`)
- Test: `tests/test_weights.py`, `tests/test_detect.py`

**Interfaces:**
- Produces:
  - `models.Detection` bekommt `role: Literal["player","goalkeeper","referee"] | None = None` und `pitch: tuple[float,float] | None = None` (beide in `to_dict`).
  - `weights.MODEL_URLS: dict[str,str]` (siehe Global Constraints); `weights.models_dir() -> Path` (`~/.kicksight/models`, anlegen); `weights.ensure_weights(name: str) -> Path` — vorhandene Datei zurück; unbekannter Name → als Pfad/Ultralytics-Name unverändert `Path(name)`; sonst `gdown.download(url, str(tmp), quiet=False)` in `<name>.part`, danach umbenennen; Fehler oder Datei < 1 MB → `KicksightError("Modell <name> konnte nicht geladen werden …")`.
  - `detect.YoloDetector`: Standard-`weights="football-player-detection.pt"`. Namen-Mapping: `player`/`person` → cls `player`, role `player`; `goalkeeper` → cls `player`, role `goalkeeper`; `referee` → cls `player`, role `referee`; `ball`/`sports ball` → `ball`. Spieler-Klassen über `track`, Ball über `predict` (wie bisher).
  - `detect.load_detector(weights: str, device: str | None) -> YoloDetector`: versucht `ensure_weights(weights)`; bei `KicksightError` und Standardgewichten Warnung `Hinweis: Fußball-Modell nicht verfügbar, nutze allgemeines Modell (yolo11m.pt).` auf stderr und `YoloDetector("yolo11m.pt")`.

- [ ] **Step 1: Tests**
  - `test_ensure_existing(tmp_path, monkeypatch)`: `models_dir` auf `tmp_path` gepatcht, Datei vorhanden → kein gdown-Aufruf.
  - `test_ensure_downloads(...)`: Fake-gdown schreibt 2 MB in den übergebenen Pfad → Rückgabe `<dir>/football-pitch-detection.pt`, keine `.part`-Datei übrig.
  - `test_ensure_too_small_raises`: Fake schreibt 10 Bytes → `KicksightError`.
  - `test_unknown_name_passthrough`: `ensure_weights("yolo11m.pt") == Path("yolo11m.pt")`.
  - `test_roles_mapping`: Fake-YOLO mit `names={0:"ball",1:"goalkeeper",2:"player",3:"referee"}`, Track-Ergebnis mit Klassen 1,2,3 → roles `goalkeeper, player, referee`, alle `cls=="player"`; `track`-`classes == [1,2,3]`, `predict`-`classes == [0]`.
  - `test_load_detector_fallback(monkeypatch, capsys)`: `ensure_weights` wirft → Detector mit `yolo11m.pt`, stderr enthält `Fußball-Modell nicht verfügbar`.
- [ ] **Step 2–4:** FAIL → implementieren → PASS (`pytest -q`)
- [ ] **Step 5:** Commit `feat: Fußball-Modelle mit Download und Rollen`

### Task 2: Glättung je Track, keine IDs im Bild

**Files:**
- Create: `src/kicksight/smooth.py`
- Modify: `src/kicksight/draw.py` (Track-ID-Text entfernen; Schiri gelb, Torwart in Teamfarbe falls bekannt, sonst gelb)
- Test: `tests/test_smooth.py`, `tests/test_draw.py`

**Interfaces:**
- Produces: `class TrackSmoother(alpha: float = 0.35, max_age: int = 15)`:
  - `apply(frame_index: int, detections: list[Detection]) -> list[Detection]` — ersetzt `bbox` jedes Spielers mit `track_id` durch EMA (`neu = alpha*roh + (1-alpha)*alt`); Track, der > `max_age` Frames fehlte, startet neu; Detections ohne `track_id` und Ball unverändert.
  - `reset()`.

- [ ] **Step 1: Tests**
  - `test_first_value_unchanged`: erster Frame → bbox unverändert.
  - `test_jitter_reduced`: bbox x springt abwechselnd 100/104 über 40 Frames → Standardabweichung der geglätteten x2 der letzten 20 < 1.0.
  - `test_follows_real_motion`: x steigt pro Frame um 5 → nach 30 Frames Abstand geglättet–roh < 15.
  - `test_reset_and_stale`: nach `reset()` bzw. nach 16 Frames Abwesenheit → erster neuer Wert unverändert.
  - `test_no_track_id_text` (in `test_draw.py`): Spieler mit `track_id=7` auf schwarzem Frame → kein weißer/teamfarbener Pixel mehr als 10 px unterhalb der Ellipse (Region `foot.y+axes+2 … +20`).
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Positionen glätten, Track-IDs entfernt`

### Task 3: Spielfeld-Kalibrierung (Homographie in Metern)

**Files:**
- Create: `src/kicksight/pitch.py`
- Test: `tests/test_pitch.py`

**Interfaces:**
- Produces:
  - `PITCH_LENGTH = 105.0`, `PITCH_WIDTH = 68.0`, `PITCH_VERTICES: np.ndarray` (32×2, Meter, Reihenfolge roboflow `vertices`), `PITCH_LINES: list[tuple[int,int]]` (deren `edges`, 0-basiert).
  - `KeypointFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]` → (xy 32×2 Pixel, conf 32).
  - `yolo_keypoints(weights: Path, device: str | None) -> KeypointFn` (Ultralytics-Pose, `res.keypoints.xy[0]`, `res.keypoints.conf[0]`; keine Person erkannt → conf alles 0).
  - `class PitchCalibrator(keypoint_fn: KeypointFn, min_conf: float = 0.5, min_points: int = 4, max_reproj_m: float = 1.5, hold_frames: int = 25)`:
    - `update(frame_index: int, frame: np.ndarray) -> np.ndarray | None` — 3×3 Homographie Bild→Meter. Punkte mit conf ≥ `min_conf`; < `min_points` oder ungültig → letzte gültige, solange ≤ `hold_frames` alt, sonst `None`. `cv2.findHomography(..., cv2.RANSAC, 1.0)` (Ransac-Schwelle in Metern, also Bild→Feld schätzen). Gültig nur wenn: ≥ 4 Inlier, mittlerer Reprojektionsfehler der Inlier ≤ `max_reproj_m`, Inlier nicht kollinear (Fläche der konvexen Hülle in Metern ≥ 20 m²), Determinante > 0 (keine Spiegelung).
    - `reset()` (bei Schnitt).
  - `to_pitch(H: np.ndarray, points: np.ndarray) -> np.ndarray` (N×2 Pixel → N×2 Meter, `cv2.perspectiveTransform`).
  - `on_pitch(p, margin=3.0) -> bool`.

- [ ] **Step 1: Tests** (synthetisch: bekannte Homographie `H_true` Meter→Bild, z. B. Perspektive auf die linke Hälfte, `PITCH_VERTICES` damit ins Bild projiziert)
  - `test_recovers_homography`: Fake-`keypoint_fn` liefert projizierte Punkte 0–16 mit conf 0.9, Rest 0 → `to_pitch(H, bild(30,20))` ≈ (30,20) ± 0.1 m.
  - `test_outlier_rejected`: ein Punkt um 80 px verschoben → Ergebnis weiter ± 0.3 m.
  - `test_too_few_points_none`: 3 Punkte → `None` (ohne vorherige gültige).
  - `test_collinear_rejected`: nur Punkte 0–5 (alle auf Torlinie x=0) → `None`.
  - `test_hold_last_valid`: gültig an Frame 0, danach Frames 1–25 ohne Punkte → nicht `None`; Frame 26 → `None`; nach `reset()` sofort `None`.
  - `test_vertices_dimensions`: Punkt 13 (Index) == (52.5, 0), Punkt 8 == (11, 34), Punkt 29 == (105, 68).
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Spielfeld-Kalibrierung in Metern`

### Task 4: Radar (2D-Taktikkarte)

**Files:**
- Create: `src/kicksight/radar.py`
- Test: `tests/test_radar.py`

**Interfaces:**
- Consumes: `PITCH_VERTICES`, `PITCH_LINES`, `TEAM_COLORS`.
- Produces: `render_radar(players: list[Detection], ball: Detection | None, width: int = 420, calibrated: bool = True) -> np.ndarray` — Höhe = `round(width*68/105)` + 2·Rand (Rand 10 px); dunkelgrüner Hintergrund, weiße Linien inkl. Mittelkreis; Spieler mit `pitch` als gefüllter Kreis (r=5) in Teamfarbe, Schiri gelb, Ball weiß r=3; `calibrated=False` → nur Feld + Text „keine Kalibrierung“. Hilfsfunktion `radar_xy(p: tuple[float,float], width: int) -> tuple[int,int]`.

- [ ] **Step 1: Tests**
  - `test_radar_size`: `render_radar([], None, 420).shape == (round(420*68/105)+20, 440, 3)`.
  - `test_player_dot_color`: Spieler Team 1 bei `pitch=(52.5, 34)` → Pixel an `radar_xy((52.5,34),420)` ≈ `TEAM_COLORS[1]`.
  - `test_player_without_pitch_ignored`: Spieler mit `pitch=None` → Bild identisch zu leerem Radar.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Radar-Karte`

### Task 5: Debug-Ausgaben

**Files:**
- Create: `src/kicksight/debug.py`
- Test: `tests/test_debug.py`

**Interfaces:**
- Consumes: `draw_frame`, `render_radar`, `VideoWriter`.
- Produces: `class DebugOutput(result_dir: Path, fps: float, size: tuple[int,int], still_every_s: float = 5.0)` als Context-Manager:
  - `add(fr: FrameResult, frame: np.ndarray, players, ball, calibrated: bool)` — schreibt in `debug/analyse_debug.mp4`: Ellipsen (geglättet), Radar unten rechts (Breite = 30 % Bildbreite, halbtransparent), oben links Text `Szene {shot_id} | {"Weitwinkel" | "Nahaufnahme"} | {"kalibriert" | "nicht kalibriert"}`; alle `still_every_s` Sekunden zusätzlich `debug/stills/{index:06d}.jpg`.
  - `log(msg: str)` → `debug/log.txt` (UTF-8).
  - `close()` → schreibt `debug.zip` (im Ergebnisordner) mit `debug/log.txt`, `debug/stills/*`, `daten/tracks.json` (falls vorhanden); ohne das Video. Ziel: < 25 MB.

- [ ] **Step 1: Tests**
  - `test_debug_files(tmp_path)`: 60 Frames @25 fps, `still_every_s=1.0`, `add` je Frame, `close()` → `debug/analyse_debug.mp4` mit 60 Frames, Stills `000000.jpg`, `000025.jpg`, `000050.jpg`; `debug.zip` enthält `debug/log.txt` und diese 3 Stills.
  - `test_overlay_text_present`: erster Debug-Frame unterscheidet sich vom Original im Bereich oben links (0:30, 0:300).
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Debug-Ausgaben zum Zurückschicken`

### Task 6: Pipeline umbauen, CLI, README

**Files:**
- Modify: `src/kicksight/pipeline.py`, `src/kicksight/cli.py`, `src/kicksight/models.py` (`FrameResult.calibrated: bool = False`), `README.md`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: alles aus Task 1–5.
- Produces: `run_analysis(source, out_dir=Path("output"), max_seconds=None, weights="football-player-detection.pt", device=None, detector=None, cache_dir=Path("cache"), team_classifier=None, keypoint_fn: KeypointFn | None = None, debug: bool = False, analysis_fps: float = 25.0) -> Path`. CLI: neue Option `--debug`; `--weights`-Standard angepasst.

Ablauf-Änderungen gegenüber Stufe 1:
- `step = max(1, round(info.fps / analysis_fps))`; nur Frames mit `i % step == 0` werden analysiert (Shot-Tracker läuft auf allen Frames); Smoother/Ball-Lücken zählen in Analyse-Frames.
- Bei Schnitt zusätzlich `smoother.reset()`, `calibrator.reset()`.
- Nach Teamzuordnung: Glättung (`TrackSmoother.apply`) → wenn Kalibrierung `H` vorhanden: `det.pitch = to_pitch(H, foot)` für Spieler und Ball (Ball: Box-Mitte); außerhalb `on_pitch` → `pitch=None`. `fr.calibrated = H is not None`.
- Schiri (`role=="referee"`) nicht in Team-Samples, `team=TEAM_OTHER`.
- `keypoint_fn is None` → `ensure_weights("football-pitch-detection.pt")` + `yolo_keypoints`; scheitert der Download → Warnung `Hinweis: Spielfeld-Modell nicht verfügbar, keine Meter-Angaben.` und Kalibrierung aus.
- `analyse.mp4` = Originalframes (keine Overlays). Rohdaten nach `daten/tracks.json`. `debug=True` → `DebugOutput` bekommt jeden Frame (nicht analysierte Frames mit den Overlays des letzten analysierten Frames).
- Am Ende auf stdout: Anteil kalibrierter Weitwinkel-Frames, z. B. `Spielfeld erkannt in 78 % der Weitwinkel-Szenen.`

- [ ] **Step 1: Tests** (bestehende Tests anpassen: `tracks.json` jetzt unter `daten/`; Fake-`keypoint_fn` übergeben)
  - `test_main_video_has_no_overlays`: `analyse.mp4` Frame 20 ≈ Eingangsframe 20 (mittlere Abweichung < 3).
  - `test_pitch_positions_written`: Fake-`keypoint_fn` mit synthetischer Homographie → letzte Frames in `tracks.json` haben `calibrated: true` und Spieler mit `pitch` (2 Zahlen zwischen 0 und 105 bzw. 68).
  - `test_no_calibration_ok`: `keypoint_fn` liefert immer conf 0 → `calibrated: false`, `pitch: null`, Dateien vorhanden.
  - `test_50fps_every_second_frame`: 40 Frames @50 fps → FakeDetector 20× aufgerufen, `analyse.mp4` 40 Frames.
  - `test_debug_flag`: `debug=True` → `debug/analyse_debug.mp4` und `debug.zip` existieren.
  - `test_referee_not_in_teams`: FakeDetector mit zusätzlichem gelben Spieler `role="referee"` → in `tracks.json` immer `team == 2`.
- [ ] **Step 2–4:** FAIL → implementieren → PASS (`pytest -q` gesamt)
- [ ] **Step 5:** README: Modelle laden sich beim ersten Start automatisch (~200 MB); `--debug` erklären („Wenn etwas komisch aussieht: mit `--debug` starten und `debug.zip` an Claude schicken“); Ergebnisordner-Tabelle aktualisieren.
- [ ] **Step 6:** Commit `feat: Pipeline mit Spielfeld, Glättung und Debug-Modus`
