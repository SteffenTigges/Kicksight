# Stufe 3a – Erste Schlüsselszenen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nach der Analyse liegen in `szenen/` Einzelclips (+ Standbild) der aussagekräftigsten Momente „Kompakter Block“ und „Lücke zwischen den Ketten“ für beide Teams: Szene läuft, wird langsamer, friert 3,5 s mit Markierungen (Kreise, Kettenlinien, Abstände in Metern, schattierte Fläche, Überschrift) ein und läuft weiter.

**Architecture:** Durchlauf 1 (bestehende Pipeline) speichert pro Frame zusätzlich die Homographie. Durchlauf 2 arbeitet nur auf diesen Daten: `tactics.py` (Spielrichtung, Ballbesitz, Ketten, Kennzahlen) → `scenes.py` (Kandidaten-Fenster, Auswahl) → `telestration.py` (Zeichnen im Bild über inverse Homographie) → `clips.py` (Clip-Schnitt per ffmpeg-Seek). Reine Funktionen auf Daten, daher ohne Video/GPU testbar.

**Tech Stack:** wie bisher (numpy, OpenCV, imageio-ffmpeg).

**Spec:** `docs/superpowers/specs/2026-11-29-spielanalyse-design.md` (Abschnitt „Markierungen“ und „Umgeplant … Stufe 3a“).

## Global Constraints

- Alle Constraints aus Stufe 1 und 2 gelten weiter.
- Spielfeld 105 × 68 m, x entlang der Länge. „Eigenes Tor links“ heißt x = 0.
- Lücke = Abstand Abwehrkette–Mittelfeldkette > 15 m (aus Spec) **oder** seitlicher Abstand zweier benachbarter Abwehrspieler > 14 m (meine Wahl).
- Kompakt = Abstand Abwehr–Mittelfeld ≤ 10 m **und** Breite der Abwehrkette ≤ 35 m (meine Wahl).
- Eine Szene zählt nur, wenn die Bedingung ≥ 1,0 s ununterbrochen hält und ≥ 6 Feldspieler des Teams kalibriert sichtbar sind.
- Höchstens 3 Szenen je (Typ, Team), höchstens 30 insgesamt; zwei Szenen mindestens 8 s auseinander.
- Clip: 3 s Vorlauf normal, 1 s Zeitlupe (halbe Geschwindigkeit), 3,5 s Freeze (Markierungen in 0,4 s einblenden), 2 s Nachlauf.
- Überschrift im Freeze in Großbuchstaben, Teamname = Trikotfarbe („TEAM ROT – KOMPAKT GEGEN DEN BALL“, „TEAM BLAU – LÜCKE ZWISCHEN DEN KETTEN (18 m)“).
- Dateinamen: `szenen/NN_<typ>_team-<farbe>_<MM>m<SS>s.mp4` und `.jpg`; `<typ>` ∈ {`kompakt`, `luecke`}.
- Schriften mit Umlauten über Pillow (`cv2.putText` kann keine Umlaute). Schriftsuche: `C:\Windows\Fonts\arialbd.ttf`, dann `DejaVuSans-Bold.ttf` (Linux-Systempfade), sonst `ImageFont.load_default(size)`. `pillow` wird Abhängigkeit.

## Review Focus

- Kein Torwart je sichtbar → Spielrichtung unbekannt → keine Szenen dieses Abschnitts, aber kein Absturz, Hinweis im Log (Task 2).
- Halbzeit-Seitenwechsel in der Zusammenfassung → Richtung nach Torwart-Sichtungen zeitlich umschalten (Task 2).
- Video ohne einzige passende Szene → `szenen/` mit `uebersicht.txt` „Keine passenden Szenen gefunden“, Analyse gilt als erfolgreich (Task 4, 6).
- Szene kurz vor Videoende → Clip kürzer statt Absturz (Task 5).
- Homographie im Freeze-Frame fehlt (gehaltener Frame nicht kalibriert) → Freeze auf nächsten kalibrierten Frame im Fenster legen (Task 4).

---

### Task 1: Homographie speichern, Teamfarb-Namen, Pillow-Text

**Files:**
- Modify: `src/kicksight/models.py` (`FrameResult.homography: list[list[float]] | None = None`), `src/kicksight/pipeline.py` (H in `fr.homography` als 3×3-Liste, gerundet auf 6 Stellen; Teamzentren als `teams` in `tracks.json`: `{"0": {"lab": [...], "name": "rot"}, "1": …}`), `pyproject.toml` (+`pillow`)
- Create: `src/kicksight/colors.py`, `src/kicksight/text.py`
- Test: `tests/test_colors.py`, `tests/test_text.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `colors.color_name(lab: Sequence[float]) -> str` — deutsch, klein: `weiß` (L>200, Chroma<15), `schwarz` (L<50), `grau` (Chroma<12), sonst nach Farbton (Hue aus a/b): `rot`, `orange`, `gelb`, `grün`, `türkis`, `blau`, `lila`, `pink`; dunkles Blau mit L<90 und Chroma<25 → `dunkelblau`.
  - `TeamClassifier.center_lab(team: int) -> np.ndarray` (ungewichtet).
  - `text.draw_text(img: np.ndarray, text: str, org: tuple[int,int], size: int, color: tuple[int,int,int], bg: tuple[int,int,int] | None = None) -> np.ndarray` (BGR rein/raus, Umlaute korrekt).
- [ ] **Step 1: Tests** — `color_name(to_lab((30,30,220)))=="rot"`, `((240,240,240))=="weiß"`, `((20,20,20))=="schwarz"`, `((140,60,20))` (BGR dunkelblau) `in {"blau","dunkelblau"}`; `draw_text` mit „ÄÖÜ ß“ verändert Pixel im Zielbereich; Pipeline-Test: letzter kalibrierter Frame hat `homography` 3×3, `tracks.json["teams"]["1"]["name"]=="rot"` im Rot/Weiß-Testvideo.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Homographie speichern, Teamfarb-Namen, Text mit Umlauten`

### Task 2: Spielrichtung und Ballbesitz

**Files:**
- Create: `src/kicksight/tactics.py`
- Test: `tests/test_tactics.py`

**Interfaces:**
- Consumes: `tracks.json`-Struktur (Frames als dicts wie `FrameResult.to_dict()`).
- Produces:
  - `team_sides(frames: list[dict]) -> Callable[[float, int], str | None]` — gibt für (Zeit s, Team) `"left"`/`"right"` (Seite des eigenen Tors) oder `None`. Quelle: Torwart-Detections mit `team` und `pitch`; Seite = `"left"` wenn x < 52,5. Für Zeit t gilt die zeitlich nächste Sichtung dieses Teams; fehlt das Team, gilt die Gegenseite der nächsten Sichtung des anderen Teams. Keine Sichtung → immer `None`.
  - `possession(frames: list[dict], radius_m: float = 2.5, min_frames: int = 3) -> list[int | None]` — je Frame das Team in Ballbesitz: Spieler mit `pitch` nächster am Ball (`pitch`) innerhalb `radius_m`; Wechsel erst nach `min_frames` aufeinanderfolgenden Frames; ohne Ball den letzten Wert bis 25 Frames halten, dann `None`.
- [ ] **Step 1: Tests**
  - `test_sides_from_goalkeeper`: Torwart Team 0 bei x=5 zu t=10 → `sides(12,0)=="left"`, `sides(12,1)=="right"`.
  - `test_sides_halftime_switch`: Team 0 Torwart x=5 bei t=10, x=100 bei t=400 → `sides(20,0)=="left"`, `sides(390,0)=="right"`.
  - `test_sides_none`: keine Torwart-Sichtung → `None`.
  - `test_possession_switch_needs_frames`: Ball 1 m neben Team-0-Spieler 5 Frames, dann 2 Frames neben Team 1 → alle 7 Werte 0; ab 3. Frame bei Team 1 → 1.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Spielrichtung und Ballbesitz`

### Task 3: Ketten und Kennzahlen

**Files:**
- Modify: `src/kicksight/tactics.py`
- Test: `tests/test_tactics.py`

**Interfaces:**
- Produces:
  - `@dataclass Shape(team: int, defenders: list[int], midfielders: list[int], line_gap_m: float, back_width_m: float, max_lateral_gap_m: float, lateral_gap_pair: tuple[int,int] | None, back_depth_m: float)` — Listen enthalten Indizes in die Detection-Liste des Frames.
  - `team_shape(frame: dict, team: int, own_side: str) -> Shape | None` — Feldspieler (`role=="player"`, `team`, `pitch` vorhanden) als Abstand zum eigenen Tor (`x` bzw. `105-x`); < 6 Spieler → `None`. Ketten: sortieren nach Abstand; Abwehr = die tiefsten 4 (bei 6–7 Spielern die tiefsten 3), Mittelfeld = die nächsten bis zu 4. `line_gap_m` = Median-Abstand Mittelfeld − Median-Abstand Abwehr. `back_width_m` = Spannweite der y-Werte der Abwehr. `max_lateral_gap_m` = größter y-Abstand benachbarter Abwehrspieler (nach y sortiert) mit Paar. `back_depth_m` = Median-Abstand Abwehr zum eigenen Tor.
- [ ] **Step 1: Tests** (synthetische Frames, Team 0 verteidigt links)
  - `test_shape_compact`: Abwehr bei x=20 (y 20,30,40,50), Mittelfeld x=28 (y 22,32,42,52) → `line_gap_m≈8`, `back_width_m≈30`, `max_lateral_gap_m≈10`, `back_depth_m≈20`.
  - `test_shape_right_side`: gleiche Formation gespiegelt (x → 105−x), `own_side="right"` → gleiche Werte.
  - `test_shape_gap`: Mittelfeld bei x=40 → `line_gap_m≈20`.
  - `test_shape_too_few`: 5 Spieler → `None`.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Ketten und Kennzahlen`

### Task 4: Szenen finden und auswählen

**Files:**
- Create: `src/kicksight/scenes.py`
- Test: `tests/test_scenes.py`

**Interfaces:**
- Consumes: `team_sides`, `possession`, `team_shape`.
- Produces:
  - `@dataclass Scene(kind: Literal["kompakt","luecke"], team: int, start_frame: int, end_frame: int, freeze_frame: int, value_m: float, score: float)`; `freeze_frame` ist immer ein Frame mit `homography`.
  - `find_scenes(data: dict) -> list[Scene]` — `data` = geladenes `tracks.json`. Nur Frames, in denen das Team **nicht** in Ballbesitz ist (gegen den Ball) und kalibriert. Fenster pro (Shot, Team, Typ) bei durchgehender Bedingung (Global Constraints); Frames ohne Shape unterbrechen. `freeze_frame` = Frame mit Extremwert (kompakt: kleinster `line_gap_m`; Lücke: größter Gap-Wert). Score: kompakt `= dauer_s * (10 - line_gap_m + 1)`; Lücke `= dauer_s * (gap - 15 + 1)`.
  - `select_scenes(scenes: list[Scene], fps: float) -> list[Scene]` — nach Score absteigend, Regeln aus Global Constraints, Ergebnis zeitlich sortiert.
- [ ] **Step 1: Tests** (synthetisches `data` mit 50 fps, 2 Torwart-Sichtungen, Ball beim Gegner)
  - `test_find_compact`: 2 s kompakte Formation → genau 1 Scene `kompakt`, Team 0, `freeze_frame` im Fenster.
  - `test_short_window_ignored`: 0,6 s → keine Scene.
  - `test_in_possession_ignored`: Team 0 hat den Ball → keine Scene.
  - `test_gap_found`: Mittelfeld 20 m vor Abwehr für 1,5 s → `luecke` mit `value_m≈20`.
  - `test_select_limits`: 5 Kandidaten gleicher Art/Team → 3; zwei Kandidaten 3 s auseinander → nur der bessere.
  - `test_freeze_needs_homography`: Extremwert-Frame ohne `homography` → `freeze_frame` = nächster Frame im Fenster mit Homographie.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Schlüsselszenen finden und auswählen`

### Task 5: Markierungen zeichnen und Clips schneiden

**Files:**
- Create: `src/kicksight/telestration.py`, `src/kicksight/clips.py`
- Modify: `src/kicksight/video.py` (`read_range(path, start_s: float, end_s: float) -> Iterator[np.ndarray]` per `input_params=["-ss", str(start_s)]`, `-t` Dauer)
- Test: `tests/test_telestration.py`, `tests/test_clips.py`

**Interfaces:**
- Consumes: `Scene`, `team_shape`, `team_sides`, `text.draw_text`, `TEAM_COLORS`.
- Produces:
  - `telestration.annotate(frame_img: np.ndarray, frame: dict, scene: Scene, side: str, team_name: str, alpha: float = 1.0) -> np.ndarray` — zeichnet mit `H_inv = inv(homography)`:
    - Kompakt: Ellipsen unter Abwehr- und Mittelfeldspielern (Teamfarbe), Linie durch Abwehr (nach y sortiert) und durch Mittelfeld (weiß, 3 px), Fläche zwischen beiden Linien halbtransparent in Teamfarbe (35 %), seitliche Abstände der Abwehr als „7 m“ an den Segmentmitten, Abstand der Ketten als „8 m“ mittig zwischen den Linien.
    - Lücke: wie oben, Fläche rot (40 %), Abstand rot hervorgehoben; Gegenspieler (anderes Team), deren `pitch` zwischen den Ketten liegt, bekommen einen roten Pfeil von oben (Spitze 10 px über dem Kopf).
    - Überschrift oben links (schwarzer Balken, weiße Schrift, Größe = Bildhöhe/24).
    - `alpha` < 1 blendet alle Markierungen anteilig über das Original.
  - `clips.render_clip(video: Path, data: dict, scene: Scene, out_path: Path, team_name: str, side: str) -> Path` — Ablauf und Zeiten aus Global Constraints; schreibt zusätzlich `out_path.with_suffix(".jpg")` (Freeze-Bild, voll annotiert).
- [ ] **Step 1: Tests**
  - `test_annotate_changes_pixels_between_lines`: synthetischer Frame (Rasen grün), Homographie aus Stufe-2-Tests, kompakte Formation → Pixel in der Mitte zwischen den projizierten Ketten weicht vom Original ab; Original unverändert.
  - `test_annotate_alpha_zero_identity`: `alpha=0` → Ausgabe == Eingabe.
  - `test_render_clip_lengths(tmp_path)`: synthetisches 25-fps-Video 20 s, Szene mit `freeze_frame` bei 10 s → Clip-Frames = 25·3 + 25·1·2 + round(25·3,5) + 25·2 = 75+50+88+50 = 263 (±2), `.jpg` existiert.
  - `test_render_clip_near_end`: `freeze_frame` 1 s vor Ende → Clip ohne Absturz, Nachlauf gekürzt.
- [ ] **Step 2–4:** FAIL → implementieren → PASS
- [ ] **Step 5:** Commit `feat: Markierungen und Szenen-Clips`

### Task 6: In die Analyse einbauen, Startdatei, README

**Files:**
- Modify: `src/kicksight/pipeline.py` (nach `tracks.json`: `find_scenes` → `select_scenes` → je Szene `render_clip`; `szenen/uebersicht.txt` mit einer Zeile je Szene `01  00:37  Team Rot  kompakt gegen den Ball (8 m)`; Konsolenausgabe `5 Schlüsselszenen gefunden → <Pfad>\szenen`), `Kicksight starten.bat` (kein `--max-seconds` mehr; vorher Frage „Nur kurzer Test (2 Minuten)? (j/n)“ → bei `j` `--max-seconds 120`), `README.md`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: alles aus Task 1–5.
- [ ] **Step 1: Tests**
  - `test_scenes_rendered`: synthetisches Video 12 s mit 8 roten + 8 weißen Spielern in kompakter Formation (FakeDetector mit `role`, Torwart je Team, Ball beim weißen Team), `kp_good` → `szenen/` enthält ≥ 1 `.mp4` + `.jpg` mit `kompakt` im Namen und `uebersicht.txt`.
  - `test_no_scenes_message`: Testvideo ohne kalibrierte Frames → `uebersicht.txt` enthält „Keine passenden Szenen gefunden“.
- [ ] **Step 2–4:** FAIL → implementieren → PASS (`pytest -q` gesamt)
- [ ] **Step 5:** README: Abschnitt „Schlüsselszenen“ (was die Clips zeigen, Dateinamen, Hinweis „noch nur Kompaktheit und Lücken – weitere Szenentypen folgen“).
- [ ] **Step 6:** Commit `feat: Schlüsselszenen in der Analyse`
