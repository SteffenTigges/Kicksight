# Stufe 3b – Claude als Analyst Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Statt Regel-Szenen: Video in Sequenzen zerlegen, je Sequenz ein Analyse-Paket bauen, von Claude Code (`claude -p`) nach Analysten-Checkliste bewerten lassen und die Zeichenbefehle exakt in Freeze-Clips umsetzen.

**Architecture:** `sequences.py` (Sequenzen + Gefährlichkeit) → `package.py` (Standbilder mit Nummern + `daten.json`) → `analyst.py` (Prompt, JSON-Schema, Aufruf `claude -p --output-format json --tools Read --allowedTools Read --json-schema …`, Prompt über stdin, Arbeitsordner = Paket) → `drawing.py` (Zeichenbefehle) → `clips.py` (generisch mit `annotate_fn`). `scenes.py`/`telestration.py` entfallen; `tactics.py` bleibt (Spielrichtung, Ballbesitz).

**Tech Stack:** wie bisher; Claude Code CLI auf dem PC des Nutzers (geprüft: `-p`, `--output-format json` liefert `structured_output`, `Read` liest Bilder).

**Spec:** `docs/superpowers/specs/2026-11-29-spielanalyse-design.md` (Abschnitt „Neuausrichtung …“).

## Global Constraints

- Alle bisherigen Constraints gelten.
- Sequenz = zusammenhängende Weitwinkel-Frames eines Shots, ≥ 3 s, ≥ 50 % kalibriert. Höchstens 12 Sequenzen an Claude (nach Gefährlichkeit), höchstens 8 Szenen im Ergebnis (nach `wichtigkeit`, dann Zeit).
- Paket: 5 Standbilder (gleichmäßig über die Sequenz, bevorzugt kalibriert), Breite 1280 px, Spielernummern als Kreis-Badge über dem Kopf in Teamfarbe; Nummern je Sequenz 1…N nach Track-ID.
- Claude-Aufruf: Timeout 300 s; Fehler → Sequenz überspringen; Kontingent-/Login-Fehler (`is_error` und Text enthält „limit“, „login“ oder „auth“) → keine weiteren Aufrufe, deutliche Meldung.
- Kein `claude` im PATH → Meldung „Claude Code ist nicht installiert – Schlüsselszenen werden übersprungen. Anleitung: README, Abschnitt Claude Code.“, Analyse sonst erfolgreich.
- Zeichenvokabular: `kreis` (spieler[], farbe), `pfeil` (von, nach, art pass|lauf), `laufweg` (spieler; Pfad der letzten 2 s), `kette` (spieler[]), `zone` (spieler[], farbe), `abstand` (spieler[2]). Farben: `team`, `rot`, `gelb`, `weiss`. Unbekannte Nummern werden ignoriert.
- Freeze-Bild: Überschrift oben (Claudes `titel`), Bildtext unten (`bildtext`, ≤ 110 Zeichen), Markierungen; keine Nummern.
- Pro Szene `szenen/NN_<slug>_<MM>m<SS>s.mp4/.jpg/.txt` (`.txt` = alle Texte); `uebersicht.txt`; `daten/analysen.json`.

## Review Focus

- Claude antwortet mit Text statt gültigem JSON oder bricht ab → Sequenz übersprungen, Rest läuft (Task 3).
- Kontingent erschöpft mitten im Lauf → Stopp weiterer Aufrufe, bisherige Szenen bleiben (Task 3, 5).
- Zeichenbefehl mit Spieler, der im Freeze-Bild nicht erkannt ist → Befehl auslassen, kein Absturz (Task 4).
- Freeze-Bild ohne Homographie → `laufweg`/`abstand` auslassen, Rest zeichnen (Task 4).
- Windows: `claude` als `.cmd`-Shim → Aufruf mit Prompt über stdin, nicht als Argument (Task 3).

---

### Task 1: Sequenzen
- Create `src/kicksight/sequences.py`: `@dataclass Sequence(shot_id, start_frame, end_frame, keyframes: list[int], danger: float)`; `find_sequences(data: dict, min_s=3.0, n_keyframes=5) -> list[Sequence]`; `pick_for_analysis(seqs, limit=12) -> list[Sequence]` (nach `danger`, Ergebnis zeitlich sortiert). `danger` = Dauer-Anteil (≤ 1) + Nähe des Balls/Spieler zum nächsten Tor (1 − min. Abstand/52,5).
- Tests `tests/test_sequences.py`: Nahaufnahmen trennen Sequenzen; < 3 s ignoriert; 5 Keyframes im Fenster, sortiert; Ball 5 m vor dem Tor → höheres `danger` als Ball an der Mittellinie; `pick_for_analysis` begrenzt und sortiert.
- Commit `feat: Sequenzen`

### Task 2: Analyse-Pakete
- Create `src/kicksight/package.py`: `number_map(data, seq) -> dict[int, int]` (Nummer → Track-ID); `build_package(video, data, seq, out_dir) -> Path` schreibt `bild1.jpg…bild5.jpg` und `daten.json` (`teams`, `spielrichtung`, je Bild `zeit_s`, `ballbesitz`, `spieler: [{nr, team, rolle, x, y}]`, `ball`), `nummern.json`.
- Tests: Nummern stabil über Keyframes; Dateien vorhanden; Badge-Pixel in Teamfarbe über dem Kopf; Spieler ohne Track-ID bekommen keine Nummer.
- Commit `feat: Analyse-Pakete`

### Task 3: Claude-Analyst
- Create `src/kicksight/analyst.py`: `SCHEMA` (Felder: `relevant`, `wichtigkeit` 1–5, `titel`, `phase`, `tortyp`, `team_im_fokus`, `freeze_bild` 1–5, `bildtext`, `entstehung`, `kipp_moment`, `gut`, `schlecht`, `taktische_idee`, `markierungen[]`), `build_prompt(daten: dict) -> str` (Analysten-Checkliste aus der Spec, Vokabular, Regeln: nur Sichtbares bewerten, vorsichtig formulieren, irrelevant bei Jubel/Nahaufnahme/Wiederholung), `find_claude() -> str | None`, `class QuotaError(Exception)`, `analyse(pkg_dir, claude_bin) -> dict | None`.
- Tests mit gefälschtem `subprocess.run`: gültige Antwort → dict; `is_error` mit „usage limit“ → `QuotaError`; kaputtes JSON → `None`; Timeout → `None`; Prompt über `input=`.
- Commit `feat: Claude als Analyst`

### Task 4: Zeichenbefehle
- Create `src/kicksight/drawing.py`: `render_analysis(img, frame, analysis, numbers, data, team_colors) -> np.ndarray` (Vokabular aus Global Constraints; `laufweg` über Pitch-Positionen der letzten 2 s, mit aktueller Homographie ins Bild projiziert; `abstand` mit Meter-Label aus Pitch-Daten; Überschrift + Bildtext).
- Tests: jeder Befehlstyp verändert Pixel; unbekannte Nummer → kein Absturz; ohne Homographie → `abstand`/`laufweg` ausgelassen; Eingabe unverändert.
- Commit `feat: Zeichenbefehle`

### Task 5: Einbau, Clips, README
- `clips.render_clip(video, fps, size, freeze_frame, annotate_fn, out_path)` generisch; `scenes.py`, `telestration.py` + Tests entfernen.
- `pipeline.render_scenes` → Sequenzen → Pakete (`daten/pakete/NN/`) → Claude → Auswahl → Clips/Texte/Übersicht; `daten/analysen.json`; Debug-ZIP enthält `daten/analysen.json`.
- README: Abschnitt „Claude Code einrichten“ (Installation per PowerShell, `claude` einmal starten und anmelden), Abschnitt Schlüsselszenen neu.
- Tests: Ende-zu-Ende mit Fake-Analyst → Szene mit Titel-Slug; ohne `claude` → Hinweis in `uebersicht.txt`.
- Commit `feat: Claude-Analyse in der Pipeline`
