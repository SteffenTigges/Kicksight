# Kicksight – Design

> **Abgelöst** durch `2026-11-29-spielanalyse-design.md` (Ziele, Features, Stufen). Technik-Teil gilt weiter.

Automatische Videoanalyse von Fußball-Highlights. Läuft lokal auf einem Windows-PC
mit Nvidia-Grafikkarte, kostet nichts, Ergebnis lässt sich aufs Handy/Tablet schicken.

## Nutzer & Rahmen

- Ein Nutzer (Fan), privat, kein Budget. Keine bezahlten APIs.
- Hardware: PC mit Nvidia-GPU (Modell noch offen). Windows wird angenommen; Linux muss auch laufen.
- Rechenzeit darf lang sein (10–30 min für ein 5-min-Video ist ok).
- Nutzer programmiert nicht: Start per einem Befehl, verständliche deutsche Meldungen.

## Eingabe

- YouTube-Link (Download per `yt-dlp`) **oder** lokale Videodatei.
- Hauptmaterial: TV-Highlights (Sky, DAZN, Sportschau). Also: Schnitte, Zooms, Zeitlupen,
  Wiederholungen, Einblendungen. Eigene Aufnahmen sollen ebenfalls funktionieren.
- Hinweis an den Nutzer: Downloads verstoßen gegen die YouTube-Nutzungsbedingungen; Ergebnisse nur privat nutzen.

## Ausgabe (pro Analyse ein Ordner `output/<videoname>/`)

| Datei | Inhalt |
|---|---|
| `analyse.mp4` | Ganzes Video mit Overlays, H.264/yuv420p, `+faststart` (läuft auf jedem Handy) |
| `szenen/*.mp4` | Einzelclips der Schlüsselszenen (Zeitlupe + Freeze an der Schlüsselstelle) |
| `bericht.pdf` | Bericht (siehe Features 5–8) |
| `tracks.json` | Rohdaten pro Frame (Grundlage für Bericht und späteren Editor) |

Nach der Analyse: lokaler Mini-Webserver + QR-Code im Terminal → Download aufs Handy im selben WLAN.

## Features

1. **Spieler einkreisen**: Ellipse unter jedem Spieler in Teamfarbe, Ball markiert, Tracking über Frames.
2. **Teams automatisch**: Trikotfarben clustern (2 Teams + „Sonstige“ für Schiri/Torwart).
3. **Szenenerkennung**: Kameraschnitte erkennen; Nahaufnahmen/Wiederholungen (wenig Rasen im Bild) bekommen keine Taktik-Overlays.
4. **Taktikkarte (Radar)**: Spielfeld-Keypoints → Homographie → 2D-Positionen in Metern, Mini-Karte im Video.
5. **Abwehrketten-Score**: Abstand Abwehr–Mittelfeld, Kettenbreite, Kettenhöhe; Lücke > 15 m zwischen Ketten = roter „Fehler-Kandidat“.
6. **Pfeile für Pässe & Laufwege**: Ballbesitzwechsel innerhalb eines Teams = Pass-Pfeil; Laufweg = Spur der letzten Sekunden.
7. **„Bessere Option“**: Im Freeze-Moment freie Passwege (kein Gegner näher als 2 m an der Passlinie) als gestrichelte Pfeile.
8. **Tor-Detektor über Anzeigetafel**: OCR auf Spielstand-Einblendung; Änderung = Tor → Szene ab 20 s davor.
9. **Tor-Rekonstruktion**: 4–6 Standbilder pro Tor + Radar daneben.
10. **Szenen-Steckbrief**: Pro Schlüsselszene eine PDF-Seite: Minute, Spielstand, Standbilder, 3–4 Sätze KI-Text („Gut / Schlecht / Taktische Idee“) von lokalem LLM (Ollama, z. B. Qwen2.5-VL), Taktik-Lexikon-Kasten.
11. **Editor (später)**: Vorschläge korrigieren, selbst zeichnen.

## Stufen (je ein eigener Implementierungsplan)

1. **Fundament**: Eingabe, Video-I/O, Szenen, Erkennung + Tracking, Teams, Ellipsen, `analyse.mp4`, `tracks.json`. (Features 1–3)
2. **Spielfeld**: Homographie, Radar, Abwehrketten-Score. (4, 5)
3. **Spielzüge**: Ballbesitz, Pässe, Laufwege, „Bessere Option“. (6, 7)
4. **Schlüsselszenen**: Anzeigetafel-OCR, Tor-Detektor, Szenenclips, Tor-Rekonstruktion. (8, 9)
5. **Bericht & Teilen**: PDF, lokales LLM, Lexikon, QR-Code-Server. (10)
6. **Editor**. (11)

## Technik

- Python ≥ 3.11, Paket `kicksight`, CLI `kicksight analyse <link-oder-datei>`.
- Erkennung: Ultralytics YOLO (Standard: `yolo11m.pt`, COCO „person“ + „sports ball“); optional eigene Fußball-Gewichte per `--weights`.
- Tracking: ByteTrack via Ultralytics `model.track(persist=True)`.
- Video: OpenCV lesen; Schreiben über `imageio-ffmpeg` (bringt ffmpeg mit, wichtig für Windows).
- Alles modellabhängige liegt hinter einer Schnittstelle, damit Tests ohne GPU/Modelle laufen.
