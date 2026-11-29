# Kicksight – Spielanalyse wie ein Co-Trainer (Design v2)

Ersetzt die Feature-Liste und Stufen von `2026-11-29-kicksight-design.md`. Stufe 1 (Fundament)
aus dem alten Design ist gebaut und wird weiterverwendet.

## Warum

Der Nutzer (Fußballfan, privat, kein Budget) will aus frei verfügbaren Highlightvideos so viel
taktisches Verständnis ziehen wie ein Co-Trainer einer Bundesligamannschaft bei der
Spielvorbereitung: **Wie spielen beide Mannschaften grundsätzlich, wo sind ihre Stärken und
Fehler, welche Situationen haben das Spiel entschieden?** Volle Spiele sind nicht verfügbar,
also müssen Highlights reichen. Hauptquelle: längere Zusammenfassungen wie die
12-Minuten-Sportschau (mit Kommentar), daneben Sky/DAZN-Highlights.

## Rückmeldung zum ersten Test (Stufe 1)

- Läuft auf dem PC des Nutzers (Windows, Python 3.13, RTX 3060).
- Ellipsen „zittern“ → Positionen glätten.
- Zahlen unter den Spielern (Track-IDs) sind unverständlich → entfernen.
- Dauerhaft eingekreiste Spieler sind unerwünscht → **Markierungen nur in Schlüsselszenen.**

## Ziele

1. **Beide Teams gleichwertig, neutral** analysieren (keine „unser Team / Gegner“-Perspektive),
   aber mit einem Matchplan-Fazit pro Team („Wenn du gegen diese Mannschaft spielst …“).
2. **Alles herausziehen**, nicht nur Tore/Chancen: Spielaufbau, Verhalten gegen den Ball
   (Pressing, Kompaktheit, Abwehrhöhe), Umschalten (Konter, Gegenpressing), Standards, Fehler.
3. **Jede Aussage im Bericht mit 1–3 Belegszenen** (Standbild mit Markierungen + Clip).
4. Vollautomatisch: Link rein → Ergebnisordner raus.

## Nicht-Ziele (jetzt)

- Mehrere Videos desselben Teams zusammenführen (später, Stufe 7).
- Editor zum Korrigieren (später).
- Spieler-Einzelbewertung mit Noten.
- Echtzeit.

## Anti-Ziele (wäre ein Fehlschlag, auch wenn es technisch läuft)

- Video, in dem ständig alle Spieler markiert sind und alles zittert.
- Bericht mit Allgemeinplätzen („Team A war bemüht“), ohne Beleg aus dem Video.
- Behauptungen mit falscher Sicherheit: Was aus Highlights nicht sicher ableitbar ist, wird als
  Tendenz formuliert („in den gezeigten Szenen …“, mit Anzahl der Szenen).
- Kryptische Zahlen/Begriffe ohne Erklärung.

## Rahmenbedingungen

- Läuft lokal: Windows, Python 3.13, RTX 3060 (12 GB angenommen; muss mit 8 GB-Variante laufen,
  dann kleinere Modelle). Rechenzeit darf lang sein (12-min-Video in < 60 min ist ok).
- 0 € laufende Kosten. Der Nutzer hat Claude Pro (enthält Claude Code).
- Nutzer programmiert nicht: ein Befehl, deutsche Meldungen, README-Anleitung.
- Material ist urheberrechtlich geschützt → Ergebnisse nur privat (Hinweis bleibt).

## Ergebnis (Ordner `output/<Videoname>/`)

| Datei | Inhalt |
|---|---|
| `bericht.pdf` | Hauptergebnis, siehe unten |
| `bericht.html` | Gleicher Bericht als Webseite (für Handy, Bilder zoombar) |
| `szenen/NN_<typ>.mp4` | Belegclips: Szene läuft, wird langsamer, Freeze 3–4 s mit Markierungen, läuft weiter |
| `analyse.mp4` | Ganzes Video, **ohne** Dauer-Overlays; nur die Belegszenen bekommen den Freeze mit Markierungen |
| `daten/` | `tracks.json`, `transcript.json`, `scenes.json`, `stats.json` (Grundlage, später Editor) |

Danach: lokaler Mini-Webserver + QR-Code im Terminal → Download aufs Handy im selben WLAN.

### Aufbau `bericht.pdf`

1. **Deckblatt**: Teams, Ergebnis, Datum (aus Kommentar/Anzeigetafel), Hinweis auf die Datengrundlage
   („12 min Highlights, 41 Szenen, davon 29 auswertbar“).
2. **Das Spiel in 5 Sätzen** (Taktik-Fazit).
3. **Zeitleiste**: Spielphasen über die gezeigten Szenen (Aufbau, Pressing, Konter, Standard,
   Torchance), farbig nach Team, Tore markiert.
4. **Pro Team** (gleiche Struktur, nebeneinander vergleichbar):
   - Grundformation mit/gegen Ball (Aufstellungsgrafik, geschätzt, mit Unsicherheitshinweis)
   - Spielaufbau, Pressing/Verhalten gegen den Ball, Umschalten, Standards
   - Kennzahlen mit Erklärung: Ø Abwehrhöhe, Ø Kompaktheit (Abstand Abwehr–Angriff, Kettenbreite),
     Lücken-Momente, Angriffsseiten in %
   - Angriffszonen-Karte (links/Mitte/rechts, Schussorte)
   - Stärken / Schwächen, jeweils mit Belegszene (Standbild + Minute + Clipname)
   - **Matchplan-Fazit**: 3–5 konkrete Tipps „Wenn du gegen diese Mannschaft spielst …“
5. **Schlüsselszenen-Steckbriefe**: je Seite Minute, Spielstand, Szenentyp, 2–4 Standbilder
   (Tor-Rekonstruktion bei Toren mit Radar daneben), Text „Gut / Schlecht / Taktische Idee“,
   Lexikon-Kasten für Fachbegriffe.
6. **Taktik-Lexikon** aller verwendeten Begriffe.

## Markierungen (Telestration) – nur in Belegszenen

Vom Nutzer bestätigt. Freeze-Frame mit Überschrift oben (z. B. „TEAM BLAU – kompakt gegen den Ball“).
Szenentypen und was eingezeichnet wird:

| Szenentyp | Markierungen |
|---|---|
| Kompakter Block | Kreise nur unter beteiligten Spielern eines Teams, Linien entlang Abwehr- und Mittelfeldkette, Abstände in Metern, Fläche zwischen den Ketten schattiert |
| Lücke zwischen/in Ketten | wie oben, Lücke rot schattiert, Pfeil auf freien Gegenspieler im Loch, Abstand in m |
| Pressing | Pfeile von anlaufenden Spielern zum Ballführenden, ggf. zugestellte Passwege durchgestrichen |
| Konter / Umschalten | Laufwege der letzten 2–3 s als Pfeile, Ballweg als Linie |
| Spielaufbau | Passfolge als nummerierte Pfeile, Aufbauform (z. B. Dreierkette) eingezeichnet |
| Bessere Option | tatsächlicher Pass durchgezogen, freier Mitspieler gestrichelt (kein Gegner < 2 m an der Passlinie) |
| Tor / Großchance | Tor-Rekonstruktion: 4–6 Standbilder, entscheidende Fehler/Laufwege markiert |
| Standard | Zuordnung im Strafraum (Mann/Raum), freier Spieler markiert |

Regeln: keine Track-IDs; Kreise und Linien geglättet (zeitlich gefiltert); nur Weitwinkel-Szenen
mit erfolgreicher Spielfeld-Kalibrierung bekommen Meterangaben.

## Ansätze (betrachtet)

**Spielfeld-Koordinaten in Metern** (Grundlage für Abstände, Formation, Zonen):
- A) Vortrainiertes Spielfeld-Keypoint-Modell (32 Punkte) aus dem Open-Source-Projekt roboflow/sports
  + Homographie. **Gewählt (meine Wahl):** robust bei TV-Bildern, frei verfügbar.
- B) Klassische Linienerkennung: kostenlos, aber bei Zoom/Schatten fragil.
- C) Ohne Meter, nur Pixel: unbrauchbar wegen Perspektive.

**Spieler-/Ballerkennung:** Fußball-spezifisches YOLO-Modell aus roboflow/sports (Klassen Spieler,
Torwart, Schiri, Ball) statt COCO-Modell, Fallback COCO. Grund: Ball und Schiri werden viel besser
erkannt. (Meine Wahl.)

**Kommentar → Text:** faster-whisper lokal auf der GPU, deutsches Modell (`large-v3-turbo`, bei
8 GB `medium`). (Meine Wahl, einzige kostenlose Option in guter Qualität.)

**Wer schreibt die Analyse-Texte** (Fazit, Steckbriefe, Matchplan):
- A) Lokales Modell über Ollama (z. B. Qwen2.5 7B): vollautomatisch, 0 €, aber schwaches Deutsch
  und flache Taktik-Aussagen.
- B) **Claude Code auf dem PC des Nutzers** im Hintergrundmodus (`claude -p`), mit den berechneten
  Fakten + Standbildern als Eingabe. Viel bessere Texte, nutzt das vorhandene Claude-Pro-Kontingent,
  0 € extra. Braucht einmalig Claude Code installiert + angemeldet.
- C) Gemini-API Gratis-Kontingent: gut, aber Google-Konto/API-Key und Daten gehen an Google.
- **Gewählt (meine Wahl): B als Standard, A als automatischer Fallback** wenn Claude Code fehlt
  oder das Kontingent erschöpft ist. Option `--texte claude|lokal|aus`.
  In allen Fällen gilt: Das Modell formuliert nur, die Fakten (Zahlen, Minuten, Szenen) kommen aus
  der Berechnung; jede Aussage muss eine Szenen-ID referenzieren, sonst wird sie verworfen.

**PDF:** Bericht als HTML-Vorlage, mit headless Chromium (Playwright) zu PDF gedruckt. Grund:
schönes Layout, dieselbe HTML-Datei ist die Handy-Version. (Meine Wahl; reportlab wäre Fallback.)

## Verarbeitungsschritte (Pipeline)

1. Eingabe & Video (Stufe 1, vorhanden).
2. Szenen/Schnitte, Weitwinkel-Check (vorhanden). Zusätzlich: Wiederholungen/Zeitlupen erkennen
   (Sportschau-Einblendung/Wipe, Frame-Ähnlichkeit zu vorherigem Material) und als Duplikat markieren.
3. Erkennung + Tracking (vorhanden, Modell tauschen), **Glättung** der Positionen pro Track.
4. Teams (vorhanden), Torhüter/Schiri über Modellklassen.
5. **Spielfeld-Kalibrierung** pro Frame → Positionen in Metern (105×68 m), Spielrichtung je Halbzeit
   aus Torwart-Positionen.
6. **Kommentar-Transkript** mit Zeitstempeln; **Anzeigetafel-OCR** (Spielstand, Minute; EasyOCR).
   Teamnamen aus Anzeigetafel/Kommentar, sonst „Team Hell / Team Dunkel“ nach Trikotfarbe.
7. **Ballbesitz & Ereignisse**: Ballbesitz = nächster Spieler am Ball über mehrere Frames; Pässe =
   Besitzwechsel im Team; Ballverluste; Schüsse (Ball schnell Richtung Tor, Kommentar-Stichworte).
8. **Taktik-Kennzahlen** pro Frame und Team: Abwehrhöhe, Kettenabstände, Breite, Länge,
   Lücken > 15 m, Pressing-Intensität (Gegner < 5 m am Ballführenden), Formation (Clustering der
   Durchschnittspositionen in Linien).
9. **Spielphasen-Erkennung** pro Szene (Regeln aus Ballbesitz, Ballposition, Kennzahlen,
   Geschwindigkeit des Raumgewinns, Kommentar).
10. **Belegszenen auswählen**: pro Kategorie und Team die aussagekräftigsten Momente
    (Extremwerte, Tore/Chancen, wiederkehrende Muster), max. ~20 Szenen.
11. **Markierungen rendern** (Freeze-Clips, Standbilder, Radar).
12. **Texte** (Claude Code / lokal), **Bericht** (HTML → PDF), **QR-Code-Server**.

## Stufen (je ein eigener Implementierungsplan)

2. **Ruhe & Spielfeld**: Glättung, IDs weg, Dauer-Overlays aus, Fußball-Modell, Kalibrierung in Metern, Radar.
3. **Verstehen**: Transkript, Anzeigetafel-OCR, Ballbesitz/Ereignisse, Kennzahlen, Formation, Spielphasen.
4. **Schlüsselszenen**: Auswahl, Telestration aller Szenentypen, Clips, Tor-Rekonstruktion.
5. **Bericht & Teilen**: Statistik-Grafiken, Texte (Claude/lokal), HTML/PDF, QR-Code.
6. Mehrere Videos zusammenführen, später Editor.

Jede Stufe endet mit einem Lauf auf einem echten Video beim Nutzer und seiner Rückmeldung.

**Umgeplant nach Test von Stufe 2 (Nutzer-Wunsch: schnell sichtbare Ergebnisse):** Als Nächstes kommt
**Stufe 3a „Erste Schlüsselszenen“**: Ballbesitz, Spielrichtung, Ketten-Kennzahlen, Szenenauswahl und
Telestration für die Typen „Kompakter Block“ und „Lücke zwischen/in Ketten“ als Einzelclips. Der Rest von
Stufe 3 (Kommentar, Anzeigetafel, Phasen, Formation) und Stufe 4 (übrige Szenentypen, Freezes in
`analyse.mp4`) folgt danach.

## Entscheidungen nach Builder-Check

- **Planungsumfang (meine Entscheidung):** Detailplan immer nur für die nächste Stufe (jetzt Stufe 2).
  Die späteren Stufen bleiben grob, weil die Rückmeldung des Nutzers nach jedem echten Lauf sie
  noch verändern kann.
- **Szenenzahl (meine Entscheidung):** „~20 Szenen“ ist ein Richtwert, keine harte Grenze. Eine
  Szene darf mehrere Aussagen belegen. Höchstens 30 gerenderte Belegszenen, damit die Rechenzeit
  im Rahmen bleibt. Aussagen ohne Beleg fallen weg.
- **Arbeiten mit echten Videos:** In der Cloud-Umgebung gibt es keine GPU und keinen YouTube-Zugang.
  Bevorzugt: Der Nutzer gibt den Kicksight-Ordner per Remote Control frei, dann laufen Tuning und
  Tests direkt auf seiner RTX 3060. Fallback: Jede Analyse schreibt `debug/` (Standbilder mit allen
  Rohdaten eingezeichnet, Log, gekürzte JSONs) und `debug.zip`, das der Nutzer zurückschickt.

## Dem Builder überlassen

Schwellwerte (außer den hier genannten), Glättungsverfahren, genaue Regeln der Phasenerkennung,
Layout-Details des Berichts im beschriebenen Aufbau, Wahl der Ollama-Modellgröße, Dateiformate in `daten/`.

## Neuausrichtung nach Test von Stufe 3a (vom Nutzer bestätigt)

**Befund:** Die regelbasierten Szenen („kompakt“, „Lücke“) waren fußballerisch sinnlos (z. B. „Bayern kompakt“
während des Gegentors). Ursache: Messung ohne Kenntnis der Spielphase. Highlights bestehen fast nur aus
Torszenen/Chancen; organisierte Blockphasen kommen kaum vor.

**Recherche (Analysten-Praxis):** Erst Spielphase bestimmen (eigener Ballbesitz, organisierte Verteidigung,
Umschalten nach Ballverlust, Umschalten nach Ballgewinn, Standards). Torszenen analysieren: Wo begann der
Angriff? Tortyp (Konter, Steilpass, Flanke, Rückpass in den Rückraum, Standard, Pressing-Ballgewinn,
Fernschuss, Abpraller)? In welchem Moment kippt die Situation (Druck auf den Ball, Absicherung, Balance/
gefährliche Räume)? Spieler ohne Ball (Laufwege)? Wenige, gut erklärte Szenen statt vieler.

**Neue Arbeitsteilung:**
- Das Tool erkennt weiter Spieler, Teams, Ball, Spielfeld (Meter) und zerlegt das Video in **Sequenzen**
  (zusammenhängende Weitwinkel-Einstellungen).
- Pro Sequenz entsteht ein **Analyse-Paket**: 4–6 Standbilder mit kleinen Spielernummern, Positionsdaten,
  Spielrichtung, Ballbesitz-Schätzung.
- **Claude (Claude Code auf dem PC des Nutzers, `claude -p`, Pro-Kontingent)** analysiert jedes Paket nach
  der Analysten-Checkliste und antwortet mit festem JSON: relevant ja/nein, Phase, Tortyp, Team im Fokus,
  Freeze-Bild, Wichtigkeit, Texte (Entstehung, Kipp-Moment, gut, schlecht, taktische Idee, kurzer Bildtext)
  und **Zeichenbefehle** aus festem Vokabular (Kreis, Pfeil Pass/Lauf, Laufweg, Kette, Zone, Abstand).
- Das Tool zeichnet die Befehle exakt (Positionen aus den Daten) und schneidet die Clips; Nummern sind im
  Endergebnis nicht sichtbar. Höchstens 8 Szenen, nach Wichtigkeit.
- Ohne Claude Code (nicht installiert/Kontingent leer): Hinweis, keine Szenen, Rest der Analyse bleibt.
- Die Kompaktheits-/Lücken-Regeln entfallen als Szenenquelle.
