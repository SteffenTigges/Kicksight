# Kicksight ⚽

Automatische Videoanalyse von Fußball-Highlights. Du gibst einen YouTube-Link oder eine
Videodatei ein und bekommst ein Video zurück, in dem die Spieler in ihren Teamfarben eingekreist
sind und der Ball markiert ist. Läuft komplett kostenlos auf deinem PC mit Nvidia-Grafikkarte.

> **Stand: Stufe 3b (Claude als Analyst).** Taktikkarte, Abwehrketten, Pässe, „bessere Option“,
> Tor-Detektor, PDF-Bericht und QR-Code fürs Handy folgen in den nächsten Stufen
> (siehe `docs/superpowers/specs/2026-11-29-kicksight-design.md`).

## Einmalig einrichten (Windows)

1. **Python 3.12 oder 3.13** installieren: <https://www.python.org/downloads/>. Beim Installieren
   unbedingt **„Add python.exe to PATH“** anhaken.
2. **Git** installieren: <https://git-scm.com/download/win> (einfach immer „Weiter“).
3. **Aktuellen Nvidia-Treiber** installieren (Nvidia App oder nvidia.com).
4. **Deno** installieren (braucht der YouTube-Download): PowerShell öffnen und
   `winget install DenoLand.Deno` eingeben. Danach PowerShell schließen und neu öffnen.
5. **PowerShell** öffnen (Windows-Taste → „PowerShell“) und Folgendes nacheinander eingeben:

```powershell
cd $HOME\Documents
git clone https://github.com/SteffenTigges/Kicksight.git
cd Kicksight
git checkout ccr-9c5be334-xx8l8f
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

Meldet PowerShell beim `Activate.ps1`, dass Skripte deaktiviert sind, einmal das hier eingeben
und danach die Zeile wiederholen:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Prüfen, ob die Grafikkarte erkannt wird (muss `True` ausgeben):

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Benutzen

Jedes Mal eine neue PowerShell öffnen und:

```powershell
cd $HOME\Documents\Kicksight
.venv\Scripts\Activate.ps1
kicksight analyse "https://www.youtube.com/watch?v=..."
```

Zum ersten Ausprobieren lieber nur die ersten 60 Sekunden analysieren:

```powershell
kicksight analyse "https://www.youtube.com/watch?v=..." --max-seconds 60
```

Eine eigene Videodatei geht genauso:

```powershell
kicksight analyse "C:\Users\Du\Videos\Spiel.mp4"
```

Beim allerersten Start lädt das Programm die Fußball-KI-Modelle automatisch herunter (ca. 200 MB,
gespeichert unter `C:\Users\<Name>\.kicksight\models`).

### Kontrollmodus

```powershell
kicksight analyse "https://www.youtube.com/watch?v=..." --max-seconds 60 --debug
```

Erzeugt zusätzlich ein Kontrollvideo (`debug\analyse_debug.mp4`) mit allen erkannten Spielern,
Teamfarben und einer Mini-Taktikkarte unten rechts, sowie eine **`debug.zip`**. Wenn etwas komisch
aussieht: die `debug.zip` an Claude schicken.

## Ergebnis

Alles landet im Ordner `output\<Videoname>\`:

| Datei | Inhalt |
|---|---|
| `szenen\` | **Schlüsselszenen** als Clips (`.mp4`), Standbilder (`.jpg`) und Analysetexte (`.txt`) |
| `analyse.mp4` | Das ganze Video ohne Markierungen |
| `daten\tracks.json` | Rohdaten pro Frame: Spieler, Teams, Positionen in Metern |
| `debug\…`, `debug.zip` | nur mit `--debug` |

Am Ende steht z. B. `Spielfeld erkannt in 78 % der Weitwinkel-Szenen.` – je höher, desto besser
funktionieren später Abstände, Ketten und Formationen.

`analyse.mp4` läuft auf jedem Handy und Tablet. Rüberschicken z. B. per Google Drive/OneDrive,
USB-Kabel oder Telegram. Bei WhatsApp als **Dokument** senden, sonst leidet die Qualität.
(Ein QR-Code zum direkten Download im WLAN kommt in Stufe 5.)

Bei Nahaufnahmen, Jubelszenen und Publikum zeichnet das Programm bewusst nichts ein, weil dort
kaum Spielfeld zu sehen ist.

## Claude Code einrichten (einmalig)

Die fußballerische Bewertung der Szenen übernimmt **Claude** über dein Claude-Pro-Abo.
Dafür muss Claude Code einmal auf dem PC installiert werden:

1. **PowerShell** öffnen und eingeben:
   ```powershell
   irm https://claude.ai/install.ps1 | iex
   ```
2. PowerShell **schließen und neu öffnen**, dann eingeben:
   ```powershell
   claude
   ```
3. Den Anweisungen folgen und mit deinem **Claude-Pro-Konto anmelden**. Danach mit `/exit` beenden.

Fertig – Kicksight findet Claude Code ab jetzt von selbst.

## Schlüsselszenen

Kicksight zerlegt das Video in einzelne Szenen (zusammenhängende Kameraeinstellungen) und gibt die
gefährlichsten an Claude. Claude analysiert sie wie ein Spielanalyst:

- In welcher **Spielphase** sind wir (Spielaufbau, Verteidigung, Konter, Umschalten, Standard)?
- Wie ist der Angriff **entstanden**, welcher **Tortyp** (Konter, Steilpass, Flanke, Rückpass …)?
- In welchem **Moment kippt** die Situation? Druck auf den Ball, Absicherung, offene Räume?
- Was war **gut**, was **schlecht**, welche **taktische Idee** steckt dahinter?

Die bis zu 8 wichtigsten Szenen landen in `szenen\`:

| Datei | Inhalt |
|---|---|
| `00_gesamtanalyse.mp4` | **Alle Szenen hintereinander** in einem Video, mit Titelkarte vor jeder Szene |
| `00_analyse.pdf` | Die ganze Analyse zum Lesen (Übersicht + eine Seite pro Szene) |
| `01_team-dunkel-konter-zum-0-1_01m34s.mp4` | Einzelne Szene: läuft an, Zeitlupe, Freeze mit Markierungen, läuft weiter |
| `….jpg` | Das markierte Standbild der Szene |
| `texte\…` | Analysetexte als Textdateien (bleiben nur am PC) |

Im Spielbild selbst stehen keine Texte: Überschrift und Erklärung stehen im dunklen Balken über und
unter dem Bild. Markierungen mit Hinweis tragen eine kleine Nummer (①, ②, …), die unten erklärt wird.

Pro Video kostet das ca. 10–12 Anfragen von deinem Claude-Pro-Kontingent. Ist es aufgebraucht, läuft
die Analyse trotzdem durch – nur ohne (weitere) Szenen.

## Auf dem Handy ansehen (OneDrive)

Ist OneDrive auf dem PC eingerichtet, kopiert Kicksight die Clips, Standbilder und den PDF-Bericht (keine Textdateien) automatisch nach
**`OneDrive\Kicksight\<Spiel>\`**. Auf dem Handy einfach die **OneDrive-App** öffnen (mit demselben
Microsoft-Konto angemeldet) → Ordner **Kicksight**. Nichts muss verschickt werden.
Abschalten: `--kein-onedrive`.

## Probleme?

- **„Download fehlgeschlagen“** → YouTube ändert oft etwas. `pip install -U "yt-dlp[default]"`
  ausführen und prüfen, ob Deno installiert ist (`deno --version`).
- **Sehr langsam / `cuda` ist `False`** → PyTorch-Zeile aus der Einrichtung noch einmal ausführen
  und den Nvidia-Treiber aktualisieren.
- **Zu wenig Grafikspeicher** → kleineres Modell: `--weights yolo11s.pt`.

## Rechtlicher Hinweis

Das Herunterladen von YouTube-Videos verstößt gegen die YouTube-Nutzungsbedingungen, und
TV-Material (Sky, DAZN …) ist urheberrechtlich geschützt. Nutze die Ergebnisse nur privat und
lade sie nicht öffentlich hoch.

## Für Entwickler

```bash
pip install -e ".[dev]"
pytest -q
```

Die Tests brauchen weder Grafikkarte noch Internet noch Modellgewichte.
