"""Claude als Spielanalyst: bewertet ein Analyse-Paket und liefert Texte + Zeichenbefehle als JSON."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

FARBEN = ["team", "rot", "gelb", "weiss"]

SCHEMA = {
    "type": "object",
    "properties": {
        "bilder": {
            "type": "array",
            "description": "Schritt 1: pro Bild Ballbesitz und Geschehen festhalten, BEVOR bewertet wird",
            "items": {
                "type": "object",
                "properties": {
                    "bild": {"type": "integer"},
                    "ballbesitz": {"type": "string"},
                    "geschehen": {"type": "string", "maxLength": 200},
                },
                "required": ["bild", "ballbesitz", "geschehen"],
            },
        },
        "ballbesitzwechsel": {"type": "string"},
        "relevant": {"type": "boolean"},
        "wichtigkeit": {"type": "integer", "minimum": 1, "maximum": 5},
        "titel": {"type": "string"},
        "phase": {"type": "string", "enum": [
            "Spielaufbau", "Organisierte Verteidigung", "Umschalten nach Ballverlust",
            "Umschalten nach Ballgewinn (Konter)", "Standardsituation", "Torabschluss/Strafraumszene", "unklar"]},
        "tortyp": {"type": "string", "enum": [
            "Konter", "Steilpass in die Tiefe", "Flanke", "Rückpass in den Rückraum", "Standard",
            "Ballgewinn im Pressing", "Fernschuss", "Abpraller/zweiter Ball", "Einzelaktion/Dribbling",
            "kein Torabschluss", "unklar"]},
        "team_im_fokus": {"type": "string"},
        "freeze_bild": {"type": "integer", "minimum": 1, "maximum": 8},
        "bildtext": {"type": "string", "maxLength": 110},
        "entstehung": {"type": "string"},
        "kipp_moment": {"type": "string"},
        "gut": {"type": "string"},
        "schlecht": {"type": "string"},
        "taktische_idee": {"type": "string"},
        "markierungen": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "typ": {"type": "string", "enum": ["kreis", "pfeil", "laufweg", "ballweg", "kette", "zone", "abstand"]},
                    "spieler": {"type": "array", "items": {"type": "integer"}},
                    "von": {"type": "integer"},
                    "nach": {"type": "integer"},
                    "art": {"type": "string", "enum": ["pass", "lauf"]},
                    "zeitraum": {"type": "string", "enum": ["davor", "danach"]},
                    "farbe": {"type": "string", "enum": FARBEN},
                    "beschriftung": {"type": "string", "maxLength": 30},
                },
                "required": ["typ"],
            },
        },
        "selbstcheck": {"type": "string", "description": "Passen Titel, Texte und Markierungen zu Ballbesitz und Phase im freeze_bild?"},
    },
    "required": ["bilder", "ballbesitzwechsel", "selbstcheck", "relevant", "wichtigkeit", "titel", "phase", "tortyp", "team_im_fokus", "freeze_bild",
                 "bildtext", "entstehung", "kipp_moment", "gut", "schlecht", "taktische_idee", "markierungen"],
}

PROMPT = """Du bist Spielanalyst im Trainerteam einer Bundesligamannschaft. Du analysierst eine Szene aus einer
TV-Zusammenfassung (Highlights) für die Spielvorbereitung. Beide Teams werden neutral betrachtet.

## Material
Lies zuerst `daten.json`, dann alle Bilder `bild1.jpg` … (in zeitlicher Reihenfolge, gleiche Kameraeinstellung).
- Der Ball ist mit einem weißen Ring und einem „B“ markiert (falls erkannt).
- Über jedem erkannten Spieler steht eine Nummer im Kreis (Kreisfarbe = Trikotfarbe des Teams, gelb = Schiedsrichter).
  Die Nummern sind interne Nummern für diese Szene, KEINE Rückennummern.
- `daten.json` enthält pro Bild die Positionen in Metern: Spielfeld 105 × 68 m, x = 0 ist das Tor links aus Sicht
  der Hauptkamera, y = 0 die Seitenlinie oben im Bild. Dazu Spielrichtung und geschätzter Ballbesitz
  (automatisch geschätzt, kann falsch sein – im Zweifel gilt, was du im Bild siehst).
- Nicht jeder Spieler wird erkannt; Spieler außerhalb des Bildes fehlen.

## Vorgehen (Analysten-Checkliste) – in dieser Reihenfolge
0. Fülle ZUERST `bilder`: für jedes Bild, wer den Ball hat („Team Rot“, „Team Dunkel“, „unklar“) und in
   einem Satz, was passiert. Notiere in `ballbesitzwechsel`, ob und wann der Ball das Team wechselt.
   Alle weiteren Aussagen müssen dazu passen.
1. Was zeigt die Szene? Prüfe zuerst, ob sie taktisch auswertbar ist. NICHT relevant (relevant = false):
   Jubel, Nahaufnahmen, Zuschauer, Wiederholung aus anderer Perspektive ohne neue Information, Anstoß nach Tor,
   Szenen, in denen zu wenig vom Spielgeschehen zu sehen ist.
2. Spielphase bestimmen: Spielaufbau, organisierte Verteidigung, Umschalten nach Ballverlust,
   Umschalten nach Ballgewinn (Konter), Standardsituation, Torabschluss/Strafraumszene.
3. Bei Torszenen/Chancen: Wo begann der Angriff? Welcher Tortyp (Konter, Steilpass in die Tiefe, Flanke,
   Rückpass in den Rückraum, Standard, Ballgewinn im Pressing, Fernschuss, Abpraller, Einzelaktion)?
4. Den Moment finden, in dem die Situation kippt (der Angreifer einen klaren Vorteil bekommt) → `freeze_bild`.
   Dort prüfen: Druck auf den Ball? Absicherung hinter dem pressenden Spieler? Sind die gefährlichen Räume
   und Passwege (Zentrum, Rückraum, Raum hinter der Kette) besetzt? Sind die Ketten geordnet?
5. Spieler ohne Ball: Welcher Laufweg wurde nicht verfolgt? Wer war frei?
6. Auch Positives benennen (gutes Pressing, gelungene Kombination, gute Absicherung).
7. Aufbauszenen sind genauso wichtig wie Torszenen: Beschreibe die Aufbaustruktur (tiefste Linie,
   Sechser, Breite, letzte Linie, Restverteidigung) und zeige sie mit `kette`-Markierungen je Linie.
8. Miss das, was in DIESER Szene entscheidend ist (siehe Taktik-Wissen „Was messen?“) – z. B. beim Tor
   den Abstand zwischen Schütze und seinem Gegenspieler, nicht automatisch die Abwehrkette.
Kompaktheit und Kettenabstände nur bewerten, wenn das verteidigende Team wirklich organisiert steht –
nicht während eines Konters, Gegentors oder Gewühls im Strafraum.

## Regeln
- Die Nummern sind im fertigen Video NICHT sichtbar. Verwende sie NUR in `markierungen`. In allen Texten
  (`titel`, `bildtext`, `entstehung`, …) Spieler über Rolle/Position beschreiben: „der Ballführer“,
  „der rechte Innenverteidiger“, „der einlaufende Stürmer“, „die beiden Absicherer“.
- Bewerte nur, was im Material sichtbar ist. Formuliere vorsichtig („in dieser Szene“, „wirkt“), keine
  erfundenen Spielernamen, keine Rückennummern. Teams heißen „Team <Farbe>“ (z. B. „Team Rot“).
- Schreibe für einen interessierten Fan: klar, konkret, Fachbegriffe kurz erklärt.
- `titel`: GROSSBUCHSTABEN, max. 45 Zeichen, z. B. „TEAM ROT – KONTER NACH BALLGEWINN“.
- `bildtext`: ein Satz, max. 110 Zeichen, steht unten im Standbild und erklärt die Markierungen.
- `entstehung`, `kipp_moment`, `gut`, `schlecht`, `taktische_idee`: je 1–3 Sätze (leer lassen, wenn nichts zu sagen).
- `wichtigkeit`: 5 = Tor/entscheidend, 4 = Großchance oder klares taktisches Muster, 1 = kaum aussagekräftig.
- `markierungen` (für `freeze_bild`, nur Nummern, die in diesem Bild zu sehen sind, sparsam – 2 bis 6 Stück):
  - `kreis`: `spieler` [Nummern], `farbe` – hebt Schlüsselspieler hervor (z. B. freier Spieler rot).
  - `pfeil`: `von`, `nach` (Nummern), `art` "pass" (Ballweg) oder "lauf" (Laufweg zu einem Mitspieler/Gegner).
  - `laufweg`: `spieler` [eine Nummer], `zeitraum` "davor" (Weg der letzten 2 s) oder "danach" (Lauf der
    nächsten 2 s, z. B. in die Tiefe) – exakt aus den Daten gezeichnet.
  - `ballweg`: `zeitraum` "danach" (wohin der Ball in den nächsten 2 s geht) oder "davor" – exakt aus den
    Daten gezeichnet. Bevorzugt statt geratener Pass-Pfeile.
  - `kette`: `spieler` [Nummern einer Kette] – verbindet sie mit einer Linie (z. B. Abwehrkette).
  - `zone`: `spieler` [3+ Nummern], `farbe` – schattiert den Raum zwischen ihnen (z. B. Lücke rot).
  - `abstand`: `spieler` [2 Nummern] – Linie mit Abstand in Metern.
  - optional `beschriftung` (max. 30 Zeichen), z. B. „frei!“, „zu spät“.
- `selbstcheck`: Prüfe am Ende ehrlich: Hat im `freeze_bild` wirklich das Team den Ball, das du
  beschreibst? Passen Phase, Titel, Bildtext und Markierungen dazu (Konsistenzregeln im Taktik-Wissen)?
  Wenn nicht: korrigiere die Felder, bevor du antwortest, und notiere hier, was du geprüft hast.
Wenn `relevant` false ist: kurze Begründung in `entstehung`, `markierungen` leer.
Antworte ausschließlich im vorgegebenen JSON-Format.
"""


class QuotaError(Exception):
    """Claude-Kontingent erschöpft oder nicht angemeldet – keine weiteren Aufrufe."""


class AnalysisFailed(Exception):
    """Diese eine Analyse hat nicht geklappt (Grund in der Meldung)."""


QUOTA_PHRASES = ("usage limit", "rate limit", "limit reached", "hit your", "-hour limit", "weekly limit",
                 "/login", "not logged in", "please log in",
                 "invalid api key", "authentication", "credit balance", "quota")


def find_claude() -> str | None:
    """Claude Code finden – auch wenn der Installer den PATH (noch) nicht gesetzt hat."""
    found = shutil.which("claude")
    if found:
        return found
    home = Path.home()
    candidates = [home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude",
                  home / ".claude" / "local" / "claude.exe", home / ".claude" / "local" / "claude"]
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "npm" / "claude.cmd")
    return next((str(c) for c in candidates if c.is_file()), None)


WISSEN = (Path(__file__).parent / "wissen" / "taktik.md").read_text(encoding="utf-8")


def build_prompt(pkg_dir: Path) -> str:
    images = sorted((p.name for p in Path(pkg_dir).glob("bild*.jpg")), key=lambda n: int(n[4:-4]))
    return (PROMPT + "\n\n" + WISSEN +
            f"\n\nVorhandene Bilder (in dieser Reihenfolge): {', '.join(images)}\n")


def _run(cmd: list[str], prompt: str, cwd: Path, timeout: int) -> tuple[int, str, str]:
    p = subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace")
    try:
        out, err = p.communicate(prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":  # ganzen Prozessbaum beenden (claude.cmd startet node als Kindprozess)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            p.kill()
        try:
            p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        raise AnalysisFailed(f"Claude hat nicht innerhalb von {timeout} s geantwortet")
    return p.returncode, out or "", err or ""


def analyse(pkg_dir: Path, claude_bin: str, timeout: int = 300) -> dict:
    """Gibt die Analyse zurück. Wirft QuotaError (alles stoppen) oder AnalysisFailed (nur diese Szene)."""
    cmd = [claude_bin, "-p", "--output-format", "json", "--tools", "Read", "--allowedTools", "Read",
           "--json-schema", json.dumps(SCHEMA)]  # ASCII-JSON: sicher auch über claude.cmd/cmd.exe
    try:
        code, stdout, stderr = _run(cmd, build_prompt(pkg_dir), Path(pkg_dir), timeout)
    except OSError as e:
        raise AnalysisFailed(f"Claude Code konnte nicht gestartet werden: {e}") from e
    try:
        out = json.loads(stdout)
    except json.JSONDecodeError:
        raise AnalysisFailed(f"Unerwartete Ausgabe von Claude Code (Exit-Code {code}): "
                             f"{(stderr or stdout).strip()[:300]}")
    if out.get("is_error"):
        msg = str(out.get("result", "")) or str(out.get("subtype", ""))
        if any(ph in msg.lower() for ph in QUOTA_PHRASES):
            raise QuotaError(msg[:300])
        raise AnalysisFailed(f"Claude meldet einen Fehler: {msg[:300]}")
    result = out.get("structured_output")
    if not isinstance(result, dict) or "relevant" not in result:
        raise AnalysisFailed("Claude hat keine strukturierte Antwort geliefert")
    return result
