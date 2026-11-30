"""Interaktiver Start (wird von „Kicksight starten.bat“ aufgerufen).

Die Abläufe stehen hier statt in der .bat-Datei: So muss die .bat praktisch nie geändert werden –
Windows mag es nicht, wenn sich eine laufende .bat-Datei durch ein Update verändert.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .cli import main as cli_main


def run() -> int:
    print()
    link = input(" YouTube-Link einfügen (Rechtsklick) und Enter drücken: ").strip().strip('"')
    if not link:
        print(" Kein Link eingegeben.")
        return 1
    print()
    print(" Enter = ganzes Spiel analysieren (empfohlen)")
    print(" T + Enter = nur kurzer Test mit den ersten 2 Minuten")
    wahl = input(" Deine Wahl: ").strip().lower()
    args = ["analyse", link, "--debug"]
    if wahl == "t":
        args += ["--max-seconds", "120"]
    print()
    print(" Analyse läuft. Beim ganzen Spiel dauert das etwa 10–20 Minuten …")
    print(" (Am Ende steht, wie lange es wirklich gedauert hat.)")
    print()
    code = cli_main(args)
    out = Path("output").resolve()
    if out.is_dir() and os.name == "nt":
        os.startfile(out)  # Ergebnis-Ordner öffnen
    return code


if __name__ == "__main__":
    sys.exit(run())
