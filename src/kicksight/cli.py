from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .errors import KicksightError
from .pipeline import run_analysis


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kicksight",
        description="Automatische Videoanalyse von Fußball-Highlights.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyse", help="Video (YouTube-Link oder Datei) analysieren")
    a.add_argument("source", help="YouTube-Link oder Pfad zu einer Videodatei")
    a.add_argument("--out", type=Path, default=Path("output"), help="Ausgabeordner (Standard: output)")
    a.add_argument("--max-seconds", type=float, default=None, help="Nur die ersten N Sekunden analysieren")
    a.add_argument("--weights", default="football-player-detection.pt",
                   help="Erkennungsmodell (Standard: Fußball-Modell, lädt sich automatisch)")
    a.add_argument("--device", default=None, help="z. B. 'cuda:0' oder 'cpu' (Standard: automatisch)")
    a.add_argument("--neu", action="store_true",
                   help="Video komplett neu analysieren, auch wenn es schon eine Analyse gibt")
    a.add_argument("--kein-onedrive", action="store_true",
                   help="Szenen nicht automatisch nach OneDrive kopieren")
    a.add_argument("--debug", action="store_true",
                   help="debug.zip (Standbilder, Log, Daten) zum Zurückschicken erzeugen")
    a.add_argument("--debug-video", action="store_true",
                   help="zusätzlich ein komplettes Kontrollvideo erzeugen (langsam)")
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows-Konsole (cp1252) stürzt sonst bei Emojis in Videotiteln ab
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = _parser().parse_args(argv)
    try:
        result = run_analysis(
            source=args.source,
            out_dir=args.out,
            max_seconds=args.max_seconds,
            weights=args.weights,
            device=args.device,
            debug=args.debug or args.debug_video,
            debug_video=args.debug_video,
            publish_cloud=not args.kein_onedrive,
            force=args.neu,
        )
    except KicksightError as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Abgebrochen.", file=sys.stderr)
        return 1
    print(f"Fertig! Ergebnis liegt in: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
