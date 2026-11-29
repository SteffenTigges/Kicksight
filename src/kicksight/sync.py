"""Ergebnisse automatisch in OneDrive ablegen – dann sind sie ohne Verschicken auf dem Handy."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


PUBLISHED = (".mp4", ".jpg", ".pdf")  # Textdateien bleiben nur am PC


def cloud_root() -> Path | None:
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        p = os.environ.get(var)
        if p and Path(p).is_dir():
            return Path(p)
    p = Path.home() / "OneDrive"
    return p if p.is_dir() else None


def publish(result_dir: Path, root: Path | None = None) -> Path | None:
    """Kopiert Clips, Standbilder und den PDF-Bericht nach OneDrive\\Kicksight\\<Spiel>\\ (keine .txt)."""
    root = root or cloud_root()
    src = result_dir / "szenen"
    if root is None or not src.is_dir():
        return None
    dest = root / "Kicksight" / result_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.iterdir():  # Szenen eines früheren Laufs ersetzen
        if old.is_file() and old.suffix.lower() in (".mp4", ".jpg", ".txt", ".pdf"):
            old.unlink()
    for f in src.iterdir():
        if f.is_file() and f.suffix.lower() in PUBLISHED:
            shutil.copy2(f, dest / f.name)
    return dest
