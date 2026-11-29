"""KI-Modelle beim ersten Start automatisch herunterladen."""
from __future__ import annotations

import time
from pathlib import Path

from .errors import KicksightError

# Fußball-Modelle aus dem Open-Source-Projekt roboflow/sports
MODEL_URLS: dict[str, str] = {
    "football-player-detection.pt": "https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-pitch-detection.pt": "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
}
MIN_BYTES = 1_000_000


def models_dir() -> Path:
    d = Path.home() / ".kicksight" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_weights(name: str, retries: int = 3, wait_s: float = 5.0) -> Path:
    if name not in MODEL_URLS:
        return Path(name)  # eigener Pfad oder Ultralytics-Standardmodell (lädt selbst)
    target = models_dir() / name
    if target.is_file() and target.stat().st_size >= MIN_BYTES:
        return target
    part = target.with_name(target.name + ".part")
    print(f"Lade KI-Modell {name} herunter (einmalig) …")
    import gdown

    last_error = "Google Drive hat keine gültige Datei geliefert"
    for attempt in range(1, retries + 1):
        try:
            gdown.download(MODEL_URLS[name], str(part), quiet=False)
        except Exception as e:  # Kontingent erschöpft, offline …
            last_error = str(e)
        if part.is_file() and part.stat().st_size >= MIN_BYTES:
            part.replace(target)
            return target
        part.unlink(missing_ok=True)
        if attempt < retries:
            print(f"Download-Versuch {attempt} fehlgeschlagen, neuer Versuch in {wait_s:.0f} s …")
            time.sleep(wait_s)
    raise KicksightError(
        f"Modell {name} konnte nicht geladen werden ({last_error}). Google Drive begrenzt manchmal die "
        f"Downloads – später nochmal versuchen, oder die Datei von Hand herunterladen ({MODEL_URLS[name]}) "
        f"und unter {target} speichern."
    )
