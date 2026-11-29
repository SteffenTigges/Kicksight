"""KI-Modelle beim ersten Start automatisch herunterladen."""
from __future__ import annotations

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


def ensure_weights(name: str) -> Path:
    if name not in MODEL_URLS:
        return Path(name)  # eigener Pfad oder Ultralytics-Standardmodell (lädt selbst)
    target = models_dir() / name
    if target.is_file() and target.stat().st_size >= MIN_BYTES:
        return target
    part = target.with_name(target.name + ".part")
    print(f"Lade KI-Modell {name} herunter (einmalig) …")
    try:
        import gdown

        gdown.download(MODEL_URLS[name], str(part), quiet=False)
    except Exception as e:
        part.unlink(missing_ok=True)
        raise KicksightError(f"Modell {name} konnte nicht geladen werden: {e}") from e
    if not part.is_file() or part.stat().st_size < MIN_BYTES:
        part.unlink(missing_ok=True)
        raise KicksightError(
            f"Modell {name} konnte nicht geladen werden (Google Drive hat keine gültige Datei geliefert). "
            "Später nochmal versuchen."
        )
    part.replace(target)
    return target
