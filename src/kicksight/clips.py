"""Szenen-Clips: normal → Zeitlupe → Freeze mit Markierungen → weiter."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .video import VideoWriter, read_range

PRE_S, SLOW_S, FREEZE_S, FADE_S, POST_S = 3.0, 1.0, 4.0, 0.4, 2.0
CLIP_QUALITY = 5  # kleinere Dateien fürs Handy/OneDrive


def render_clip(video: Path, fps: float, size: tuple[int, int], freeze_frame: int,
                annotate_fn: Callable[[np.ndarray], np.ndarray], out_path: Path,
                min_start_s: float = 0.0) -> Path:
    t = freeze_frame / fps
    start = max(0.0, min_start_s, t - PRE_S - SLOW_S)
    k = int(round((t - start) * fps))  # Index des Freeze-Bilds im gelesenen Abschnitt
    slow_from = max(0, k - int(round(SLOW_S * fps)))
    n_post = int(round(POST_S * fps))
    n_freeze, n_fade = int(round(FREEZE_S * fps)), max(1, int(round(FADE_S * fps)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full = None
    # Bilder werden einzeln durchgereicht statt alle im Speicher gehalten (1080p: ~6 MB pro Bild)
    with VideoWriter(out_path, fps, size, quality=CLIP_QUALITY) as wr:
        last = None
        for j, f in enumerate(read_range(video, start, t + POST_S + 1.0 / fps)):
            last = f
            if j < slow_from:
                wr.write(f)
            elif j < k:  # Zeitlupe: jedes Bild doppelt
                wr.write(f)
                wr.write(f)
            elif j == k:
                full = _freeze(wr, f, annotate_fn, n_freeze, n_fade)
            elif j <= k + n_post:
                wr.write(f)
            else:
                break
        if full is None:  # Video endet vor dem Freeze-Bild → letztes Bild einfrieren
            if last is None:
                raise ValueError("Szene liegt außerhalb des Videos")
            full = _freeze(wr, last, annotate_fn, n_freeze, n_fade)
    # imencode + write_bytes statt imwrite: funktioniert unter Windows auch mit Umlauten im Pfad
    out_path.with_suffix(".jpg").write_bytes(cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return out_path


def _freeze(wr, img, annotate_fn, n_freeze, n_fade):
    full = annotate_fn(img)
    for j in range(n_freeze):
        a = min(1.0, (j + 1) / n_fade)
        wr.write(full if a >= 1 else cv2.addWeighted(full, a, img, 1 - a, 0))
    return full
