"""Szenen-Clips: normal → Zeitlupe → Freeze mit Markierungen → weiter."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .video import VideoWriter, read_range

PRE_S, SLOW_S, FREEZE_S, FADE_S, POST_S = 3.0, 1.0, 4.0, 0.4, 2.0
CLIP_QUALITY = 5  # kleinere Dateien fürs Handy/OneDrive


def render_clip(video: Path, fps: float, freeze_frame: int,
                annotate_fn: Callable[[np.ndarray], np.ndarray], out_path: Path,
                min_start_s: float = 0.0, frame_fn: Callable[[np.ndarray], np.ndarray] | None = None) -> Path:
    """`annotate_fn` erzeugt das Freeze-Bild, `frame_fn` (optional) rahmt die laufenden Bilder.
    Beide müssen Bilder derselben Größe liefern."""
    frame_fn = frame_fn or (lambda img: img)
    t = freeze_frame / fps
    start = max(0.0, min_start_s, t - PRE_S - SLOW_S)
    k = int(round((t - start) * fps))  # Index des Freeze-Bilds im gelesenen Abschnitt
    slow_from = max(0, k - int(round(SLOW_S * fps)))
    n_post = int(round(POST_S * fps))
    n_freeze, n_fade = int(round(FREEZE_S * fps)), max(1, int(round(FADE_S * fps)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full = None
    wr = None
    try:
        last = None
        # Bilder werden einzeln durchgereicht statt alle im Speicher gehalten (1080p: ~6 MB pro Bild)
        for j, f in enumerate(read_range(video, start, t + POST_S + 1.0 / fps)):
            last = f
            if j > k + n_post:
                break
            if j == k:
                full = annotate_fn(f)
                wr = wr or VideoWriter(out_path, fps, (full.shape[1], full.shape[0]), quality=CLIP_QUALITY)
                _freeze(wr, full, frame_fn(f), n_freeze, n_fade)
                continue
            g = frame_fn(f)
            wr = wr or VideoWriter(out_path, fps, (g.shape[1], g.shape[0]), quality=CLIP_QUALITY)
            wr.write(g)
            if slow_from <= j < k:  # Zeitlupe: jedes Bild doppelt
                wr.write(g)
        if full is None:  # Video endet vor dem Freeze-Bild → letztes Bild einfrieren
            if last is None:
                raise ValueError("Szene liegt außerhalb des Videos")
            full = annotate_fn(last)
            wr = wr or VideoWriter(out_path, fps, (full.shape[1], full.shape[0]), quality=CLIP_QUALITY)
            _freeze(wr, full, frame_fn(last), n_freeze, n_fade)
    finally:
        if wr is not None:
            wr.close()
    # imencode + write_bytes statt imwrite: funktioniert unter Windows auch mit Umlauten im Pfad
    out_path.with_suffix(".jpg").write_bytes(cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return out_path


def _freeze(wr, full, plain, n_freeze, n_fade):
    for j in range(n_freeze):
        a = min(1.0, (j + 1) / n_fade)
        wr.write(full if a >= 1 else cv2.addWeighted(full, a, plain, 1 - a, 0))


def combine_clips(clips: list[tuple[Path, np.ndarray]], out_path: Path, fps: float,
                  intro: np.ndarray | None = None, card_s: float = 2.5) -> Path:
    """Gesamtvideo: optionale Intro-Tafel, dann je Szene Titelkarte + Clip."""
    from .video import read_frames

    h, w = clips[0][1].shape[:2]
    size = (w + w % 2, h + h % 2)  # VideoWriter rundet auf gerade Maße – Clips kommen so zurück

    def fit(img):
        if (img.shape[1], img.shape[0]) == size:
            return img
        out = np.zeros((size[1], size[0], 3), np.uint8)
        hh, ww = min(img.shape[0], size[1]), min(img.shape[1], size[0])
        out[:hh, :ww] = img[:hh, :ww]
        return out

    with VideoWriter(out_path, fps, size, quality=CLIP_QUALITY) as wr:
        if intro is not None:
            intro = fit(intro)
            for _ in range(int(round(3.0 * fps))):
                wr.write(intro)
        for clip, card in clips:
            card = fit(card)
            for _ in range(int(round(card_s * fps))):
                wr.write(card)
            for _, f in read_frames(clip):
                wr.write(fit(f))
    return out_path
