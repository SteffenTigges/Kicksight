"""Szenen-Clips: normal → Zeitlupe → Freeze mit Markierungen → weiter."""
from __future__ import annotations

from pathlib import Path

import cv2

from .scenes import Scene
from .telestration import annotate
from .video import VideoWriter, read_range

PRE_S, SLOW_S, FREEZE_S, FADE_S, POST_S = 3.0, 1.0, 3.5, 0.4, 2.0


def render_clip(video: Path, data: dict, scene: Scene, out_path: Path, team_name: str, side: str,
                team_color: tuple[int, int, int] | None = None) -> Path:
    fps = float(data["video"]["fps"])
    w, h = data["video"]["width"], data["video"]["height"]
    t = scene.freeze_frame / fps
    start = max(0.0, t - PRE_S - SLOW_S)
    frames = list(read_range(video, start, t + POST_S + 1.0 / fps))
    k = min(len(frames) - 1, int(round((t - start) * fps)))  # Index des Freeze-Bilds
    if k < 0:
        raise ValueError("Szene liegt außerhalb des Videos")
    frame_data = next(f for f in data["frames"] if f["index"] == scene.freeze_frame)
    slow_from = max(0, k - int(round(SLOW_S * fps)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full = annotate(frames[k], frame_data, scene, side, team_name, team_color=team_color)
    with VideoWriter(out_path, fps, (w, h)) as wr:
        for f in frames[:slow_from]:
            wr.write(f)
        for f in frames[slow_from:k]:  # Zeitlupe: jedes Bild doppelt
            wr.write(f)
            wr.write(f)
        n_freeze, n_fade = int(round(FREEZE_S * fps)), max(1, int(round(FADE_S * fps)))
        for j in range(n_freeze):
            wr.write(full if j >= n_fade else annotate(frames[k], frame_data, scene, side, team_name, (j + 1) / n_fade, team_color))
        for f in frames[k + 1: k + 1 + int(round(POST_S * fps))]:
            wr.write(f)
    # imencode + write_bytes statt imwrite: funktioniert unter Windows auch mit Umlauten im Pfad
    out_path.with_suffix(".jpg").write_bytes(cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return out_path
