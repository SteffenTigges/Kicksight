"""Video lesen und schreiben über ffmpeg (imageio-ffmpeg).

ffmpeg statt OpenCV, weil OpenCV unter Windows mit Umlauten im Pfad scheitert.
Frames sind immer BGR (OpenCV-Konvention).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import imageio_ffmpeg
import numpy as np

from .errors import KicksightError


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


def _open(path: Path):
    path = Path(path)
    if not path.is_file():
        raise KicksightError(f"Video konnte nicht geöffnet werden: {path}")
    try:
        gen = imageio_ffmpeg.read_frames(str(path), pix_fmt="bgr24")
        meta = next(gen)
    except (RuntimeError, OSError, StopIteration) as e:
        raise KicksightError(f"Video konnte nicht geöffnet werden: {path} ({e})") from e
    return gen, meta


def probe(path: Path) -> VideoInfo:
    gen, meta = _open(path)
    gen.close()
    w, h = meta["size"]
    fps = float(meta.get("fps") or 25.0)
    duration = float(meta.get("duration") or 0.0)
    count = int(round(duration * fps))
    if count <= 0:
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    return VideoInfo(int(w), int(h), fps, int(count))


def read_frames(path: Path, max_seconds: float | None = None) -> Iterator[tuple[int, np.ndarray]]:
    gen, meta = _open(path)
    w, h = meta["size"]
    fps = float(meta.get("fps") or 25.0)
    limit = int(round(max_seconds * fps)) if max_seconds else None
    try:
        for i, buf in enumerate(gen):
            if limit is not None and i >= limit:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        gen.close()


class VideoWriter:
    """H.264/yuv420p mit +faststart – läuft auf jedem Handy und Tablet."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], quality: int = 7):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.src_w, self.src_h = size
        self.w = self.src_w + self.src_w % 2
        self.h = self.src_h + self.src_h % 2
        self._gen = imageio_ffmpeg.write_frames(
            str(self.path),
            (self.w, self.h),
            fps=fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            quality=quality,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        self._gen.send(None)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            padded = np.zeros((self.h, self.w, 3), np.uint8)
            padded[: frame.shape[0], : frame.shape[1]] = frame
            frame = padded
        self._gen.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_range(path: Path, start_s: float, end_s: float) -> Iterator[np.ndarray]:
    """Frames von `start_s` bis `end_s` (Sekunden) – springt direkt hin, statt alles zu lesen."""
    start_s = max(0.0, start_s)
    dur = max(0.0, end_s - start_s)
    if dur <= 0:
        return
    path = Path(path)
    gen = imageio_ffmpeg.read_frames(
        str(path), pix_fmt="bgr24", input_params=["-ss", f"{start_s:.3f}"], output_params=["-t", f"{dur:.3f}"]
    )
    meta = next(gen)
    w, h = meta["size"]
    try:
        for buf in gen:
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        gen.close()
