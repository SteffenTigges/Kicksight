"""Kontrollausgaben (--debug): Video mit allen Rohdaten + Radar, Standbilder, Log und debug.zip."""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

from .draw import draw_frame
from .models import Detection, FrameResult
from .radar import render_radar
from .video import VideoWriter


class DebugOutput:
    def __init__(self, result_dir: Path, fps: float, size: tuple[int, int], still_every_s: float = 5.0,
                 video: bool = True):
        self.result_dir = Path(result_dir)
        self.dir = self.result_dir / "debug"
        self.stills = self.dir / "stills"
        self.stills.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.size = size
        self.still_every = max(1, int(round(still_every_s * fps)))
        self.video = video
        self._next_still = 0
        self._writer = VideoWriter(self.dir / "analyse_debug.mp4", fps, size) if video else None
        self._closed = False
        self._log = open(self.dir / "log.txt", "w", encoding="utf-8")

    def log(self, msg: str) -> None:
        self._log.write(msg + "\n")
        self._log.flush()

    def render(self, fr: FrameResult, frame: np.ndarray, players: list[Detection], ball, calibrated: bool):
        out = draw_frame(frame, players, ball) if fr.wide else frame.copy()
        h, w = out.shape[:2]
        rw = max(120, int(w * 0.30))
        radar = render_radar(players, ball, rw - 20, calibrated=calibrated and fr.wide)
        rh, rw2 = radar.shape[:2]
        if rh < h and rw2 < w:
            roi = out[h - rh - 10 : h - 10, w - rw2 - 10 : w - 10]
            cv2.addWeighted(radar, 0.8, roi, 0.2, 0, dst=roi)
        text = f"Szene {fr.shot_id} | {'Weitwinkel' if fr.wide else 'Nahaufnahme'} | " \
               f"{'kalibriert' if calibrated else 'nicht kalibriert'} | {fr.time_s:6.1f}s"
        cv2.rectangle(out, (0, 0), (min(w, 520), 28), (0, 0, 0), -1)
        cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def add(self, fr: FrameResult, frame: np.ndarray, players: list[Detection], ball, calibrated: bool) -> None:
        want_still = fr.index >= self._next_still
        if not self.video and not want_still:
            return  # ohne Kontrollvideo nur alle paar Sekunden ein Standbild rendern (spart Zeit)
        out = self.render(fr, frame, players, ball, calibrated)
        if self._writer is not None:
            self._writer.write(out)
        if want_still:
            self._next_still = fr.index + self.still_every
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                (self.stills / f"{fr.index:06d}.jpg").write_bytes(buf.tobytes())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._log.close()
        with zipfile.ZipFile(self.result_dir / "debug.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(self.dir / "log.txt", "debug/log.txt")
            for p in sorted(self.stills.glob("*.jpg")):
                z.write(p, f"debug/stills/{p.name}")
            for p in sorted((self.result_dir / "szenen").glob("*.jpg")):
                z.write(p, f"szenen/{p.name}")
            for p in sorted((self.result_dir / "szenen" / "texte").glob("*.txt")):
                z.write(p, f"szenen/texte/{p.name}")
            analysen = self.result_dir / "daten" / "analysen.json"
            if analysen.is_file():
                z.write(analysen, "daten/analysen.json")
            tracks = self.result_dir / "daten" / "tracks.json"
            if tracks.is_file():
                z.write(tracks, "daten/tracks.json")

    def __enter__(self) -> "DebugOutput":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
