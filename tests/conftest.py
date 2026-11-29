from pathlib import Path

import cv2
import numpy as np
import pytest


def _write(path: Path, frames: list[np.ndarray], fps: float = 25) -> Path:
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Über einen ASCII-Temp-Namen schreiben, OpenCV mag unter Windows keine Umlaute
    tmp = path.with_name("_tmp_write.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    tmp.replace(path)
    return path


@pytest.fixture
def make_video():
    return _write


def solid(color, w=64, h=48):
    f = np.zeros((h, w, 3), np.uint8)
    f[:] = color
    return f
