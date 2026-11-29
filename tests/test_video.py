import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

from conftest import solid
from kicksight.errors import KicksightError
from kicksight.video import VideoWriter, probe, read_frames


def test_probe_and_read(tmp_path, make_video):
    p = make_video(tmp_path / "a.mp4", [solid((0, 128, 0))] * 30)
    info = probe(p)
    assert (info.width, info.height, round(info.fps), info.frame_count) == (64, 48, 25, 30)
    assert len(list(read_frames(p))) == 30


def test_max_seconds(tmp_path, make_video):
    p = make_video(tmp_path / "a.mp4", [solid((0, 128, 0))] * 50)
    assert len(list(read_frames(p, max_seconds=1.0))) == 25


def test_writer_h264_even_size(tmp_path):
    out = tmp_path / "out.mp4"
    with VideoWriter(out, 25, (853, 480)) as w:
        for _ in range(10):
            w.write(np.full((480, 853, 3), 100, np.uint8))
    assert probe(out).width == 854
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(out)], capture_output=True, text=True)
    assert "h264" in r.stderr and "yuv420p" in r.stderr


def test_probe_missing_file(tmp_path):
    with pytest.raises(KicksightError):
        probe(tmp_path / "nope.mp4")


def test_umlaut_path(tmp_path, make_video):
    p = make_video(tmp_path / "Höhepunkte – Spiel.mp4", [solid((0, 128, 0))] * 5)
    assert probe(p).frame_count == 5
    assert len(list(read_frames(p))) == 5
