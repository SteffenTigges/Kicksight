import zipfile

import numpy as np

from kicksight.debug import DebugOutput
from kicksight.models import FrameResult
from kicksight.video import probe


def test_debug_files(tmp_path):
    frame = np.full((240, 320, 3), 60, np.uint8)
    with DebugOutput(tmp_path, 25, (320, 240), still_every_s=1.0) as dbg:
        dbg.log("Start")
        for i in range(60):
            dbg.add(FrameResult(i, i / 25, 0, True), frame, [], None, calibrated=False)
    assert probe(tmp_path / "debug" / "analyse_debug.mp4").frame_count == 60
    stills = sorted(p.name for p in (tmp_path / "debug" / "stills").iterdir())
    assert stills == ["000000.jpg", "000025.jpg", "000050.jpg"]
    names = zipfile.ZipFile(tmp_path / "debug.zip").namelist()
    assert "debug/log.txt" in names and "debug/stills/000025.jpg" in names
    assert "debug/analyse_debug.mp4" not in names


def test_overlay_text_present(tmp_path):
    frame = np.full((240, 320, 3), 60, np.uint8)
    with DebugOutput(tmp_path, 25, (320, 240), still_every_s=1.0) as dbg:
        out = dbg.render(FrameResult(0, 0, 3, True), frame, [], None, calibrated=True)
    assert not np.array_equal(out[0:30, 0:300], frame[0:30, 0:300])
