import cv2
import numpy as np

from conftest import solid
from kicksight.clips import render_clip
from kicksight.scenes import Scene
from kicksight.telestration import annotate
from kicksight.video import probe

# Meter → Bild (640×360), ganze Feldbreite sichtbar
H_IMG = cv2.getPerspectiveTransform(np.float32([[0, 0], [60, 0], [60, 68], [0, 68]]),
                                    np.float32([[80, 40], [560, 40], [640, 360], [0, 360]]))
H_PITCH = np.linalg.inv(H_IMG)


def det(x, y, team, role="player"):
    px, py = cv2.perspectiveTransform(np.float32([[[x, y]]]), H_IMG)[0, 0]
    return {"cls": "player", "role": role, "team": team, "pitch": [x, y],
            "bbox": [px - 6, py - 30, px + 6, py], "conf": 0.9, "track_id": None}


def frame_dict(index=250, mid_x=28):
    dets = [det(20, y, 0) for y in (20, 30, 40, 50)] + [det(mid_x, y, 0) for y in (22, 32, 42, 52)]
    dets += [det(34, 36, 1)]
    return {"index": index, "time_s": index / 25, "shot_id": 0, "wide": True, "calibrated": True,
            "homography": H_PITCH.tolist(), "detections": dets}


SCENE = Scene("kompakt", 0, 200, 300, 250, 8.0, 10.0)


def test_annotate_changes_pixels_between_lines():
    img = solid((40, 140, 40), 640, 360)
    out = annotate(img, frame_dict(), SCENE, "left", "rot")
    cx, cy = cv2.perspectiveTransform(np.float32([[[24, 26]]]), H_IMG)[0, 0].astype(int)
    assert np.abs(out[cy, cx].astype(int) - img[cy, cx]).sum() > 30
    assert (img == (40, 140, 40)).all()


def test_annotate_alpha_zero_identity():
    img = solid((40, 140, 40), 640, 360)
    assert np.array_equal(annotate(img, frame_dict(), SCENE, "left", "rot", alpha=0), img)


def test_annotate_gap_runs():
    img = solid((40, 140, 40), 640, 360)
    out = annotate(img, frame_dict(mid_x=40), Scene("luecke", 0, 0, 1, 250, 20.0, 5.0), "left", "rot")
    assert out.shape == img.shape


def _video(tmp_path, make_video, seconds=20):
    frames = []
    for i in range(seconds * 25):
        f = solid((40, 140, 40), 640, 360)
        cv2.putText(f, str(i), (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        frames.append(f)
    return make_video(tmp_path / "v.mp4", frames, fps=25)


def test_render_clip_lengths(tmp_path, make_video):
    v = _video(tmp_path, make_video)
    data = {"video": {"fps": 25.0, "width": 640, "height": 360}, "frames": [frame_dict()]}
    out = render_clip(v, data, SCENE, tmp_path / "szenen" / "01_kompakt.mp4", "rot", "left")
    n = probe(out).frame_count
    assert abs(n - 263) <= 3
    assert out.with_suffix(".jpg").is_file()


def test_render_clip_near_end(tmp_path, make_video):
    v = _video(tmp_path, make_video, seconds=11)
    data = {"video": {"fps": 25.0, "width": 640, "height": 360}, "frames": [frame_dict()]}
    out = render_clip(v, data, SCENE, tmp_path / "s.mp4", "rot", "left")
    assert probe(out).frame_count < 263


def test_read_range_frame_matches(tmp_path, make_video):
    from kicksight.video import read_frames, read_range

    v = _video(tmp_path, make_video, seconds=6)
    all_frames = [f for _, f in read_frames(v)]
    k = 100
    got = next(iter(read_range(v, k / 25, k / 25 + 0.5)))
    diffs = [np.abs(got.astype(int) - f.astype(int)).mean() for f in all_frames]
    assert int(np.argmin(diffs)) == k


def test_headline_uses_sub():
    from kicksight.telestration import headline

    s = Scene("luecke", 0, 0, 1, 1, 25.0, 1.0, "lateral")
    assert "IN DER ABWEHRKETTE (25 m)" in headline(s, "rot")
