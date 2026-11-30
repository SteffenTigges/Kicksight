import cv2
import numpy as np

from conftest import solid
from kicksight.clips import render_clip
from kicksight.video import probe, read_frames, read_range


def _video(tmp_path, make_video, seconds=20):
    frames = []
    for i in range(seconds * 25):
        f = solid((40, 140, 40), 640, 360)
        cv2.putText(f, str(i), (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        frames.append(f)
    return make_video(tmp_path / "v.mp4", frames, fps=25)


def mark(img):
    out = img.copy()
    cv2.circle(out, (320, 180), 50, (0, 0, 255), -1)
    return out


def test_render_clip_lengths(tmp_path, make_video):
    v = _video(tmp_path, make_video)
    out = render_clip(v, 25.0, 250, mark, tmp_path / "szenen" / "01.mp4")
    assert abs(probe(out).frame_count - (75 + 50 + 100 + 50)) <= 3
    jpg = cv2.imread(str(out.with_suffix(".jpg")))
    assert jpg[180, 320, 2] > 200


def test_render_clip_near_end(tmp_path, make_video):
    v = _video(tmp_path, make_video, seconds=11)
    out = render_clip(v, 25.0, 270, mark, tmp_path / "s.mp4")
    assert probe(out).frame_count < 275


def test_min_start(tmp_path, make_video):
    v = _video(tmp_path, make_video)
    out = render_clip(v, 25.0, 250, mark, tmp_path / "s.mp4", min_start_s=9.0)
    assert probe(out).frame_count < 275 - 50


def test_read_range_frame_matches(tmp_path, make_video):
    v = _video(tmp_path, make_video, seconds=6)
    all_frames = [f for _, f in read_frames(v)]
    got = next(iter(read_range(v, 100 / 25, 100 / 25 + 0.5)))
    diffs = [np.abs(got.astype(int) - f.astype(int)).mean() for f in all_frames]
    assert int(np.argmin(diffs)) == 100


def test_framed_clip_and_combine(tmp_path, make_video):
    from kicksight.clips import combine_clips
    from kicksight.layout import compose, title_card

    v = _video(tmp_path, make_video, seconds=12)
    a = render_clip(v, 25.0, 150, lambda i: compose(mark(i), "T", "x"), tmp_path / "a.mp4",
                    frame_fn=lambda i: compose(i, "T"))
    b = render_clip(v, 25.0, 200, lambda i: compose(mark(i), "T", "x"), tmp_path / "b.mp4",
                    frame_fn=lambda i: compose(i, "T"))
    info = probe(a)
    assert info.height > 360 and info.width == 640
    size = (info.width, info.height)
    card = title_card(size, "Szene 1", "TEAM ROT – KONTER", "Text")
    out = combine_clips([(a, card), (b, card)], tmp_path / "ges.mp4", 25.0, intro=card)
    total = probe(out).frame_count
    assert abs(total - (75 + 2 * 63 + probe(a).frame_count + probe(b).frame_count)) <= 6
