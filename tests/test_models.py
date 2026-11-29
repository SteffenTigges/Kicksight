from kicksight.models import Detection, FrameResult


def test_foot_point():
    assert Detection((10, 20, 30, 60), "player", 0.9).foot == (20.0, 60.0)


def test_frame_to_dict_roundtrip_keys():
    fr = FrameResult(0, 0.0, 0, True, [Detection((1, 2, 3, 4), "ball", 0.5, 7, None)])
    d = fr.to_dict()
    assert set(d) == {"index", "time_s", "shot_id", "wide", "detections", "calibrated", "homography"}
    assert set(d["detections"][0]) == {"bbox", "cls", "conf", "track_id", "team", "role", "pitch"}
    assert d["detections"][0]["track_id"] == 7
