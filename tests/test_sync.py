from kicksight import sync


def test_cloud_root_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OneDrive", str(tmp_path))
    assert sync.cloud_root() == tmp_path


def test_publish_copies_scenes(tmp_path):
    res = tmp_path / "output" / "Bayern – Köln"
    (res / "szenen").mkdir(parents=True)
    (res / "szenen" / "01_konter.mp4").write_bytes(b"x")
    (res / "szenen" / "uebersicht.txt").write_text("ü", encoding="utf-8")
    dest = sync.publish(res, root=tmp_path / "OneDrive")
    assert (dest / "01_konter.mp4").is_file() and dest.name == "Bayern – Köln"
    assert not (dest / "uebersicht.txt").exists()


def test_publish_without_cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "cloud_root", lambda: None)
    assert sync.publish(tmp_path) is None
