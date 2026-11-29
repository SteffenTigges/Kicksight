import pytest
import yt_dlp

from kicksight import ingest
from kicksight.errors import KicksightError


class FakeYDL:
    calls = 0
    error = None

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def extract_info(self, url, download=True):
        if FakeYDL.error:
            raise yt_dlp.utils.DownloadError(FakeYDL.error)
        info = {"id": "abc", "title": "T", "ext": "mp4"}
        if download:
            FakeYDL.calls += 1
            path = self.opts["outtmpl"].replace("%(title).80s", "T").replace("%(id)s", "abc").replace("%(ext)s", "mp4")
            open(path, "wb").write(b"x")
        return info


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FakeYDL.calls = 0
    FakeYDL.error = None
    monkeypatch.setattr(ingest.yt_dlp, "YoutubeDL", FakeYDL)


def test_local_file_with_umlaut(tmp_path):
    f = tmp_path / "Höhepunkte Bayern – BVB.mp4"
    f.write_bytes(b"x")
    assert ingest.fetch_video(str(f), tmp_path / "cache") == f


def test_missing_file(tmp_path):
    with pytest.raises(KicksightError, match="^Datei nicht gefunden"):
        ingest.fetch_video(str(tmp_path / "fehlt.mp4"), tmp_path)


def test_url_download_calls_ytdlp(tmp_path):
    p = ingest.fetch_video("https://youtu.be/abc", tmp_path / "cache")
    assert p.exists() and "[abc]" in p.name
    assert FakeYDL.calls == 1


def test_url_cached_no_second_download(tmp_path):
    ingest.fetch_video("https://youtu.be/abc", tmp_path / "cache")
    ingest.fetch_video("https://youtu.be/abc", tmp_path / "cache")
    assert FakeYDL.calls == 1


def test_download_error_message(tmp_path):
    FakeYDL.error = "Video unavailable"
    with pytest.raises(KicksightError, match="Download fehlgeschlagen"):
        ingest.fetch_video("https://youtu.be/abc", tmp_path / "cache")


def test_partial_download_not_used_as_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "T [abc].f137.mp4").write_bytes(b"x")
    p = ingest.fetch_video("https://youtu.be/abc", cache)
    assert p.name == "T [abc].mp4"
    assert FakeYDL.calls == 1
