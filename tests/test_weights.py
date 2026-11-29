import sys
import types
from pathlib import Path

import pytest

from kicksight import weights
from kicksight.errors import KicksightError


@pytest.fixture
def mdir(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "models_dir", lambda: tmp_path)
    return tmp_path


def _fake_gdown(monkeypatch, size, calls):
    def download(url, out, quiet=False):
        calls.append(url)
        Path(out).write_bytes(b"x" * size)
        return out

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=download))


def test_ensure_existing(mdir, monkeypatch):
    (mdir / "football-pitch-detection.pt").write_bytes(b"x" * 2_000_000)
    calls = []
    _fake_gdown(monkeypatch, 2_000_000, calls)
    assert weights.ensure_weights("football-pitch-detection.pt").is_file()
    assert calls == []


def test_ensure_downloads(mdir, monkeypatch):
    calls = []
    _fake_gdown(monkeypatch, 2_000_000, calls)
    p = weights.ensure_weights("football-pitch-detection.pt")
    assert p == mdir / "football-pitch-detection.pt" and p.is_file()
    assert not list(mdir.glob("*.part")) and len(calls) == 1


def test_ensure_too_small_raises(mdir, monkeypatch):
    _fake_gdown(monkeypatch, 10, [])
    with pytest.raises(KicksightError):
        weights.ensure_weights("football-player-detection.pt", wait_s=0)
    assert not list(mdir.iterdir())


def test_unknown_name_passthrough():
    assert weights.ensure_weights("yolo11m.pt") == Path("yolo11m.pt")


def test_retries_then_success(mdir, monkeypatch):
    calls = []

    def download(url, out, quiet=False):
        calls.append(url)
        Path(out).write_bytes(b"x" * (10 if len(calls) < 2 else 2_000_000))

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=download))
    assert weights.ensure_weights("football-pitch-detection.pt", wait_s=0).is_file()
    assert len(calls) == 2


def test_error_message_explains_manual_download(mdir, monkeypatch):
    _fake_gdown(monkeypatch, 10, [])
    with pytest.raises(KicksightError, match="von Hand"):
        weights.ensure_weights("football-pitch-detection.pt", wait_s=0)
