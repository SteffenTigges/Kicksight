import json
import subprocess
import types

import pytest

from kicksight import analyst

GOOD = {"relevant": True, "wichtigkeit": 4, "titel": "TEAM ROT – KONTER", "phase": "Umschalten nach Ballgewinn (Konter)",
        "tortyp": "Konter", "team_im_fokus": "rot", "freeze_bild": 3, "bildtext": "x", "entstehung": "", "kipp_moment": "",
        "gut": "", "schlecht": "", "taktische_idee": "", "markierungen": [{"typ": "kreis", "spieler": [3]}]}


def fake_run(stdout="", stderr="", exc=None, seen=None):
    def run(cmd, **kw):
        if seen is not None:
            seen.update(kw, cmd=cmd)
        if exc:
            raise exc
        return types.SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)
    return run


def test_valid_answer(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(subprocess, "run", fake_run(json.dumps({"is_error": False, "structured_output": GOOD}), seen=seen))
    assert analyst.analyse(tmp_path, "claude")["titel"] == "TEAM ROT – KONTER"
    assert "Spielanalyst" in seen["input"] and seen["cwd"] == str(tmp_path)
    assert "-p" in seen["cmd"] and "--json-schema" in seen["cmd"]


def test_quota(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", fake_run(json.dumps({"is_error": True, "result": "Claude usage limit reached"})))
    with pytest.raises(analyst.QuotaError):
        analyst.analyse(tmp_path, "claude")


def test_broken_json(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", fake_run("kein json"))
    assert analyst.analyse(tmp_path, "claude") is None


def test_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", fake_run(exc=subprocess.TimeoutExpired("claude", 1)))
    assert analyst.analyse(tmp_path, "claude") is None


def test_schema_requires_markings():
    assert "markierungen" in analyst.SCHEMA["required"]
