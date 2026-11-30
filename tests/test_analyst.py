import json
import pytest

from kicksight import analyst

GOOD = {"relevant": True, "wichtigkeit": 4, "titel": "TEAM ROT – KONTER", "phase": "Umschalten nach Ballgewinn (Konter)",
        "tortyp": "Konter", "team_im_fokus": "rot", "freeze_bild": 3, "bildtext": "x", "entstehung": "", "kipp_moment": "",
        "gut": "", "schlecht": "", "taktische_idee": "", "markierungen": [{"typ": "kreis", "spieler": [3]}]}


def fake_run(stdout="", stderr="", exc=None, seen=None, code=0):
    def run(cmd, prompt, cwd, timeout):
        if seen is not None:
            seen.update(cmd=cmd, input=prompt, cwd=str(cwd))
        if exc:
            raise exc
        return code, stdout, stderr
    return run


def test_valid_answer(monkeypatch, tmp_path):
    seen = {}
    (tmp_path / "bild1.jpg").write_bytes(b"x")
    monkeypatch.setattr(analyst, "_run", fake_run(json.dumps({"is_error": False, "structured_output": GOOD}), seen=seen))
    assert analyst.analyse(tmp_path, "claude")["titel"] == "TEAM ROT – KONTER"
    assert "Spielanalyst" in seen["input"] and "bild1.jpg" in seen["input"] and seen["cwd"] == str(tmp_path)
    assert "-p" in seen["cmd"] and "--json-schema" in seen["cmd"]
    assert seen["cmd"][-1].isascii()


def test_quota(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst, "_run", fake_run(json.dumps({"is_error": True, "result": "Claude usage limit reached"})))
    with pytest.raises(analyst.QuotaError):
        analyst.analyse(tmp_path, "claude")


def test_other_error_is_not_quota(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst, "_run", fake_run(json.dumps({"is_error": True, "result": "author field invalid"})))
    with pytest.raises(analyst.AnalysisFailed):
        analyst.analyse(tmp_path, "claude")


def test_broken_json_reports_stderr(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst, "_run", fake_run("kein json", stderr="unknown option --json-schema", code=1))
    with pytest.raises(analyst.AnalysisFailed, match="unknown option"):
        analyst.analyse(tmp_path, "claude")


def test_start_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst, "_run", fake_run(exc=OSError("not found")))
    with pytest.raises(analyst.AnalysisFailed, match="nicht gestartet"):
        analyst.analyse(tmp_path, "claude")


def test_timeout_real_process(tmp_path):
    import sys
    with pytest.raises(analyst.AnalysisFailed, match="nicht innerhalb"):
        analyst._run([sys.executable, "-c", "import time; time.sleep(30)"], "", tmp_path, timeout=1)


def test_schema_requires_markings():
    assert "markierungen" in analyst.SCHEMA["required"]


def test_find_claude_without_path(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst.shutil, "which", lambda name: None)
    monkeypatch.setattr(analyst.Path, "home", lambda: tmp_path)
    assert analyst.find_claude() is None
    exe = tmp_path / ".local" / "bin" / "claude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert analyst.find_claude() == str(exe)


def test_prompt_contains_knowledge_and_order(tmp_path):
    for n in (1, 2, 10):
        (tmp_path / f"bild{n}.jpg").write_bytes(b"x")
    prompt = analyst.build_prompt(tmp_path)
    assert "Konsistenzregeln" in prompt and "Restverteidigung" in prompt
    assert prompt.rstrip().endswith("bild1.jpg, bild2.jpg, bild10.jpg")


def test_schema_reasoning_first():
    req = analyst.SCHEMA["required"]
    assert req[:3] == ["bilder", "ballbesitzwechsel", "selbstcheck"]
    assert analyst.SCHEMA["properties"]["freeze_bild"]["maximum"] == 8


def test_five_hour_limit_is_quota(monkeypatch, tmp_path):
    msg = "You've hit your 5-hour limit · resets 9:50pm (Europe/Berlin)"
    monkeypatch.setattr(analyst, "_run", fake_run(json.dumps({"is_error": True, "result": msg})))
    with pytest.raises(analyst.QuotaError):
        analyst.analyse(tmp_path, "claude")
