import pytest

import kicksight.cli as cli
from kicksight.errors import KicksightError


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


def test_cli_error_message(monkeypatch, capsys):
    def boom(**kwargs):
        raise KicksightError("Datei nicht gefunden")

    monkeypatch.setattr(cli, "run_analysis", boom)
    assert cli.main(["analyse", "x.mp4"]) == 1
    err = capsys.readouterr().err
    assert "Fehler: Datei nicht gefunden" in err
    assert "Traceback" not in err
