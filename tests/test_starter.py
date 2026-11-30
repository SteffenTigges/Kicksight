from kicksight import starter


def test_full_game_default(monkeypatch):
    answers = iter(["https://youtu.be/x", ""])
    seen = {}
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(starter, "cli_main", lambda args: seen.setdefault("args", args) and 0)
    starter.run()
    assert seen["args"] == ["analyse", "https://youtu.be/x", "--debug"]


def test_short_test(monkeypatch):
    answers = iter(['"https://youtu.be/x"', "T"])
    seen = {}
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(starter, "cli_main", lambda args: seen.setdefault("args", args) and 0)
    starter.run()
    assert seen["args"][-2:] == ["--max-seconds", "120"] and seen["args"][1] == "https://youtu.be/x"


def test_empty_link(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert starter.run() == 1
