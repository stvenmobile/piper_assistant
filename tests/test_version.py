import subprocess

from piper_brain import version


def test_describes_the_commit(monkeypatch):
    calls = {"log": "c6415cf|2026-12-19 14:58:03 -0500|Piper asks a name only when spoken to", "status": ""}
    monkeypatch.setattr(version, "_git", lambda *a: calls[a[0]])
    assert version.describe() == "c6415cf (2026-12-19 14:58) Piper asks a name only when spoken to"


def test_flags_local_changes_and_shortens_long_subjects(monkeypatch):
    calls = {"log": "abc1234|2026-12-19 10:00:00 +0000|" + "x" * 100, "status": " M src/main.py"}
    monkeypatch.setattr(version, "_git", lambda *a: calls[a[0]])
    line = version.describe()
    assert line.startswith("abc1234 (2026-12-19 10:00) xxx") and "..." in line and line.endswith("+ local changes")


def test_no_git(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", boom)
    assert version.describe() == "unknown (no git)"


def test_real_repository_never_raises():
    assert isinstance(version.describe(), str)
