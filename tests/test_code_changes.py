"""
Piper's weekly look at the changes to her own code (piper_research/code_changes.py, Curator.review_code).

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
"""
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from piper_brain.self_model import self_text
from piper_memory.self_store import research_brief
from piper_research.code_changes import change_lines, code_changes
from test_rhythm import cur  # noqa: F401  (fixture)
from test_synthesis import two_topics  # noqa: F401  (fixture)

TODAY = datetime.now().date().isoformat()
WEEK = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat(timespec="seconds")
OLD = "    1.0.0  2026-11-24  First version.\n"
NEW = f"    1.1.0  {TODAY}  She keeps notes,\n                       on any subject.\n"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()

    def commit(message, files, when=None):
        for name, text in files.items():
            (root / name).write_bytes(text.encode())
        env = {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when} if when else {}
        for args in (["add", "-A"], ["commit", "-qm", message]):
            subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                           check=True, env={**__import__("os").environ, **env})
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root, commit


def module(history):
    return f'"""\nNotes.\n\nHistory:\n{history}"""\nX = 1\n'


def test_commits_with_the_reasons_from_the_version_blocks(repo):
    root, commit = repo
    commit("Start", {"notes.py": module(OLD)}, when="2026-01-01T12:00:00")
    commit("Remember on request", {"notes.py": module(NEW + OLD), "other.txt": "x"})
    got = code_changes(root, WEEK)
    assert [c["subject"] for c in got["commits"]] == ["Remember on request"]
    assert got["commits"][0]["notes"] == [{"module": "notes.py", "version": "1.1.0", "text": "She keeps notes, on any subject."}]
    lines = change_lines(got)
    assert "Remember on request" in lines[0] and "(2 files" in lines[0] and "`notes.py` 1.1.0: She keeps notes" in lines[1]


def test_new_line_endings_are_not_news(repo):
    root, commit = repo
    commit("One", {"notes.py": module(NEW + OLD)})
    commit("Line endings", {"notes.py": module(NEW + OLD).replace("\n", "\r\n")})
    assert code_changes(root, WEEK)["commits"][1]["notes"] == []


def test_a_change_pulled_late_is_told_once(repo):
    root, commit = repo
    first = commit("Start", {"a.py": "1"}, when="2026-01-01T12:00:00")
    second = commit("Written long ago, pulled now", {"a.py": "2"}, when="2026-01-02T12:00:00")
    assert code_changes(root, WEEK)["commits"] == []
    assert [c["subject"] for c in code_changes(root, WEEK, after=first)["commits"]] == ["Written long ago, pulled now"]
    assert code_changes(root, WEEK, after=second)["commits"] == []
    assert code_changes(root, WEEK, after="f" * 40)["commits"] == []          # unknown commit: by date


def test_no_repository(tmp_path):
    assert code_changes(tmp_path / "none", WEEK) is None


def test_a_long_list_drops_the_oldest_and_says_so():
    commits = [{"commit": str(i), "date": TODAY, "subject": f"Change {i}", "files": ["a"], "notes": []} for i in range(50)]
    lines = change_lines({"commits": commits}, limit=500)
    assert "earlier changes" in lines[0] and "Change 49" in lines[-1] and len(change_lines({"commits": commits})) == 50


def test_the_weekly_report_shows_them_and_she_can_talk_about_them(cur, repo):  # noqa: F811
    mem, llm, r, birds, quantum, c = cur
    root, commit = repo
    c.code_root = root
    commit("Remember on request", {"notes.py": module(NEW + OLD)})
    until = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c.weekly_report(WEEK, until)
    text = mem.reports("weekly")[0]["text"]
    part = text.split("## Changes to my code\n")[1]
    assert part.startswith("I can keep notes now.") and "She keeps notes, on any subject." in part
    assert "She keeps notes" in r.llm.shown
    brief = research_brief(mem.db)
    assert brief["code_changes"] == "I learned to keep notes this week."
    assert "your last weekly review: I learned to keep notes" in self_text({"research": brief})
    c.weekly_report(WEEK, until)                              # a week later, nothing new
    assert "no changes since the last report" in mem.reports("weekly", limit=1)[0]["text"]


def test_an_unreadable_history_never_stops_the_report_and_is_caught_up(cur, repo):  # noqa: F811
    mem, llm, r, birds, quantum, c = cur
    root, commit = repo
    until = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c.code_root = root
    commit("One", {"a.py": "1"})
    c.weekly_report(WEEK, until)
    commit("Two", {"a.py": "2"})
    c.code_root = "/nowhere"
    c.weekly_report(WEEK, until)
    assert "couldn't read" in mem.reports("weekly", limit=1)[0]["text"]
    c.code_root = root
    c.weekly_report(WEEK, until)
    part = mem.reports("weekly", limit=1)[0]["text"].split("## Changes to my code")[1]
    assert "Two" in part and "** One" not in part
