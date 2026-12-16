"""Phase 1 tool skills: "anything new in my repos?" (repos.py + Quantum tools) and
"what did the research scan find?" (research_finds.py + the vault dashboard)."""
import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

from piper_brain.vault_client import VaultClient
from piper_skills import Context
from piper_skills.repos import RepoSkill, focus_of, period_days, repo_facts, spoken_name, wants as repo_wants
from piper_skills.research_finds import FindsSkill, gist, is_speech_find


def ctx_and_log():
    said, situations = [], []

    def compose(situation, fallback, user=None, must_include=None, no_question=False):
        situations.append(situation)
        return fallback

    return Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: "", vision=None,
                   compose=compose), said, situations


# ---- repos --------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["Piper, anything new in my repos?", "What did I commit this week?",
                                  "Did I forget to push anything?", "Any uncommitted work?",
                                  "What's new on GitHub?", "anything new in my projects"])
def test_repo_questions(text):
    assert repo_wants(text)


@pytest.mark.parametrize("text", ["I pushed the button", "What's the weather?", "when was the last backup?",
                                  "digital clocks are neat"])
def test_not_repo_questions(text):
    assert not repo_wants(text)


def test_period_and_names():
    assert period_days("what did I commit this week?") == 7 and period_days("anything new?") == 1
    assert period_days("since yesterday") == 2
    assert spoken_name("piper_assistant") == "piper assistant" and spoken_name("piper-watch") == "piper watch"


NOW = 1_797_500_000
TODAY = NOW - 3600
ACTIVITY = {"repos": [
    {"name": "piper_assistant", "recent": [{"subject": "Backup skill: shorter answers", "author": "Steve"}] * 3,
     "uncommitted": 10, "ahead": 0, "behind": 0, "fetched": True},
    {"name": "ResearchVault", "recent": [], "uncommitted": 0, "ahead": 0, "behind": 2, "fetched": True,
     "incoming": [{"subject": "AI scan 2026-12-16", "author": "claude", "time": TODAY}]},
    {"name": "sparky", "recent": [], "uncommitted": 1, "ahead": 19, "behind": 9, "fetched": True,
     "incoming": [{"subject": "old change", "author": "Steve", "time": NOW - 90 * 86400}]},
    {"name": "April", "recent": [], "uncommitted": 30, "ahead": None, "behind": None, "fetched": True},
    {"name": "esptool", "recent": [], "uncommitted": 0, "ahead": 0, "behind": 327, "fetched": True,
     "incoming": [{"subject": "upstream", "author": "someone", "time": TODAY}]},
    {"name": "rover1", "recent": [], "uncommitted": 0, "ahead": 0, "behind": 0, "fetched": False},
]}


def test_focus():
    assert focus_of("did I forget to push anything?") == "risk"
    assert focus_of("anything uncommitted?") == "risk"
    assert focus_of("anything new in my repos?") == "active"


def test_active_leads_with_the_period_and_keeps_leftovers_short():
    facts, at_risk = repo_facts(ACTIVITY, 1, "active", ignore=["esptool"], now=NOW)
    assert at_risk                                            # piper_assistant: worked on today, 10 unsaved
    order = [facts.index(k) for k in ("Your commits today", "New on GitHub today", "still unsaved", "Separately")]
    assert order == sorted(order)
    assert "'AI scan 2026-12-16' by claude" in facts
    assert "sparky" not in facts.split("Separately")[0]      # old drift isn't "new"
    assert "2 older repos have unsaved work (the biggest: sparky, 19 unpushed commits" in facts
    assert "esptool" not in facts and "Couldn't reach GitHub for: rover1" in facts


def test_risk_lists_everything_unsaved():
    facts, at_risk = repo_facts(ACTIVITY, 1, "risk", ignore=["esptool"], now=NOW)
    assert at_risk and facts.index("sparky (19 commits)") < facts.index("April (30 files)")
    assert "Not on GitHub at all (only on Quantum): April" in facts


def test_all_quiet():
    quiet = {"repos": [{"name": "a", "recent": [], "uncommitted": 0, "ahead": 0, "behind": 0, "fetched": True}]}
    facts, at_risk = repo_facts(quiet, 7, "active", now=NOW)
    assert not at_risk and "No commits of yours this week" in facts
    assert "Everything is committed and pushed" in repo_facts(quiet, 1, "risk", now=NOW)[0]


class FakeQuantum:
    def __init__(self, activity):
        self.activity, self.asked, self.last_error = activity, [], "refused"

    def repos_activity(self, days):
        self.asked.append(days)
        return self.activity


def test_repo_skill():
    ctx, said, situations = ctx_and_log()
    q = FakeQuantum(ACTIVITY)
    history = RepoSkill(ctx, q).handle("what did I commit this week?", "Steve")
    assert q.asked == [7] and said and history.startswith(said[0]) and "[What I checked:" in history
    ctx, said, _ = ctx_and_log()
    RepoSkill(ctx, FakeQuantum(None)).handle("anything new in my repos?", "Steve")
    assert "couldn't reach Quantum" in said[0]


# ---- the server's repo check, on real git repos ------------------------------------------------
@pytest.fixture
def server_mod(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "deploy" / "quantum-tools" / "server.py"
    spec = importlib.util.spec_from_file_location("quantum_tools_server2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HOME", tmp_path / "home")
    return mod


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "Steve", "GIT_AUTHOR_EMAIL": "s@x", "GIT_COMMITTER_NAME": "Steve",
                        "GIT_COMMITTER_EMAIL": "s@x", "PATH": "/usr/bin:/bin", "HOME": str(cwd)})


@pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0, reason="no git")
def test_server_repo_activity(server_mod, tmp_path):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    root = tmp_path / "Projects"
    root.mkdir()
    (root / "not_a_repo").mkdir()
    work = root / "piper_watch"
    git(root, "clone", str(origin), str(work))
    (work / "a.txt").write_text("one")
    git(work, "add", "."); git(work, "commit", "-m", "first"); git(work, "push", "-u", "origin", "HEAD")
    (work / "b.txt").write_text("two")
    git(work, "add", "."); git(work, "commit", "-m", "second, not pushed")
    (work / "c.txt").write_text("dirty")

    result = server_mod.repos_activity({"days": ["1"], "fetch": ["1"]}, root=root, now=1000)
    assert result["checked"] == 1
    r = result["repos"][0]
    assert r["name"] == "piper_watch" and r["fetched"] is True
    assert r["ahead"] == 1 and r["behind"] == 0 and r["uncommitted"] == 1
    assert [c["subject"] for c in r["recent"]] == ["second, not pushed", "first"]
    assert server_mod.repos_activity({"days": ["1"]}, root=root, now=1100) is result      # kept 5 minutes


def test_server_parsers(server_mod):
    assert server_mod.parse_ahead_behind("2\t0\n") == (2, 0) and server_mod.parse_ahead_behind("") == (None, None)
    assert server_mod.parse_log("ab12\x1f1797000000\x1fSteve\x1fFix it\n") == \
        [{"hash": "ab12", "time": 1797000000, "author": "Steve", "subject": "Fix it"}]


# ---- research finds ----------------------------------------------------------------------------
def item(n, topic="AI", found="2026-12-16", body=None):
    return {"topic": topic, "title": f"Find {n}", "url": f"https://x/{n}", "found": found,
            "body": body or f"GitHub. Summary of find {n}. _Why it matters._"}


class FakeVault:
    def __init__(self, items):
        self.data, self.last_error = ({"total": len(items), "items": items} if items is not None else None), "refused"

    def pending(self):
        return self.data


def test_gist_and_speech_finds():
    assert gist("GitHub. A new open TTS model that streams. _Piper speech: better than Kokoro._") == \
        "A new open TTS model that streams."
    assert is_speech_find({"body": "HF. X. _Piper speech: faster._"}) and not is_speech_find({"body": "x"})


@pytest.mark.parametrize("text", ["Piper, what did the research scan find?", "Anything new in the vault?",
                                  "any new finds?", "what's in the research inbox"])
def test_finds_questions(text, tmp_path):
    ctx, _, _ = ctx_and_log()
    assert FindsSkill(ctx, None, tmp_path / "seen.json").wants(text)


def test_password_vault_is_not_research(tmp_path):
    ctx, _, _ = ctx_and_log()
    assert not FindsSkill(ctx, None, tmp_path / "seen.json").wants("open my password vault")


def test_finds_three_at_a_time_then_only_newer(tmp_path):
    clock = [1000.0]
    seen = tmp_path / "seen.json"
    vault = FakeVault([item(i) for i in range(1, 6)])
    ctx, said, situations = ctx_and_log()
    skill = FindsSkill(ctx, vault, seen, clock=lambda: clock[0])
    history = skill.handle("what did the research scan find?", "Steve")
    assert "5 new finds" in said[0] and "Find 1" in said[0] and "Find 3" in said[0] and "Find 4" not in said[0]
    assert "2 more" in said[0] and "<https://x/1>" in history
    # "what else?" soon after: the next ones
    clock[0] += 60
    assert skill.wants("what else?")
    skill.handle("what else?", "Steve")
    assert "Find 4" in said[1] and "Find 5" in said[1]
    # remembered across restarts: nothing new now
    skill2 = FindsSkill(ctx, vault, seen, clock=lambda: clock[0])
    skill2.handle("anything new in the vault?", "Steve")
    assert "Nothing new" in said[2] and "5 finds are still waiting" in said[2]
    # "what else?" much later isn't about finds
    clock[0] += 3600
    assert not skill.wants("what else?")


def test_speech_find_pointed_out(tmp_path):
    vault = FakeVault([item(1, body="HF. Streaming open TTS. _Piper speech: half the latency._")])
    ctx, said, situations = ctx_and_log()
    FindsSkill(ctx, vault, tmp_path / "s.json").handle("any new finds?", "Steve")
    assert "speech-model find for you" in situations[0]


def test_finds_dashboard_unreachable(tmp_path):
    ctx, said, _ = ctx_and_log()
    FindsSkill(ctx, FakeVault(None), tmp_path / "s.json").handle("any new finds?", "Steve")
    assert "couldn't reach the research dashboard" in said[0]


def test_vault_client(tmp_path):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    v = VaultClient("http://mind:8090/", opener=lambda req, timeout: Resp(json.dumps({"total": 1, "items": [item(1)]}).encode()))
    assert v.pending()["items"][0]["title"] == "Find 1"
    v = VaultClient("http://mind:8090", opener=lambda req, timeout: Resp(b"<html>"))
    assert v.pending() is None
