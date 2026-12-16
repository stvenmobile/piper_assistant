"""Backups by voice: the skill (piper_skills/backups.py), its client, and Quantum tools (deploy/quantum-tools)."""
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from piper_brain.quantum_client import QuantumClient
from piper_skills import Context
from piper_skills.backups import (BackupSkill, amount, describe_when, friendly_sources, is_backup_request,
                                  parse_time, status_facts)

EST = timezone(timedelta(hours=-5))
NOW = datetime(2026, 12, 16, 16, 50, tzinfo=EST)

OK_LAST = {"ok": True, "tag": "scheduled", "started": "2026-12-16T04:00:02.0965757-05:00",
           "finished": "2026-12-16T04:01:10.1234567-05:00", "sources": "E:\\Projects, E:\\Dropbox",
           "total_files": 81234, "total_gb": 11.93, "data_added_mb": 42.5, "warnings": ""}


# ---- what counts as a backup request -----------------------------------------------------------
@pytest.mark.parametrize("text", ["Piper, back up now", "Run a backup please", "back up my projects",
                                  "Can you start the backup?", "kick off a backup", "backup now"])
def test_run_requests(text):
    assert is_backup_request(text) == "run"


@pytest.mark.parametrize("text", ["When was the last backup?", "Did the backup run last night?",
                                  "Is the backup working?", "How are my backups?", "Piper, backup status",
                                  "Did you run a backup today?", "Were my files backed up?"])
def test_status_questions(text):
    assert is_backup_request(text) == "status"


@pytest.mark.parametrize("text, kind", [("Piper, when was the last pack up?", "status"),   # heard 2026-12-16
                                        ("Did the pack up run?", "status"), ("Pack up now", "run")])
def test_whisper_hears_pack_up(text, kind):
    assert is_backup_request(text) == kind


@pytest.mark.parametrize("text", ["What's the weather?", "Tell me about black holes", "Back to the robot question",
                                  "Can you back me up on this argument", "Help me pack up for the trip",
                                  "I need to pack up the garage"])
def test_not_about_backups(text):
    assert is_backup_request(text) is None


# ---- times and facts ---------------------------------------------------------------------------
def test_powershell_times():
    t = parse_time("2026-12-16T04:00:02.0965757-05:00")
    assert t == datetime(2026, 12, 16, 4, 0, 2, 96575, tzinfo=EST)
    assert parse_time("") is None and parse_time("not a time") is None


@pytest.mark.parametrize("when, said", [
    (datetime(2026, 12, 16, 4, 1, tzinfo=EST), "today at 4:01 AM"),
    (datetime(2026, 12, 15, 16, 12, tzinfo=EST), "yesterday at 4:12 PM"),
    (datetime(2026, 12, 13, 4, 0, tzinfo=EST), "on Sunday at 4:00 AM"),
    (datetime(2026, 12, 2, 4, 0, tzinfo=EST), "on Dec 2 at 4:00 AM"),
])
def test_describe_when(when, said):
    assert describe_when(when, NOW) == said


def test_facts_good_backup():
    facts, wrong = status_facts({"running": False, "last": OK_LAST}, NOW)
    assert "today at 4:01 AM" in facts and "11.93 GB" in facts and "42 MB" in facts and not wrong
    assert "your Projects and Dropbox folders" in facts and "E:" not in facts     # paths don't speak well


@pytest.mark.parametrize("sources, said", [
    ("E:\\Projects, E:\\Dropbox", "your Projects and Dropbox folders"),
    ("E:\\Projects", "your Projects folder"),
    ("E:\\Projects, E:\\Dropbox, D:\\Photos\\", "your Projects, Dropbox and Photos folders"),
    ("", "your files"), (None, "your files"),
])
def test_friendly_sources(sources, said):
    assert friendly_sources(sources) == said


@pytest.mark.parametrize("mb, said", [(0.1, "hardly anything"), (42.5, "42 MB"), (2300, "2.2 GB"), (None, "an unknown amount")])
def test_amount(mb, said):
    assert amount(mb) == said


def test_facts_failed_backup():
    last = dict(OK_LAST, ok=False, error='Fatal: parsing repository location failed')
    facts, wrong = status_facts({"running": False, "last": last}, NOW)
    assert "FAILED" in facts and "parsing repository" in facts and wrong


def test_facts_stale_backup():
    last = dict(OK_LAST, finished="2026-12-13T04:01:10-05:00")
    facts, wrong = status_facts({"running": False, "last": last}, NOW)
    assert "missed" in facts and wrong


def test_facts_running_and_none_yet():
    facts, wrong = status_facts({"running": True, "last": None}, NOW)
    assert "running" in facts and not wrong
    facts, wrong = status_facts({"running": False, "last": None}, NOW)
    assert "no record" in facts and wrong


# ---- the skill ---------------------------------------------------------------------------------
class FakeQuantum:
    def __init__(self, status=None, run=None):
        self.status, self.run, self.calls, self.last_error = status, run, [], "ConnectionRefusedError"

    def backup_status(self):
        self.calls.append("status")
        return self.status

    def backup_run(self):
        self.calls.append("run")
        return self.run


def skill(client):
    said, situations = [], []

    def compose(situation, fallback, user=None, must_include=None, no_question=False):
        situations.append(situation)
        return fallback

    ctx = Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: "", vision=None, compose=compose)
    return BackupSkill(ctx, client, clock=lambda: NOW), said, situations


def test_status_answer_uses_the_facts():
    q = FakeQuantum(status={"running": False, "task_state": "Ready", "last": OK_LAST})
    s, said, situations = skill(q)
    line = s.handle("Piper, when was the last backup?", "Steve")
    assert q.calls == ["status"] and line == said[0] and "today at 4:01 AM" in said[0]
    assert "using only these facts" in situations[0]


def test_back_up_now_starts_one():
    q = FakeQuantum(run={"started": True})
    s, said, _ = skill(q)
    s.handle("back up now", "Steve")
    assert q.calls == ["run"] and "started a backup" in said[0]


def test_back_up_now_while_one_runs():
    s, said, _ = skill(FakeQuantum(run={"started": False, "reason": "already running"}))
    s.handle("run a backup", "Steve")
    assert "already running" in said[0]


def test_quantum_unreachable_or_not_set_up():
    s, said, _ = skill(FakeQuantum(status=None))
    s.handle("did the backup run?", "Steve")
    assert "couldn't reach Quantum" in said[0]
    s, said, _ = skill(None)
    s.handle("did the backup run?", "Steve")
    assert "not connected" in said[0]


def test_not_about_backups_is_left_alone():
    q = FakeQuantum()
    s, said, _ = skill(q)
    assert s.handle("What's the weather?", "Steve") is None and said == [] and q.calls == []


# ---- the client --------------------------------------------------------------------------------
class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_sends_the_token_and_reads_json():
    seen = {}

    def opener(req, timeout):
        seen.update(url=req.full_url, method=req.get_method(), auth=req.headers.get("Authorization"))
        return Resp(json.dumps({"started": True}).encode())

    q = QuantumClient("http://quantum:8790/", "tok" * 10, opener=opener)
    assert q.backup_run() == {"started": True}
    assert seen == {"url": "http://quantum:8790/backup/run", "method": "POST", "auth": "Bearer " + "tok" * 10}


def test_client_failures_are_none():
    def refused(req, timeout):
        raise urllib.error.URLError("refused")

    def unauthorized(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    q = QuantumClient("http://q", "t", opener=refused)
    assert q.backup_status() is None and "refused" in q.last_error
    q = QuantumClient("http://q", "t", opener=unauthorized)
    assert q.backup_status() is None and "wrong token" in q.last_error


def test_client_off_without_token(monkeypatch):
    monkeypatch.delenv("QUANTUM_TOOLS_TOKEN", raising=False)
    assert QuantumClient.from_config({"enabled": True, "url": "http://q"}) is None
    monkeypatch.setenv("QUANTUM_TOOLS_TOKEN", "x" * 64)
    assert QuantumClient.from_config({"enabled": True, "url": "http://q"}).url == "http://q"


# ---- Quantum tools (the server; Windows-only calls stubbed) -------------------------------------
@pytest.fixture
def server_mod(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "deploy" / "quantum-tools" / "server.py"
    spec = importlib.util.spec_from_file_location("quantum_tools_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HOME", tmp_path / "home")
    return mod


def test_server_reads_powershell_status(server_mod, tmp_path):
    f = tmp_path / "status.json"
    f.write_text(json.dumps(OK_LAST), encoding="utf-8-sig")     # PowerShell 5.1 writes a BOM
    assert server_mod.read_status(f)["total_gb"] == 11.93
    assert server_mod.read_status(tmp_path / "missing.json") is None


def test_server_task_state(server_mod):
    assert server_mod.parse_task_state('"\\Piper Backup - Projects","12/17/2026 4:00:00 AM","Ready"\n') == "Ready"
    assert server_mod.parse_task_state('"\\Piper Backup - Projects","N/A","Running"\r\n') == "Running"
    assert server_mod.parse_task_state("") == "unknown"


def test_server_back_up_now_once(server_mod):
    started = []
    ok = lambda: started.append(1) or SimpleNamespace(returncode=0, stdout="SUCCESS", stderr="")
    assert server_mod.backup_run(now=1000, start=ok, state=lambda: "Ready") == {"started": True}
    assert server_mod.backup_run(now=1010, start=ok, state=lambda: "Ready")["reason"] == "just started"
    assert server_mod.backup_run(now=2000, start=ok, state=lambda: "Running")["reason"] == "already running"
    assert len(started) == 1


def test_server_needs_the_token(server_mod, monkeypatch):
    monkeypatch.setitem(server_mod.ROUTES, ("GET", "/backup/status"),
                        lambda q: {"running": False, "task_state": "Ready", "last": OK_LAST})
    httpd = server_mod.ThreadingHTTPServer(("127.0.0.1", 0), server_mod.make_handler("s" * 40))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        q = QuantumClient(url, "s" * 40)
        assert q.backup_status()["last"]["total_gb"] == 11.93
        assert QuantumClient(url, "wrong" * 8).backup_status() is None
        assert QuantumClient(url, "s" * 40)._call("GET", "/etc/passwd") is None     # only the menu
        log = (server_mod.HOME / "audit.log").read_text()
        assert "200" in log and "401 bad token" in log and "404" in log
    finally:
        httpd.shutdown()
