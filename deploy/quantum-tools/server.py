"""
Quantum tools: the small, fixed menu of things Piper may ask Quantum to do.

Piper (on the Jetson) never gets a shell on Quantum. She can only call these endpoints, and only with
the shared token. Each call is logged in the audit log. Phase 1 - backups only:

    GET  /health          {"ok": true}
    GET  /backup/status   the last backup (status.json written by deploy/backup/quantum/backup.ps1)
                          and whether one is running right now
    POST /backup/run      start a backup now (the "Piper Backup - Projects" scheduled task), unless one
                          is running or one was started in the last minute
    GET  /repos/activity  ?days=1|7  the git repos in E:\\Projects (QUANTUM_TOOLS_REPOS): recent commits,
                          uncommitted changes, commits not pushed / not pulled yet. It runs `git fetch`
                          first (only updates what Quantum knows about GitHub - never changes your files),
                          and keeps the answer 5 minutes.

Every request needs the header   Authorization: Bearer <token>
The token: QUANTUM_TOOLS_TOKEN in the environment, else %LOCALAPPDATA%\\QuantumTools\\token.txt
(install.ps1 makes one). Port 8790 (QUANTUM_TOOLS_PORT). Python standard library only.

Runs as the signed-in user (install.ps1 starts it at logon, windowless with pythonw). Starting the
backup task needs no admin rights: deploy/backup/quantum/install-task.ps1 lets this user run it.

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.1.0  2026-12-16  /repos/activity: what's new in the git repos (read-only).
    1.0.0  2026-12-16  First version: backup status and back up now.
"""
from __future__ import annotations

import csv
import hmac
import io
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

TASK = "Piper Backup - Projects"
STATUS_FILE = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "PiperBackup" / "status" / "status.json"
HOME = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "QuantumTools"
PORT = int(os.environ.get("QUANTUM_TOOLS_PORT", "8790"))
RUN_COOLDOWN_S = 60                       # "back up now" twice in a row starts one backup
REPOS_ROOT = Path(os.environ.get("QUANTUM_TOOLS_REPOS", r"E:\Projects"))
REPOS_CACHE_S = 300
GIT_ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")   # never wait for a password
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_lock = threading.Lock()
_last_start = 0.0


# ---- the tools ---------------------------------------------------------------------------------
def read_status(path: Path = STATUS_FILE) -> dict | None:
    """backup.ps1's last result, or None if there is none yet. PowerShell writes UTF-8 with a BOM."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        return {"ok": False, "error": f"status file unreadable: {e}"}


def parse_task_state(schtasks_csv: str) -> str:
    """The Status column of `schtasks /Query /TN <task> /FO CSV /NH`: Ready, Running, Disabled, ..."""
    for row in csv.reader(io.StringIO(schtasks_csv)):
        if len(row) >= 3 and row[0].strip():
            return row[2].strip() or "unknown"
    return "unknown"


def _schtasks(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["schtasks", *args], capture_output=True, text=True, timeout=20,
                          creationflags=NO_WINDOW)


def task_state() -> str:
    try:
        p = _schtasks("/Query", "/TN", TASK, "/FO", "CSV", "/NH")
        return parse_task_state(p.stdout) if p.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def backup_status() -> dict:
    state = task_state()
    return {"running": state.lower() == "running", "task_state": state, "last": read_status()}


def backup_run(now: float | None = None, start=None, state=None) -> dict:
    """Start the backup task unless it is running or was just started."""
    global _last_start
    now = time.time() if now is None else now
    with _lock:
        if (state or task_state)().lower() == "running":
            return {"started": False, "reason": "already running"}
        if now - _last_start < RUN_COOLDOWN_S:
            return {"started": False, "reason": "just started"}
        p = (start or (lambda: _schtasks("/Run", "/TN", TASK)))()
        if p.returncode != 0:
            return {"started": False, "reason": "could not start",
                    "error": (p.stderr or p.stdout or "").strip()[:300]}
        _last_start = now
        return {"started": True}


def _git(repo: Path, *args: str, timeout: float = 15) -> str | None:
    """stdout of a git command in `repo`, or None if it failed."""
    try:
        p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout,
                           env=GIT_ENV, creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
        return p.stdout if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def parse_log(out: str | None) -> list[dict]:
    """`git log --format=%h%x1f%ct%x1f%an%x1f%s` -> [{hash, time, author, subject}]."""
    commits = []
    for line in (out or "").splitlines():
        parts = line.split("\x1f")
        if len(parts) == 4 and parts[1].isdigit():
            commits.append({"hash": parts[0], "time": int(parts[1]), "author": parts[2], "subject": parts[3]})
    return commits


def parse_ahead_behind(out: str | None) -> tuple[int | None, int | None]:
    """`git rev-list --left-right --count HEAD...@{u}` -> (ahead, behind); (None, None) without an upstream."""
    try:
        a, b = (out or "").split()
        return int(a), int(b)
    except ValueError:
        return None, None


def repo_activity_one(repo: Path, days: int, fetch: bool) -> dict:
    info = {"name": repo.name}
    if fetch:
        info["fetched"] = _git(repo, "fetch", "--quiet", timeout=25) is not None
    info["branch"] = (_git(repo, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    fmt = "--format=%h%x1f%ct%x1f%an%x1f%s"
    info["recent"] = parse_log(_git(repo, "log", f"--since={days} days ago", "-n", "10", fmt))
    last = parse_log(_git(repo, "log", "-1", fmt))
    info["last_commit"] = last[0] if last else None
    status = _git(repo, "status", "--porcelain")
    info["uncommitted"] = len([l for l in (status or "").splitlines() if l.strip()]) if status is not None else None
    info["ahead"], info["behind"] = parse_ahead_behind(_git(repo, "rev-list", "--left-right", "--count", "HEAD...@{u}"))
    if info["behind"]:
        info["incoming"] = parse_log(_git(repo, "log", "-n", "5", fmt, "HEAD..@{u}"))
    return info


_repos_cache: dict = {}


def repos_activity(query: dict | None = None, root: Path | None = None, now: float | None = None) -> dict:
    query = query or {}
    try:
        days = max(1, min(int((query.get("days") or ["1"])[0]), 31))
    except ValueError:
        days = 1
    fetch = (query.get("fetch") or ["1"])[0] != "0"
    now = time.time() if now is None else now
    key = (days, fetch, str(root or REPOS_ROOT))
    hit = _repos_cache.get(key)
    if hit and now - hit[0] < REPOS_CACHE_S:
        return hit[1]
    base = root or REPOS_ROOT
    repos = sorted(p for p in base.iterdir() if p.is_dir() and (p / ".git").exists()) if base.is_dir() else []
    with ThreadPoolExecutor(max_workers=8) as pool:
        found = list(pool.map(lambda r: repo_activity_one(r, days, fetch), repos))
    result = {"root": str(base), "days": days, "checked": len(found), "repos": found,
              "at": datetime.now().isoformat(timespec="seconds")}
    _repos_cache[key] = (now, result)
    return result


# ---- the server --------------------------------------------------------------------------------
def load_token() -> str:
    token = os.environ.get("QUANTUM_TOOLS_TOKEN", "").strip()
    if not token:
        try:
            token = (HOME / "token.txt").read_text(encoding="utf-8-sig").strip()
        except OSError:
            token = ""
    return token


def audit(client: str, method: str, path: str, result: str):
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        with open(HOME / "audit.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  {client:15}  {method:4} {path:16} {result}\n")
    except OSError:
        pass


ROUTES = {                                # each takes the query string (parse_qs) - most ignore it
    ("GET", "/health"): lambda q: {"ok": True},
    ("GET", "/backup/status"): lambda q: backup_status(),
    ("POST", "/backup/run"): lambda q: backup_run(),
    ("GET", "/repos/activity"): lambda q: repos_activity(q),
}


def make_handler(token: str):
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "QuantumTools/1.1"

        def log_message(self, *args):          # pythonw has no console: the audit log instead
            pass

        def _reply(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str):
            client = self.client_address[0]
            path, _, qs = self.path.partition("?")
            path = path.rstrip("/") or "/"
            given = (self.headers.get("Authorization") or "").encode()
            if not hmac.compare_digest(given, expected):
                audit(client, method, path, "401 bad token")
                return self._reply(401, {"error": "unauthorized"})
            route = ROUTES.get((method, path))
            if route is None:
                audit(client, method, path, "404")
                return self._reply(404, {"error": "no such tool"})
            try:
                body = route(parse_qs(qs))
            except Exception as e:                # a tool failing must not take the server down
                audit(client, method, path, f"500 {type(e).__name__}: {e}")
                return self._reply(500, {"error": f"{type(e).__name__}: {e}"})
            audit(client, method, path, "200 " + json.dumps(body)[:160])
            self._reply(200, body)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(min(length, 4096))    # no tool takes input yet
            self._handle("POST")

    return Handler


def main():
    token = load_token()
    if len(token) < 24:
        msg = f"No token (QUANTUM_TOOLS_TOKEN or {HOME / 'token.txt'}) - run install.ps1"
        audit("-", "-", "-", "not started: " + msg)
        sys.exit(msg)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(token))
    audit("-", "-", "-", f"started on port {PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
