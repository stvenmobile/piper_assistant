"""
Piper Brain: the client for Quantum tools (deploy/quantum-tools/server.py), the fixed menu of things Piper
may ask Quantum to do. Phase 1: backups.

    q = QuantumClient.from_config()
    q.backup_status()   -> {"running": bool, "task_state": str, "last": {...status.json...} | None}, or None
    q.backup_run()      -> {"started": bool, "reason"?: str}, or None
    q.repos_activity(days)  -> {"repos": [{name, recent, uncommitted, ahead, behind, ...}], ...}, or None

None means Quantum couldn't be reached (off, asleep, service not running, wrong token). Never raises.
The token is QUANTUM_TOOLS_TOKEN in .env (git-ignored); install.ps1 on Quantum prints it.

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.1.0  2026-12-16  repos_activity (it fetches from GitHub first: a longer timeout).
    1.0.0  2026-12-16  First version: backup status and back up now.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from piper_brain.config import CONFIG


class QuantumClient:
    def __init__(self, url: str, token: str, timeout: float = 4.0, opener=None, repos_timeout: float = 45.0):
        self.url = (url or "").rstrip("/")
        self.token = token or ""
        self.timeout = timeout
        self.repos_timeout = repos_timeout
        self.opener = opener or urllib.request.urlopen
        self.last_error = ""

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "QuantumClient | None":
        cfg = cfg or CONFIG.get("quantum_tools", {})
        token = os.environ.get("QUANTUM_TOOLS_TOKEN", "").strip()
        if not cfg.get("enabled", True) or not cfg.get("url") or not token:
            return None
        return cls(cfg["url"], token, float(cfg.get("timeout_s", 4.0)),
                   repos_timeout=float(cfg.get("repos_timeout_s", 45.0)))

    def _call(self, method: str, path: str, timeout: float | None = None) -> dict | None:
        req = urllib.request.Request(self.url + path, method=method,
                                     data=b"" if method == "POST" else None,
                                     headers={"Authorization": f"Bearer {self.token}"})
        try:
            with self.opener(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            self.last_error = f"HTTP {e.code}" + (" (wrong token?)" if e.code == 401 else "")
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.last_error = f"{type(e).__name__}: {e}"
        print(f"[Quantum] {method} {path} failed: {self.last_error}")
        return None

    def backup_status(self) -> dict | None:
        return self._call("GET", "/backup/status")

    def backup_run(self) -> dict | None:
        return self._call("POST", "/backup/run")

    def repos_activity(self, days: int = 1) -> dict | None:
        return self._call("GET", f"/repos/activity?days={int(days)}", timeout=self.repos_timeout)
