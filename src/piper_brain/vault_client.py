"""
Piper Brain: the client for the ResearchVault review dashboard on piper-mind (ResearchVault repo,
_scripts/dashboard/app.py) - the research scan's finds waiting for review. Read-only.

    v = VaultClient.from_config()
    v.pending() -> {"total": n, "items": [{"topic", "title", "url", "body", "found"}, ...]} (newest first), or None

None means the dashboard couldn't be reached. Never raises. It syncs with GitHub before answering,
so allow a few seconds.

Version 1.0.0 - created 2026-12-16
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from piper_brain.config import CONFIG


class VaultClient:
    def __init__(self, url: str, timeout: float = 20.0, opener=None):
        self.url = (url or "").rstrip("/")
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen
        self.last_error = ""

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "VaultClient | None":
        cfg = cfg or CONFIG.get("research_vault", {})
        if not cfg.get("enabled", True) or not cfg.get("url"):
            return None
        return cls(cfg["url"], float(cfg.get("timeout_s", 20.0)))

    def pending(self) -> dict | None:
        try:
            with self.opener(urllib.request.Request(self.url + "/api/pending"), timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            return data if isinstance(data, dict) and isinstance(data.get("items"), list) else None
        except urllib.error.HTTPError as e:
            self.last_error = f"HTTP {e.code}" + (" (dashboard not updated yet?)" if e.code == 404 else "")
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.last_error = f"{type(e).__name__}: {e}"
        print(f"[Vault] /api/pending failed: {self.last_error}")
        return None
