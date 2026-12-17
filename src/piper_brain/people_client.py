"""
The Orin's link to what Piper knows about people (kept on piper-mind - piper_memory/people.py).

    people = PeopleClient()
    people.context("Steve")                  what she knows about Steve, for the conversation prompt
                                             (cached people.context_cache_s per person)
    people.next_question("Steve")            the one question for this visit, or None
    people.record_question("Steve", qid, "answered", "I build robots")
    people.send_conversation(payload)        a finished visit; spooled to people.spool_dir if piper-mind
                                             can't be reached, and sent with the next one that gets through
    people.forget("Steve")                   everything she knows about Steve, deleted
    people.self_context()                    what piper-mind knows about Piper herself (cached the same way)

Never raises: with piper-mind unreachable (or people.enabled off) she talks as before, knowing nothing
new, and nothing is lost - conversations and question outcomes wait in the spool.

Version 1.3.0 - created 2026-12-01, last modified 2026-12-16
History:
    1.3.0  2026-12-16  Notes: add_note (spooled if piper-mind is away), search_notes, memories, change_memory.
    1.2.0  2026-12-15  send_visit() returns the conversation's id; send_summary() adds its summary. forget() sends
                       what waits in the spool first and is itself spooled while piper-mind is away.
    1.1.0  2026-12-01  self_context(); record_question(..., about="self") for a question about Piper herself.
    1.0.0  2026-12-01  First version (people design 0.2, phase 1).
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from piper_brain.config import CONFIG, ROOT_DIR


# "what did I ask you to remember?", "read me my notes"
ALL_NOTES = re.compile(r"\b(?:what|which|everything|anything|all)\b.*\b(?:ask(?:ed)?|t(?:ell|old)|want(?:ed)?) you to (?:remember|note)|"
                       r"\b(?:my|your) notes\b|\bwhat (?:have you|did you) (?:noted?|remembered)\b", re.IGNORECASE)


class PeopleClient:
    def __init__(self, cfg: dict | None = None, mind_url: str | None = None, opener=None, clock=time.time):
        cfg = cfg or CONFIG["people"]
        self.enabled = bool(cfg.get("enabled", True))
        self.mind = (mind_url if mind_url is not None else CONFIG["research"].get("mind_url") or "").rstrip("/")
        spool = Path(cfg.get("spool_dir") or "log/conversations")
        self.spool = spool if spool.is_absolute() else ROOT_DIR / spool
        self.cache_s = float(cfg.get("context_cache_s", 300))
        self.opener = opener or urllib.request.urlopen
        self.clock = clock
        self._cache: dict[str, tuple[float, dict]] = {}
        self._seq = 0                                      # spool files written by this process (keeps names unique)
        self.lock = threading.Lock()

    @property
    def on(self) -> bool:
        return self.enabled and bool(self.mind)

    def _url(self, path: str) -> str:
        return self.mind + path

    @staticmethod
    def _name(name: str) -> str:
        return urllib.parse.quote(str(name), safe="")

    def _call(self, path: str, body: dict | None = None, timeout: float = 3.0):
        """The JSON reply, or None if piper-mind can't be reached / answered with an error."""
        if not self.on:
            return None
        try:
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(self._url(path), data=data, headers={"Content-Type": "application/json"},
                                         method="GET" if body is None else "POST")
            with self.opener(req, timeout=timeout) as r:
                return json.loads(r.read() or b"null")
        except Exception as e:
            print(f"[People] {path}: {type(e).__name__}: {e}")
            return None

    # ---- reading ------------------------------------------------------------------------------------
    def context(self, name: str | None) -> dict:
        """What Piper knows about `name` ({} if nothing / unreachable)."""
        if not name or not self.on:
            return {}
        key = name.lower()
        with self.lock:
            hit = self._cache.get(key)
            if hit and self.clock() - hit[0] < self.cache_s:
                return hit[1]
        data = self._call(f"/api/people/{self._name(name)}/context", timeout=2.0)
        if data is None:
            return hit[1] if hit else {}                   # stale beats nothing
        data = data if isinstance(data, dict) and "error" not in data else {}
        with self.lock:
            self._cache[key] = (self.clock(), data)
        return data

    def self_context(self) -> dict:
        """What piper-mind knows about Piper herself ({} if unreachable and never fetched)."""
        if not self.on:
            return {}
        with self.lock:
            hit = self._cache.get("\0self")
            if hit and self.clock() - hit[0] < self.cache_s:
                return hit[1]
        data = self._call("/api/self/context", timeout=2.0)
        if not isinstance(data, dict):
            return hit[1] if hit else {}
        with self.lock:
            self._cache["\0self"] = (self.clock(), data)
        return data

    def search_notes(self, name: str, question: str) -> list[dict]:
        """`name`'s notes that fit the question - all of them if they ask what she was told to remember."""
        q = {"all": "1"} if ALL_NOTES.search(question or "") else {"q": str(question or "")[:500]}
        data = self._call(f"/api/people/{self._name(name)}/notes?{urllib.parse.urlencode(q)}", timeout=2.0)
        return (data.get("notes") or []) if isinstance(data, dict) else []

    def memories(self, name: str, about: str) -> list[dict] | None:
        """The notes and facts `name` may change ([{"key", "text"}]); None if piper-mind can't be reached."""
        data = self._call(f"/api/people/{self._name(name)}/memories?{urllib.parse.urlencode({'q': str(about or '')[:500]})}")
        return (data.get("memories") or []) if isinstance(data, dict) else None

    def change_memory(self, name: str, key: str, text: str = "") -> bool:
        """Rewrite one note or fact, or delete it (no text). Not spooled: she says if it didn't happen."""
        data = self._call(f"/api/people/{self._name(name)}/memory", {"key": key, "text": text})
        self.forget_cached(name)
        return bool(isinstance(data, dict) and data.get("ok"))

    def add_note(self, name: str, text: str, said: str = "") -> dict | None:
        """Keep a note. Returns it with its id, or None if it is only waiting in the spool."""
        path = f"/api/people/{self._name(name)}/notes"
        body = {"text": text, "said": said, "at": self.clock()}
        self.flush()
        data = self._call(path, body)
        self.forget_cached(name)
        if data is None:
            self._spool(path, body)
            return None
        return data.get("note") if isinstance(data, dict) else None

    def forget_cached(self, name: str):
        with self.lock:
            self._cache.pop(str(name).lower(), None)

    def next_question(self, name: str) -> dict | None:
        data = self._call(f"/api/people/{self._name(name)}/next_question", timeout=2.0)
        q = (data or {}).get("question") if isinstance(data, dict) else None
        return q if isinstance(q, dict) and q.get("id") and q.get("text") else None

    # ---- writing (spooled if piper-mind is away) ----------------------------------------------------
    def record_question(self, name: str, qid: int, outcome: str, answer: str = "", about: str = "person") -> bool:
        body = {"id": qid, "outcome": outcome, "answer": answer, "about": about,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(self.clock()))}
        return self._send(f"/api/people/{self._name(name)}/question", body)

    def send_conversation(self, payload: dict | None) -> bool:
        if not payload:
            return False
        return self._send("/api/conversations", payload)

    def send_visit(self, payload: dict | None) -> int | None:
        """As send_conversation, but returns the id piper-mind gave it (None: spooled, or nothing to keep)."""
        if not payload or not self.enabled:
            return None
        self.flush()
        r = self._call("/api/conversations", payload)
        if r is None:
            self._spool("/api/conversations", payload)
            return None
        return r.get("id") if isinstance(r, dict) else None

    def send_summary(self, cid: int, summary: dict, names=()) -> bool:
        """The summary of conversation `cid`. Not spooled: the nightly digest writes any that are missing."""
        r = self._call(f"/api/conversations/{int(cid)}/summary", summary)
        for n in names:                                    # so the next visit sees it
            self.forget_cached(n)
        return bool(isinstance(r, dict) and r.get("ok"))

    def forget(self, name: str) -> bool:
        self.forget_cached(name)
        path = f"/api/people/{self._name(name)}/forget"
        self.flush()                                       # older visits first, or they'd bring the person back
        data = self._call(path, {})
        if data is None and self.on:
            self._spool(path, {})                          # forgotten as soon as piper-mind is back
        return bool(isinstance(data, dict) and data.get("ok"))

    def _send(self, path: str, body: dict) -> bool:
        if not self.enabled:
            return False
        self.flush()                                       # what waited first, in order
        if self._call(path, body) is not None:
            return True
        self._spool(path, body)
        return False

    def _spool(self, path: str, body: dict):
        try:
            self.spool.mkdir(parents=True, exist_ok=True)
            self._seq += 1
            name = f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime(self.clock()))}-{self._seq:06d}.json"
            (self.spool / name).write_text(json.dumps({"path": path, "body": body}), encoding="utf-8")
        except OSError as e:
            print(f"[People] Can't spool to {self.spool}: {e} (this one is lost)")

    def flush(self) -> int:
        """Send what's waiting in the spool, oldest first; stops at the first failure."""
        if not self.on or not self.spool.is_dir():
            return 0
        sent = 0
        for f in sorted(self.spool.glob("*.json")):
            try:
                item = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                f.rename(f.with_suffix(".bad"))
                continue
            if self._call(item["path"], item["body"]) is None:
                break
            f.unlink(missing_ok=True)
            sent += 1
        return sent
