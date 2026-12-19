"""
Piper's free time - what she was offered each night, what she chose, what came of it, and what she said looking back.

    free = FreeStore(con)                       any sqlite3 connection to the memory database
    free.night("2026-12-20")                    that night's choice, or None
    free.choose(...)  free.save(...)  free.look_back(...)
    free.paused()  free.set_paused(True)        Steve's pause switch: no free time, nothing erased
    free.brief()                                for conversation: only what happened, never her stated reasons (the
                                                model sometimes explains a choice with things she can't have seen)

Nothing is ever overwritten but the state of the night itself; a choice stays as it was made.

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
History:
    1.0.0  2026-12-18  First version (ambitions design 0.3: nightly free time).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from datetime import date, datetime, timedelta, timezone

from piper_memory.schema import FREE_DDL, FREE_KINDS

JSON = ("options", "ref", "work")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FreeStore:
    def __init__(self, con: sqlite3.Connection, lock=None):
        self.db = con
        self.db.row_factory = sqlite3.Row
        self.lock = lock or threading.RLock()

    def create(self):
        """The table, if this database predates it (the research service's MemoryStore has it already)."""
        with self.lock:
            self.db.executescript(FREE_DDL)
        return self

    @staticmethod
    def _row(r) -> dict | None:
        return {k: json.loads(r[k]) if k in JSON else r[k] for k in r.keys()} if r else None

    def night(self, night: str) -> dict | None:
        return self._row(self.db.execute("SELECT * FROM free_choices WHERE night = ?", (night,)).fetchone())

    def recent(self, limit: int = 30) -> list[dict]:
        """Newest first."""
        return [self._row(r) for r in self.db.execute("SELECT * FROM free_choices ORDER BY night DESC LIMIT ?", (limit,))]

    def choose(self, night: str, options: list[dict], picked: int, why: str, thinking: str = "", model: str = "") -> dict:
        o = options[picked]
        if o["kind"] not in FREE_KINDS:
            raise ValueError(o["kind"])
        with self.lock, self.db:
            self.db.execute("INSERT INTO free_choices (night, options, picked, kind, text, subject, ref, why, thinking, model, chosen_at)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (night, json.dumps(options), picked, o["kind"], o["text"], o["subject"], json.dumps(o.get("ref") or {}),
                             why, thinking, model, now()))
        return self.night(night)

    def save(self, night: str, work: list[dict], status: str = "chosen"):
        """What has been done so far; status done | cut short ends the night."""
        with self.lock, self.db:
            self.db.execute("UPDATE free_choices SET work = ?, status = ?, ended_at = ? WHERE night = ?",
                            (json.dumps(work), status, None if status == "chosen" else now(), night))

    def look_back(self, night: str, came_of_it: str, again: str, again_why: str):
        with self.lock, self.db:
            self.db.execute("UPDATE free_choices SET came_of_it = ?, again = ?, again_why = ?, looked_back_at = ? WHERE night = ?",
                            (came_of_it, again if again in ("yes", "no", "unsure") else "unsure", again_why, now(), night))

    def would_return_to(self) -> list[dict]:
        """The subjects outside her topics that she last said she would choose again, newest first."""
        seen, out = set(), []
        for c in self.recent(200):
            if c["kind"] in ("new", "return") and c["looked_back_at"] and c["subject"] not in seen:
                seen.add(c["subject"])
                if c["again"] == "yes":
                    out.append(c)
        return out

    # ---- the pause switch ---------------------------------------------------------------------------
    def paused(self) -> bool:
        r = self.db.execute("SELECT kind FROM events WHERE kind IN ('free_time_paused', 'free_time_resumed')"
                            " ORDER BY id DESC LIMIT 1").fetchone()
        return bool(r) and r["kind"] == "free_time_paused"

    def set_paused(self, paused: bool):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events (ts, kind, data) VALUES (?, ?, '{}')",
                            (now(), "free_time_paused" if paused else "free_time_resumed"))

    # ---- for conversation ---------------------------------------------------------------------------
    def brief(self, today: date | None = None) -> dict | None:
        """{"last": {"when", "kind", "what", "found"}, "nights", "counts", "return_to"}, or None (paused, or nothing yet)."""
        if self.paused():
            return None
        today = today or date.today()
        rows = [c for c in self.recent(30) if c["status"] != "chosen" and c["night"] > (today - timedelta(days=30)).isoformat()]
        if not rows:
            return None
        c = rows[0]
        found = c["came_of_it"] or " ".join(w["answer"] for w in c["work"] if w.get("answer"))
        return {"last": {"when": "last night" if c["night"] == today.isoformat() else f"on the night of {c['night']}", "kind": c["kind"],
                         "what": c["subject"], "found": found[:400]},
                "nights": len(rows), "counts": dict(Counter(x["kind"] for x in rows)),
                "return_to": [x["subject"] for x in self.would_return_to()][:3]}
