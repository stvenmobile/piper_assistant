"""
Piper herself - what Steve tells her about herself, and the brief of her own research.

    me = SelfStore(con)                         any sqlite3 connection to the memory database
    me.next_question(bank)                      her question about herself for Steve, or None (one a day)
    me.record_question(qid, outcome, answer, asked_of)
    me.facts()  me.add_fact(...)  me.confirm_fact(id)  me.delete_fact(id)
    me.context()                                for conversation: her facts, her research brief, her life
    research_brief(con)                         topics in progress (with her position), deeply explored,
                                                the mastery candidate, last night in a sentence, and the
                                                conclusions of hers that later evidence weakened (changed_mind)

The rest of what she knows about herself - her body, models, schedule - the Orin reads from its own
systems (piper_brain/self_model.py); none of it is stored.

Version 1.4.0 - created 2026-12-01, last modified 2026-12-24
History:
    1.4.0  2026-12-24  A position that changed in the last two weeks says so in her brief, with why (view_changed, from
                       revisions); a fact about her that replaced another says since when and what it was before.
    1.3.0  2026-12-19  research_brief: changed_mind - how many of her insights later evidence weakened or dropped, and
                       the two most recent. Seen 2026-12-18: asked what she had changed her mind about, she said
                       "nothing yet", with 21 weakened insights in her database.
    1.2.0  2026-12-18  research_brief: her free time (free_store.py).
    1.1.0  2026-12-18  research_brief: what changed in her code, from her last weekly review (under 8 days old).
    1.0.0  2026-12-01  First version (self design 0.2).
"""
from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from piper_memory.free_store import FreeStore
from piper_memory.people import replaced_note
from piper_memory.schema import CURRENT_STATUS, PEOPLE_DDL, SELF_CATEGORIES

OUTCOMES = ("answered", "declined")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def first_sentence(text: str, limit: int = 180) -> str:
    text = " ".join(str(text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + "..."


def research_brief(con: sqlite3.Connection) -> dict:
    """What Piper has been studying, from her topics and remarks (the same tables the dashboard shows)."""
    con.row_factory = sqlite3.Row
    out = {"in_progress": [], "deeply_explored": [], "mastery_candidate": None, "overnight": None, "code_changes": None,
           "free_time": None, "changed_mind": None}
    try:
        topics = con.execute("SELECT id, name, status, stage, mastery FROM topics ORDER BY id").fetchall()
    except sqlite3.OperationalError:                       # a database without research
        return out
    for t in topics:
        if t["status"] == "explored":
            out["deeply_explored"].append(t["name"])
            continue
        if t["status"] not in CURRENT_STATUS:
            continue
        pos = con.execute("SELECT text FROM remarks WHERE topic_id = ? AND kind = 'position' AND superseded_by IS NULL"
                          " ORDER BY id DESC LIMIT 1", (t["id"],)).fetchone()
        out["in_progress"].append({"name": t["name"], "status": t["status"], "stage": t["stage"],
                                   "position": (first_sentence(pos["text"]) + view_changed(con, t["id"])) if pos else ""})
        if t["mastery"] == "candidate":
            out["mastery_candidate"] = t["name"]
    out["changed_mind"] = changed_mind(con)
    try:
        out["free_time"] = FreeStore(con).brief()
    except sqlite3.OperationalError:                       # a database from before schema v10
        pass
    for kind, fresh in (("overnight", timedelta(hours=36)), ("code_changes", timedelta(days=8))):
        row = con.execute("SELECT text, written_at FROM remarks WHERE topic_id IS NULL AND kind = ?"
                          " AND superseded_by IS NULL ORDER BY id DESC LIMIT 1", (kind,)).fetchone()
        if row:
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(row["written_at"])
            except ValueError:
                age = timedelta(days=99)
            if age < fresh:
                out[kind] = first_sentence(row["text"], 300) if kind == "overnight" else " ".join(row["text"].split())[:320]
    return out


def view_changed(con: sqlite3.Connection, topic_id: int, days: int = 14) -> str:
    """" (I changed my view on 22 Dec: ...)" when her position on a topic changed in the last `days` days, else ""."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    try:
        row = con.execute("SELECT ts, why FROM revisions WHERE item = 'position' AND item_id = ? AND ts >= ? AND why != ''"
                          " ORDER BY id DESC LIMIT 1", (topic_id, since)).fetchone()
    except sqlite3.OperationalError:                       # a database from before schema v11
        return ""
    if not row:
        return ""
    when = datetime.fromisoformat(row["ts"]).astimezone()
    return f" (I changed my view on {when.day} {when:%b}: {first_sentence(row['why'], 160)})"


def changed_mind(con: sqlite3.Connection, recent: int = 2) -> dict | None:
    """Her conclusions that later evidence weakened or dropped: how many, and the most recent (with their topic).
    None when there are none."""
    try:
        n = con.execute("SELECT COUNT(*) FROM insights WHERE status IN ('weakened', 'dropped')").fetchone()[0]
        if not n:
            return None
        rows = con.execute("SELECT i.statement, i.status, t.name AS topic FROM insights i LEFT JOIN topics t ON t.id = i.topic_id"
                           " WHERE i.status IN ('weakened', 'dropped') ORDER BY i.updated_at DESC, i.id DESC LIMIT ?",
                           (recent,)).fetchall()
    except sqlite3.OperationalError:                       # a database without research
        return None
    return {"count": n, "recent": [{"statement": first_sentence(r["statement"], 160), "status": r["status"],
                                    "topic": r["topic"] or ""} for r in rows]}


class SelfStore:
    def __init__(self, con: sqlite3.Connection, lock=None):
        self.db = con
        self.db.row_factory = sqlite3.Row
        self.lock = lock or threading.RLock()
        with self.lock:
            self.db.executescript(PEOPLE_DDL)          # the tables, if this database predates them

    # ---- her questions about herself (asked only of Steve) ------------------------------------------
    def seed_questions(self, bank: list[dict]) -> int:
        n = 0
        with self.lock, self.db:
            for seq, q in enumerate(bank):
                n += self.db.execute("INSERT OR IGNORE INTO self_questions (key, text, seq, created_at) VALUES (?, ?, ?, ?)",
                                     (q["key"], q["text"], seq, now())).rowcount
        return n

    def last_asked(self) -> datetime | None:
        r = self.db.execute("SELECT MAX(asked_at) AS t FROM self_questions").fetchone()
        return datetime.fromisoformat(r["t"]) if r and r["t"] else None

    def next_question(self, bank: list[dict] | None = None, min_hours: float = 24, at: datetime | None = None) -> dict | None:
        """The next open question about herself, if none was asked in the last `min_hours`."""
        at = at or datetime.now(timezone.utc)
        if bank:
            self.seed_questions(bank)
        last = self.last_asked()
        if last and at - last < timedelta(hours=min_hours):
            return None
        r = self.db.execute("SELECT id, key, text FROM self_questions WHERE status = 'open' ORDER BY seq, id LIMIT 1").fetchone()
        return {**dict(r), "about": "self"} if r else None

    def record_question(self, qid: int, outcome: str, answer: str = "", asked_of: str = "", at: str | None = None) -> bool:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        answer = " ".join(str(answer or "").split())[:2000]
        with self.lock, self.db:
            return self.db.execute("UPDATE self_questions SET status = ?, asked_at = ?, asked_of = ?, answer = ? WHERE id = ?",
                                   (outcome, at or now(), asked_of, answer if outcome == "answered" else "", qid)).rowcount > 0

    def questions(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM self_questions ORDER BY seq, id")]

    def retire_question(self, qid: int) -> bool:
        with self.lock, self.db:
            return self.db.execute("UPDATE self_questions SET status = 'retired' WHERE id = ? AND status = 'open'",
                                   (qid,)).rowcount > 0

    # ---- facts about herself ------------------------------------------------------------------------
    def facts(self, current_only: bool = True) -> list[dict]:
        sql = "SELECT * FROM self_facts" + (" WHERE superseded_by IS NULL" if current_only else "")
        return [dict(r) for r in self.db.execute(sql + " ORDER BY category, confirmed_at DESC")]

    def fact(self, fid) -> dict | None:
        r = self.db.execute("SELECT * FROM self_facts WHERE id = ?", (fid,)).fetchone()
        return dict(r) if r else None

    def add_fact(self, text: str, category: str, told_by: str = "", conversation_id: int | None = None,
                 replaces: int | None = None, at: str | None = None) -> int:
        if category not in SELF_CATEGORIES:
            raise ValueError(f"category must be one of {SELF_CATEGORIES}")
        text = " ".join(str(text).split())[:400]
        if not text:
            raise ValueError("empty fact")
        at = at or now()
        with self.lock, self.db:
            fid = self.db.execute("INSERT INTO self_facts (text, category, told_by, created_at, confirmed_at, conversation_id)"
                                  " VALUES (?, ?, ?, ?, ?, ?)", (text, category, told_by, at, at, conversation_id)).lastrowid
            if replaces:
                self.db.execute("UPDATE self_facts SET superseded_by = ? WHERE id = ?", (fid, replaces))
        return fid

    def confirm_fact(self, fid: int, at: str | None = None):
        with self.lock, self.db:
            self.db.execute("UPDATE self_facts SET times = times + 1, confirmed_at = ? WHERE id = ?", (at or now(), fid))

    def same_fact(self, text: str) -> dict | None:
        low = " ".join(text.lower().split())
        for f in self.facts():
            if " ".join(f["text"].lower().split()) == low:
                return f
        return None

    def delete_fact(self, fid: int) -> bool:
        with self.lock, self.db:
            self.db.execute("UPDATE self_facts SET superseded_by = NULL WHERE superseded_by = ?", (fid,))
            return self.db.execute("DELETE FROM self_facts WHERE id = ?", (fid,)).rowcount > 0

    # ---- for conversation ---------------------------------------------------------------------------
    def context(self) -> dict:
        """What piper-mind knows about Piper: Steve's facts, her research brief, her life so far."""
        life = {}
        try:
            r = self.db.execute("SELECT COUNT(*) AS n, MIN(started_at) AS first FROM conversations").fetchone()
            life = {"people_known": self.db.execute("SELECT COUNT(*) FROM people").fetchone()[0],
                    "conversations": r["n"], "first_conversation": r["first"]}
        except sqlite3.OperationalError:
            pass
        return {"facts": [{"text": f["text"] + replaced_note(self.db, "self_facts", f), "category": f["category"]}
                          for f in self.facts()],
                "research": research_brief(self.db), "life": life}
