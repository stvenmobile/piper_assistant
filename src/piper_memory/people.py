"""
The people Piper knows - her most important research topic, whose source is her own conversations.

    people = People(con)                          any sqlite3 connection to the memory database (the
                                                  research service's, or a short-lived one of the
                                                  dashboard's); the tables are created if missing
    people.add_conversation(payload)              a finished visit, sent by the Orin
    people.next_question(name, bank)              the one question for this visit (or None)
    people.record_question(name, qid, outcome, answer)
    people.context(name)                          what conversation gets: portrait, facts, interests,
                                                  what they talked about last time
    people.forget(name)                           everything about them, gone (their lines redacted
                                                  from shared conversations)

The digest that turns conversations into facts is piper_research/people_digest.py (it needs the model).

Rules kept here, whoever writes:
  * facts only in FACT_CATEGORIES; nothing else is stored (people_digest.py also filters)
  * the one question: at most once per ask_min_hours per person; each two declines in a row double
    the wait; a question answered or declined is never asked again
  * a person is created when Piper first hears from them; the starter questions are seeded then

Version 1.4.0 - created 2026-12-01, last modified 2026-12-24
History:
    1.4.0  2026-12-24  context(): a fact that replaced another in the last 90 days says so ("since 3 Dec; before: ..."), so
                       Piper knows what changed and when (replaced_note, also used for facts about herself).
    1.3.0  2026-12-16  Notes: what someone asked her to remember (add_note, notes, search_notes), and changing or
                       deleting one memory by its key (memories, change_memory) - piper_skills/remember.py.
    1.2.0  2026-12-15  Visit summaries: set_summary, unsummarized, visits; context() carries them, and quotes the last
                       talk only while it has no summary. SENSITIVE moved here from people_digest.py.
    1.1.0  2026-12-01  visit_due / last_question_at / mark_asked: the owner's questions alternate between
                       about him and about Piper herself (piper_dashboard/api.next_question).
    1.0.0  2026-12-01  First version (people design 0.2, phase 1).
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from piper_memory.schema import FACT_CATEGORIES, FACT_KINDS, PEOPLE_DDL, QUESTION_STATUS

MAX_TURNS = 400                 # a conversation keeps at most this many lines
MAX_TEXT = 2000                 # ... each at most this long
OUTCOMES = ("answered", "declined")
CONTEXT_NOTES = 12              # this many of the newest notes are always in the prompt; others are searched for
STOP = frozenset("a an and are about at be can could did do does for from had has have he her his how i if in is it its me my "
                 "of on or our please she so tell that the their them they this to us was we were what when where which who "
                 "why will with would you your remember forget know piper wrong right not no don".split())
OPEN_DAYS = 7                   # something left open is mentioned this long, and only from the last two visits

# a fact mentioning any of these is never stored, whatever the model says
SENSITIVE = re.compile(
    r"\b(health|ill|illness|sick|disease|diagnos\w*|doctor|hospital|medic\w*|surgery|therap\w*|pregnan\w*|"
    r"depress\w*|anxiety|disorder|disab\w*|allerg\w*|weight|diet\w*|"
    r"money|salary|income|wage|debt|loan|mortgage|rent|bank|savings|afford|broke|"
    r"girlfriend|boyfriend|wife|husband|partner|dating|divorc\w*|married|marriage|crush|sex\w*|"
    r"relig\w*|church|mosque|synagogue|pray\w*|god|faith|politic\w*|vote\w*|election|"
    r"democrat\w*|republican\w*|password|address|phone number|lives at|school name|social security|"
    r"police|arrest\w*|crime|drugs?|alcohol|drunk)\b", re.IGNORECASE)

# ... and for a note, which is kept whatever it is about, also these make it private
NOTE_PRIVATE = re.compile(SENSITIVE.pattern + r"|\b(?:dr|dentist|clinic|appointment|blood|cancer|diabet\w*|insulin|pills?|dose|"
                          r"prescri\w*|symptom\w*|pain|test results?|psych\w*|counsel\w*|tax(?:es)?|owes?|paid|pays?|invest\w*|"
                          r"lawyer|court|gay|lesbian|secret|private|confidential)\b", re.IGNORECASE)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def replaced_note(db: sqlite3.Connection, table: str, fact: dict, days: int = 90) -> str:
    """" (since 3 Dec; before: <old fact>)" for a fact that replaced another in the last `days` days, else "" - or, when it
    corrected a mistake ("that's wrong, it's ..."), " (corrected on 3 Dec; it had been noted wrongly)".
    table: person_facts or self_facts (both keep the old fact, with superseded_by pointing at the new one)."""
    if not fact.get("created_at") or fact["created_at"] < (datetime.now(timezone.utc) - timedelta(days=days)).isoformat():
        return ""
    old = db.execute(f"SELECT text FROM {table} WHERE superseded_by = ? ORDER BY id DESC LIMIT 1", (fact["id"],)).fetchone()
    if not old:
        return ""
    when = datetime.fromisoformat(fact["created_at"]).astimezone()
    try:
        corrected = db.execute("SELECT 1 FROM revisions WHERE item = ? AND item_id = ? AND change = 'corrected'",
                               (table[:-1], fact["id"])).fetchone()
    except sqlite3.OperationalError:
        corrected = None
    if corrected:                                   # the old one was a mistake: don't present it as their past
        return f" (corrected on {when.day} {when:%b}; it had been noted wrongly)"
    return f" (since {when.day} {when:%b}; before: {old[0]})"


def _iso(t) -> str:
    """A time from the Orin: epoch seconds or ISO text -> ISO UTC."""
    if isinstance(t, (int, float)):
        return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
    try:
        d = datetime.fromisoformat(str(t))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")
    except ValueError:
        return now()


def clean_name(name) -> str:
    return " ".join(str(name or "").split())[:40]


def load_bank(path) -> list[dict]:
    """The starter questions (people_questions.yaml): [{"key", "text", "when": first | later}], in
    asking order - first-meeting questions first."""
    import yaml
    p = Path(path)
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = []
    for when in ("first", "later"):
        for q in data.get(when) or []:
            if isinstance(q, dict) and q.get("key") and q.get("text"):
                out.append({"key": str(q["key"]), "text": " ".join(str(q["text"]).split()), "when": when})
    return out


def _blob(v):
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def _vec(b):
    return None if b is None else np.frombuffer(b, dtype=np.float32)


class People:
    def __init__(self, con: sqlite3.Connection, embedder=None, lock=None):
        self.db = con
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder
        self.lock = lock or threading.RLock()
        with self.lock:
            self.db.executescript(PEOPLE_DDL)        # the tables, if this database predates them

    @classmethod
    def open(cls, path, embedder=None) -> "People":
        """A short-lived writer of its own (the dashboard: its main store is read-only)."""
        con = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
        con.execute("PRAGMA foreign_keys=ON")
        return cls(con, embedder)

    def close(self):
        self.db.close()

    def _embed(self, text: str):
        if self.embedder is None:
            return None
        try:
            return self.embedder.embed([text])[0]
        except Exception:                            # no embedder: stored unembedded
            return None

    # ---- people -----------------------------------------------------------------------------------
    def get(self, name) -> dict | None:
        row = self.db.execute("SELECT * FROM people WHERE name = ?", (clean_name(name),)).fetchone()
        return dict(row) if row else None

    def person(self, name, bank: list[dict] | None = None, at: str | None = None) -> dict:
        """The person called `name`, created (with the starter questions) if new."""
        name = clean_name(name)
        if not name:
            raise ValueError("a person needs a name")
        p = self.get(name)
        if p:
            return p
        with self.lock, self.db:
            pid = self.db.execute("INSERT INTO people (name, first_met) VALUES (?, ?)", (name, at or now())).lastrowid
        self.seed_questions(pid, bank or [])
        return self.get(name)

    def all(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT p.*, (SELECT COUNT(*) FROM person_facts f WHERE f.person_id = p.id AND f.superseded_by IS NULL) AS facts,"
            " (SELECT COUNT(*) FROM person_questions q WHERE q.person_id = p.id AND q.status = 'open') AS open_questions"
            " FROM people p ORDER BY p.last_seen DESC, p.name").fetchall()
        return [dict(r) for r in rows]

    def seed_questions(self, person_id: int, bank: list[dict]) -> int:
        """Add any starter questions this person doesn't have yet (a new one in the bank reaches
        everyone); existing ones keep their status."""
        n = 0
        with self.lock, self.db:
            for seq, q in enumerate(bank):
                n += self.db.execute(
                    "INSERT OR IGNORE INTO person_questions (person_id, key, text, origin, seq, created_at)"
                    " VALUES (?, ?, ?, 'starter', ?, ?)", (person_id, q["key"], q["text"], seq, now())).rowcount
        return n

    # ---- conversations ----------------------------------------------------------------------------
    def add_conversation(self, payload: dict, bank: list[dict] | None = None) -> int | None:
        """A finished visit from the Orin: {"started_at", "ended_at", "turns": [{"who", "role", "text", "t"}],
        "question": {...}}. People who spoke are created / marked seen. Returns its id, or None if
        nobody but Piper spoke. A visit sent twice (spooled and resent) is stored once."""
        turns = []
        for t in (payload.get("turns") or [])[:MAX_TURNS]:
            text = " ".join(str(t.get("text", "")).split())[:MAX_TEXT]
            role = "piper" if t.get("role") == "piper" else "person"
            who = "Piper" if role == "piper" else clean_name(t.get("who"))
            if text and who:
                turns.append({"who": who, "role": role, "text": text, "t": _iso(t.get("t", 0))})
        names = []
        for t in turns:
            if t["role"] == "person" and t["who"].lower() != "someone" and t["who"] not in names:
                names.append(t["who"])
        if not names:
            return None
        start = _iso(payload.get("started_at") or turns[0]["t"])
        end = _iso(payload.get("ended_at") or turns[-1]["t"])
        q = payload.get("question") or {}
        with self.lock:
            dup = self.db.execute("SELECT id FROM conversations WHERE started_at = ? AND people = ?",
                                  (start, json.dumps(names))).fetchone()
            if dup:
                return dup["id"]
            for n in names:
                p = self.person(n, bank, at=start)
                with self.db:
                    self.db.execute("UPDATE people SET last_seen = MAX(COALESCE(last_seen, ''), ?), visits = visits + 1"
                                    " WHERE id = ?", (end, p["id"]))
            with self.db:
                return self.db.execute(
                    "INSERT INTO conversations (started_at, ended_at, people, turns, question, received_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (start, end, json.dumps(names), json.dumps(turns), json.dumps(q), now())).lastrowid

    def conversations(self, name: str | None = None, limit: int = 20) -> list[dict]:
        rows = self.db.execute("SELECT * FROM conversations ORDER BY started_at DESC LIMIT ?", (limit * 5 if name else limit,))
        out = []
        for r in rows:
            c = {**dict(r), "people": json.loads(r["people"]), "turns": json.loads(r["turns"]),
                 "question": json.loads(r["question"]), "digest": json.loads(r["digest"]),
                 "summary": self.summary(r["id"])}
            if name and clean_name(name).lower() not in (n.lower() for n in c["people"]):
                continue
            out.append(c)
            if len(out) >= limit:
                break
        return out

    def undigested(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT id FROM conversations WHERE digested_at IS NULL ORDER BY started_at LIMIT ?", (limit,))
        ids = [r["id"] for r in rows]
        return [c for c in (self.conversation(i) for i in ids) if c]

    def conversation(self, cid: int) -> dict | None:
        r = self.db.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        if not r:
            return None
        return {**dict(r), "people": json.loads(r["people"]), "turns": json.loads(r["turns"]),
                "question": json.loads(r["question"]), "digest": json.loads(r["digest"])}

    def mark_digested(self, cid: int, done: bool = True, **info):
        cur = self.conversation(cid)
        if not cur:
            return
        digest = {**cur["digest"], **info}
        with self.lock, self.db:
            self.db.execute("UPDATE conversations SET digested_at = ?, digest = ? WHERE id = ?",
                            (now() if done else None, json.dumps(digest), cid))

    # ---- visit summaries (visit_summary.py) --------------------------------------------------------
    def set_summary(self, cid: int, summary: dict, made_by: str = "") -> bool:
        """Store a visit's summary (cleaned again here, whoever wrote it). False if there is no such visit."""
        from piper_memory.visit_summary import clean
        if not self.db.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,)).fetchone():
            return False
        s = clean(summary)
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO visit_summaries (conversation_id, summary, piper_said, open, made_by,"
                            " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (cid, s["summary"], s["piper_said"], json.dumps(s["open"]), str(made_by)[:60], now()))
        return True

    def summary(self, cid: int) -> dict | None:
        """None: not written yet. An empty "summary": nothing to remember."""
        r = self.db.execute("SELECT * FROM visit_summaries WHERE conversation_id = ?", (cid,)).fetchone()
        return {"summary": r["summary"], "piper_said": r["piper_said"], "open": json.loads(r["open"])} if r else None

    def unsummarized(self, days: float = 7, limit: int = 20) -> list[dict]:
        """Recent visits worth a summary that have none, newest first."""
        from piper_memory.visit_summary import worth_summarizing
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        ids = [r["id"] for r in self.db.execute(
            "SELECT id FROM conversations WHERE started_at >= ? AND id NOT IN (SELECT conversation_id FROM visit_summaries)"
            " ORDER BY started_at DESC", (since,))]
        return [c for c in (self.conversation(i) for i in ids) if c and worth_summarizing(c["turns"])][:limit]

    def visits(self, name, days: float = 30, limit: int = 8) -> list[dict]:
        """The last summarized visits with `name`, newest first: [{"when", "summary", "piper_said", "open", "with"}]."""
        low, at, out = clean_name(name).lower(), datetime.now(timezone.utc), []
        since = (at - timedelta(days=days)).isoformat(timespec="seconds")
        for r in self.db.execute("SELECT c.started_at, c.people, s.* FROM visit_summaries s JOIN conversations c"
                                 " ON c.id = s.conversation_id WHERE s.summary != '' AND c.started_at >= ?"
                                 " ORDER BY c.started_at DESC", (since,)):
            names = json.loads(r["people"])
            if low not in (n.lower() for n in names):
                continue
            fresh = len(out) < 2 and at - datetime.fromisoformat(r["started_at"]) <= timedelta(days=OPEN_DAYS)
            out.append({"when": r["started_at"], "summary": r["summary"], "piper_said": r["piper_said"],
                        "open": json.loads(r["open"]) if fresh else [], "with": [n for n in names if n.lower() != low]})
            if len(out) >= limit:
                break
        return out

    # ---- the one question per visit ---------------------------------------------------------------
    def next_question(self, name, bank: list[dict] | None = None, ask_min_hours: float = 12,
                      at: datetime | None = None) -> dict | None:
        """The question to ask `name` on this visit, or None (asked too recently, or nothing left).
        Someone not met yet gets created (they are being met right now)."""
        at = at or datetime.now(timezone.utc)
        p = self.person(name, bank)
        if bank:
            self.seed_questions(p["id"], bank)       # questions added to the bank since
        if not self.visit_due(name, ask_min_hours, at):
            return None
        row = self.db.execute("SELECT id, key, text FROM person_questions WHERE person_id = ? AND status = 'open'"
                              " ORDER BY seq, id LIMIT 1", (p["id"],)).fetchone()
        return dict(row) if row else None

    def visit_due(self, name, ask_min_hours: float = 12, at: datetime | None = None) -> bool:
        """May Piper ask `name` a question on this visit (about them or about herself)?"""
        at = at or datetime.now(timezone.utc)
        p = self.get(name)
        if not p or not p["last_asked"]:
            return True
        wait = ask_min_hours * (2 ** (p["declines_in_row"] // 2))        # each 2 declines double the wait
        return at - datetime.fromisoformat(p["last_asked"]) >= timedelta(hours=wait)

    def last_question_at(self, name) -> datetime | None:
        """When Piper last asked `name` a question about THEM."""
        p = self.get(name)
        if not p:
            return None
        r = self.db.execute("SELECT MAX(asked_at) AS t FROM person_questions WHERE person_id = ?", (p["id"],)).fetchone()
        return datetime.fromisoformat(r["t"]) if r and r["t"] else None

    def mark_asked(self, name, at: str | None = None):
        """A question about Piper herself was asked on this visit: it counts as the visit's question."""
        with self.lock, self.db:
            self.db.execute("UPDATE people SET last_asked = ? WHERE name = ?", (at or now(), clean_name(name)))

    def record_question(self, name, question_id: int, outcome: str, answer: str = "", at: str | None = None) -> bool:
        """What happened when Piper asked: answered (with the answer) or declined (silence, "not now",
        a change of subject). Either way it isn't asked again."""
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        p = self.get(name)
        if not p:
            return False
        at = at or now()
        answer = " ".join(str(answer or "").split())[:MAX_TEXT]
        with self.lock, self.db:
            n = self.db.execute("UPDATE person_questions SET status = ?, asked_at = ?, answer = ? WHERE id = ? AND person_id = ?",
                                (outcome, at, answer if outcome == "answered" else "", question_id, p["id"])).rowcount
            if not n:
                return False
            if outcome == "answered":
                self.db.execute("UPDATE people SET last_asked = ?, asked = asked + 1, answered = answered + 1,"
                                " declines_in_row = 0 WHERE id = ?", (at, p["id"]))
            else:
                self.db.execute("UPDATE people SET last_asked = ?, asked = asked + 1, declines_in_row = declines_in_row + 1"
                                " WHERE id = ?", (at, p["id"]))
        return True

    def questions(self, name) -> list[dict]:
        p = self.get(name)
        if not p:
            return []
        return [dict(r) for r in self.db.execute("SELECT * FROM person_questions WHERE person_id = ? ORDER BY seq, id", (p["id"],))]

    def retire_question(self, question_id: int) -> bool:
        with self.lock, self.db:
            return self.db.execute("UPDATE person_questions SET status = 'retired' WHERE id = ? AND status = 'open'",
                                   (question_id,)).rowcount > 0

    # ---- facts ------------------------------------------------------------------------------------
    def facts(self, name, current_only: bool = True) -> list[dict]:
        p = self.get(name)
        if not p:
            return []
        sql = "SELECT * FROM person_facts WHERE person_id = ?" + (" AND superseded_by IS NULL" if current_only else "")
        rows = self.db.execute(sql + " ORDER BY confirmed_at DESC, id DESC", (p["id"],)).fetchall()
        return [{k: r[k] for k in r.keys() if k != "embedding"} for r in rows]

    def add_fact(self, name, text: str, category: str, kind: str = "stated", confidence: float | None = None,
                 conversation_id: int | None = None, replaces: int | None = None, at: str | None = None) -> int:
        """Store one fact about `name`. replaces: the id of a fact it updates (that one is superseded)."""
        if category not in FACT_CATEGORIES:
            raise ValueError(f"category must be one of {FACT_CATEGORIES}")
        if kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}")
        text = " ".join(str(text).split())[:500]
        if not text:
            raise ValueError("empty fact")
        p = self.person(name)
        at = at or now()
        conf = confidence if confidence is not None else (0.9 if kind == "stated" else 0.6)
        vec = self._embed(text)
        with self.lock, self.db:
            fid = self.db.execute(
                "INSERT INTO person_facts (person_id, text, kind, category, confidence, created_at, confirmed_at,"
                " conversation_id, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (p["id"], text, kind, category, conf, at, at, conversation_id, _blob(vec))).lastrowid
            if replaces:
                self.db.execute("UPDATE person_facts SET superseded_by = ? WHERE id = ? AND person_id = ?",
                                (fid, replaces, p["id"]))
        return fid

    def confirm_fact(self, fact_id: int, at: str | None = None):
        with self.lock, self.db:
            self.db.execute("UPDATE person_facts SET times = times + 1, confirmed_at = ? WHERE id = ?", (at or now(), fact_id))

    def similar_fact(self, name, text: str, min_score: float = 0.92, kind: str | None = None) -> dict | None:
        """A current fact about `name` that says the same thing (by embedding), or None."""
        v = self._embed(text)
        if v is None:
            low = " ".join(text.lower().split())
            for f in self.facts(name):
                if " ".join(f["text"].lower().split()) == low and (kind is None or f["kind"] == kind):
                    return f
            return None
        p = self.get(name)
        if not p:
            return None
        best, score = None, min_score
        for r in self.db.execute("SELECT id, kind, embedding FROM person_facts WHERE person_id = ? AND superseded_by IS NULL"
                                 " AND embedding IS NOT NULL", (p["id"],)):
            if kind and r["kind"] != kind:
                continue
            s = float(np.dot(_vec(r["embedding"]), v))
            if s >= score:
                best, score = r["id"], s
        return self.fact(best) if best else None

    def fact(self, fact_id) -> dict | None:
        r = self.db.execute("SELECT * FROM person_facts WHERE id = ?", (fact_id,)).fetchone()
        return {k: r[k] for k in r.keys() if k != "embedding"} if r else None

    def delete_fact(self, fact_id: int) -> bool:
        with self.lock, self.db:
            self.db.execute("UPDATE person_facts SET superseded_by = NULL WHERE superseded_by = ?", (fact_id,))
            return self.db.execute("DELETE FROM person_facts WHERE id = ?", (fact_id,)).rowcount > 0

    # ---- notes: what they asked her to remember ---------------------------------------------------------
    @staticmethod
    def _note(r) -> dict:
        return {"id": r["id"], "text": r["text"], "private": bool(r["private"]), "created_at": r["created_at"]}

    def add_note(self, name, text: str, said: str = "", at: str | None = None) -> dict | None:
        """Keep a note for `name`; the same words again are the same note."""
        text = " ".join(str(text or "").split())[:500]
        if not text or not clean_name(name):
            return None
        p, at = self.person(name), _iso(at) if at else now()
        with self.lock, self.db:
            r = self.db.execute("SELECT id FROM person_notes WHERE person_id = ? AND text = ? COLLATE NOCASE",
                                (p["id"], text)).fetchone()
            nid = r["id"] if r else self.db.execute(
                "INSERT INTO person_notes (person_id, text, said, private, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (p["id"], text, " ".join(str(said or "").split())[:1000], int(bool(NOTE_PRIVATE.search(text))), at, at)).lastrowid
        return self._note(self.db.execute("SELECT * FROM person_notes WHERE id = ?", (nid,)).fetchone())

    def notes(self, name, private: bool = True, limit: int = 500) -> list[dict]:
        """`name`'s notes, newest first."""
        p = self.get(name)
        return [self._note(r) for r in self.db.execute(
            "SELECT * FROM person_notes WHERE person_id = ?" + ("" if private else " AND private = 0")
            + " ORDER BY updated_at DESC, id DESC LIMIT ?", (p["id"], limit))] if p else []

    def search_notes(self, name, question: str, limit: int = 8) -> list[dict]:
        """`name`'s notes that share words with `question` (any form: "keys" finds "key"), best first; private ones too."""
        p = self.get(name)
        words = [w for w in dict.fromkeys(re.findall(r"[^\W_]+", str(question or "").lower())) if len(w) > 1 and w not in STOP]
        if not p or not words:
            return []
        return [self._note(r) for r in self.db.execute(
            "SELECT n.* FROM person_notes_fts f JOIN person_notes n ON n.id = f.rowid WHERE person_notes_fts MATCH ?"
            " AND n.person_id = ? ORDER BY f.rank LIMIT ?", (" OR ".join(f'"{w}"' for w in words[:30]), p["id"], limit))]

    def memories(self, name, about: str = "", limit: int = 40) -> list[dict]:
        """What `name` can ask to change: [{"key": "n12" (note) | "f3" (fact), "text"}] - those that fit `about` first."""
        notes = {n["id"]: n for n in self.search_notes(name, about, limit // 2) + self.notes(name, limit=limit // 2)}
        out = [{"key": f"n{n['id']}", "text": n["text"]} for n in notes.values()]
        return (out + [{"key": f"f{f['id']}", "text": f["text"]} for f in self.facts(name)])[:limit * 2]

    def change_memory(self, name, key: str, text: str = "") -> bool:
        """Rewrite one of `name`'s own notes or facts, or delete it (no text). A changed fact also clears the portrait,
        which may repeat it; the nightly digest writes a new one."""
        p, m = self.get(name), re.fullmatch(r"([nf])(\d+)", str(key or ""))
        text = " ".join(str(text or "").split())[:500]
        if not p or not m:
            return False
        mid = int(m.group(2))
        if m.group(1) == "n":
            with self.lock, self.db:
                if not text:
                    return self.db.execute("DELETE FROM person_notes WHERE id = ? AND person_id = ?", (mid, p["id"])).rowcount > 0
                return self.db.execute("UPDATE person_notes SET text = ?, private = ?, updated_at = ? WHERE id = ? AND person_id = ?",
                                       (text, int(bool(NOTE_PRIVATE.search(text))), now(), mid, p["id"])).rowcount > 0
        f = self.fact(mid)
        if not f or f["person_id"] != p["id"] or f["superseded_by"]:
            return False
        if text:
            new = self.add_fact(name, text, f["category"], f["kind"], replaces=mid)
            try:                                    # a correction, not a change in their life (replaced_note says so)
                with self.lock, self.db:
                    self.db.execute("INSERT INTO revisions (ts, item, item_id, change, before, after, why, by)"
                                    " VALUES (?, 'person_fact', ?, 'corrected', ?, ?, 'they said it was wrong', ?)",
                                    (now(), new, f["text"], text, p["name"]))
            except sqlite3.OperationalError:        # a database from before schema v11
                pass
        else:                                       # and what it had replaced: "forget it" doesn't bring the old one back
            with self.lock, self.db:
                self.db.execute("WITH RECURSIVE old(id) AS (SELECT ? UNION SELECT pf.id FROM person_facts pf JOIN old"
                                " ON pf.superseded_by = old.id) DELETE FROM person_facts WHERE id IN (SELECT id FROM old)", (mid,))
        with self.lock, self.db:
            self.db.execute("UPDATE people SET portrait = '' WHERE id = ?", (p["id"],))
        return True

    def set_portrait(self, name, text: str):
        with self.lock, self.db:
            self.db.execute("UPDATE people SET portrait = ?, portrait_at = ? WHERE name = ?",
                            (" ".join(str(text).split())[:800], now(), clean_name(name)))

    # ---- for conversation -------------------------------------------------------------------------
    def context(self, name, max_facts: int = 8, summary_days: float = 30) -> dict | None:
        """What Piper knows about `name`, for the conversation prompt: the portrait, the most recently
        confirmed stated facts, what they often ask about, the summaries of their last visits - and, while the last real visit has no
        summary yet, the first things they said in it."""
        p = self.get(name)
        if not p:
            return None
        facts = self.facts(name)
        notes = self.notes(name, private=False, limit=CONTEXT_NOTES)
        total = self.db.execute("SELECT COUNT(*) FROM person_notes WHERE person_id = ?", (p["id"],)).fetchone()[0]
        stated = [f["text"] + replaced_note(self.db, "person_facts", f) for f in facts if f["kind"] == "stated"][:max_facts]
        asks = [f["text"] for f in sorted(facts, key=lambda f: -f["times"])
                if f["kind"] == "observed" and f["times"] >= 2][:4]
        from piper_memory.visit_summary import worth_summarizing
        last = [c for c in self.conversations(name, limit=5) if worth_summarizing(c["turns"])]
        last_talk = None
        if last and last[0]["summary"] is None:
            said = [t["text"] for t in last[0]["turns"] if t["role"] == "person" and t["who"].lower() == p["name"].lower()]
            if said:
                last_talk = {"when": last[0]["started_at"], "they_said": said[:3]}
        return {"name": p["name"], "first_met": p["first_met"], "visits": p["visits"], "portrait": p["portrait"],
                "facts": stated, "often_asks_about": asks, "last_talk": last_talk,
                "recent_visits": self.visits(name, summary_days),
                "notes": notes, "more_notes": total - len(notes)}

    def forget(self, name) -> dict:
        """Everything Piper knows about `name`: their facts, questions, portrait and record, and their
        lines in conversations (a conversation with nobody else left in it goes entirely)."""
        p = self.get(name)
        if not p:
            return {"ok": False}
        who = p["name"].lower()
        removed = {"facts": 0, "conversations": 0, "redacted": 0}
        with self.lock, self.db:
            removed["facts"] = self.db.execute("DELETE FROM person_facts WHERE person_id = ?", (p["id"],)).rowcount
            self.db.execute("DELETE FROM person_questions WHERE person_id = ?", (p["id"],))
            removed["notes"] = self.db.execute("DELETE FROM person_notes WHERE person_id = ?", (p["id"],)).rowcount
            for r in self.db.execute("SELECT id, people, turns, question FROM conversations").fetchall():
                names = json.loads(r["people"])
                if who not in (n.lower() for n in names):
                    continue
                others = [n for n in names if n.lower() != who]
                if not others:
                    self.db.execute("DELETE FROM visit_summaries WHERE conversation_id = ?", (r["id"],))
                    self.db.execute("DELETE FROM conversations WHERE id = ?", (r["id"],))
                    removed["conversations"] += 1
                    continue
                turns = [t for t in json.loads(r["turns"]) if not (t["role"] == "person" and t["who"].lower() == who)]
                q = json.loads(r["question"])
                if str(q.get("person", "")).lower() == who:
                    q = {}
                self.db.execute("UPDATE conversations SET people = ?, turns = ?, question = ? WHERE id = ?",
                                (json.dumps(others), json.dumps(turns), json.dumps(q), r["id"]))
                # emptied, not deleted: a missing one would be written again from what is left
                self.db.execute("INSERT OR REPLACE INTO visit_summaries (conversation_id, created_at) VALUES (?, ?)",
                                (r["id"], now()))
                removed["redacted"] += 1
            self.db.execute("DELETE FROM people WHERE id = ?", (p["id"],))
        return {"ok": True, **removed}
