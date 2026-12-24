"""
Piper's SLEEP - each night, before the 05:00 consolidation, she sorts what she remembers instead of reading.
Like a person's memory overnight: the gist of related findings is kept, the details fade and later wear down to a
trace, conflicts are looked at, and what matters stays sharp. Design: claude/sleep_design.md (Steve's idea,
2026-12-24). Piper decides what fades, within the rules below.

A night (night()) runs these steps until the window ends:
    1. FADE      no model. Details folded into a gist at least fade_after_days ago leave active memory (reflection,
                 synthesis, the mastery brief, search) unless they are kept sharp. Off-topic findings older than
                 off_topic_days fade without a gist.
    2. WEAR      no model. Details faded more than wear_after_days ago keep a one-line trace; their wording moves to
                 the revisions table.
    3. SETTLE    up to tensions_per_night conflicts: the old "contradicts" pairs, and those sleep itself found. Verdict:
                 outdated (the weaker one fades), conditional, no_conflict, unresolved. Settled pairs clear their flag.
    4. GISTS     topic by topic (most backlog first): findings older than min_age_days that are about related things
                 (similarity >= cluster_min, cluster_min_size to cluster_max of them, plus a gist already kept nearby)
                 become 1-2 gists. The model also says whether they agree, conflict or hold under different
                 conditions, whether they fit her position, and which details to keep word for word. Code checks
                 that a gist rests on at least 2 of them and that every number in it is in them.

Kept sharp (never faded by sleep): the basis of a live insight (new / supported), a finding in an open conflict, one
found on keep_sources pages or more, one the model chose to keep word for word (tag "keep_sharp").

Sleep is her do-not-disturb time (Steve): while "sleep_started" stands, the Orin answers nobody (hold.sleep_state).

Every change is in the revisions table (store.revise), with why. Faded findings still count as evidence and for
duplicate checks.

Version 1.0.0 - created 2026-12-24, last modified 2026-12-24
History:
    1.0.0  2026-12-24  First version (test case).
"""
import json
import re
import time
from datetime import datetime, timedelta, timezone

from piper_memory.schema import CERTAINTY, STANCES
from piper_research import prompts as P
from piper_research.schedule import parse_window
from piper_research.verify import tidy_remark

DEFAULTS = {
    "enabled": True,
    "window": "04:00-05:00",       # local time; it ends early when nothing is left, and exploring takes the rest
    "model": "",                   # "" = the research model
    "min_age_days": 3,             # findings settle this long before she sleeps on them
    "cluster_min": 0.80,           # similarity to join a cluster
    "cluster_min_size": 3,
    "cluster_max": 12,
    "fade_after_days": 14,         # a folded detail fades this long after it was folded
    "wear_after_days": 90,         # a faded detail keeps only a trace after this long
    "off_topic_days": 30,
    "keep_sources": 3,             # found on this many pages: stays sharp
    "tensions_per_night": 30,
    "revisit_days": 60,            # a finding that joined no gist is looked at again after this long
}
LEVEL = {v: k for k, v in CERTAINTY.items()}
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _ago(days: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def trace(text: str, gist_id: int | None) -> str:
    """What is left of a worn detail: a few words and where its gist is."""
    words = text.split()
    start = " ".join(words[:12]) + (" ..." if len(words) > 12 else "")
    return f"(faded detail{f', kept in gist #{gist_id}' if gist_id else ''}) {start}"


class Sleep:
    def __init__(self, r, cfg: dict | None = None, llm=None):
        self.r, self.mem = r, r.mem
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.llm = llm or r.llm                              # a better model can be given for the night
        self.window = parse_window(self.cfg["window"])
        self.done_night = None                               # the night it ran out of work
        self.failures: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    def due(self, now: datetime) -> bool:
        a, b = self.window
        t = now.hour * 60 + now.minute
        inside = a <= t < b if a < b else (t >= a or t < b)
        return self.enabled and inside and self.done_night != now.date().isoformat()

    def window_end(self, now: datetime) -> datetime:
        end = now.replace(hour=self.window[1] // 60, minute=self.window[1] % 60, second=0, microsecond=0)
        return end if end > now else end + timedelta(days=1)

    def failed(self, now: datetime) -> bool:
        """An error tonight; after the third, sleep is given up for the night (True)."""
        night = now.date().isoformat()
        self.failures[night] = self.failures.get(night, 0) + 1
        if self.failures[night] >= 3:
            self.done_night = night
            return True
        return False

    # ---- the night ----------------------------------------------------------------------------------
    def night(self, deadline: float, should_stop=lambda: False, now: datetime | None = None) -> dict:
        """Sleep until `deadline` (time.monotonic()) or until nothing is left. Returns what was done."""
        now = now or datetime.now()
        out = {"faded": 0, "worn": 0, "settled": 0, "conflicts": 0, "gists": 0, "restated": 0, "folded": 0, "skipped": 0,
               "model": self.llm.model}
        left = lambda: not should_stop() and time.monotonic() < deadline        # noqa: E731
        swap = self.llm is not self.r.llm and self.llm.model != self.r.llm.model
        until = datetime.now(timezone.utc) + timedelta(seconds=max(0.0, deadline - time.monotonic()))
        self.mem.log("sleep_started", model=self.llm.model, backlog=self.backlog(),          # do not disturb (hold.py)
                     until=until.isoformat(timespec="seconds"))
        if swap:
            self.r.llm.unload()                              # room on the GPU for the night's model
        try:
            out["faded"] += self.fade()
            out["worn"] += self.wear()
            while left() and out["settled"] < self.cfg["tensions_per_night"]:
                got = self.settle_one()
                if got is None:
                    break
                out["settled"] += 1
                out["conflicts"] += got == "unresolved"
            while left():
                got = self.gist_one()
                if got is None:
                    break
                for k, v in got.items():
                    out[k] = out.get(k, 0) + v
        finally:
            if swap:
                self.llm.unload()
        out["backlog"] = self.backlog()
        if left():                                           # nothing left: the rest of the window is exploring
            self.done_night = now.date().isoformat()
            out["finished"] = True
        self.mem.log("slept", **out)
        self.r.say(f"[Research] Slept: {out['gists']} new gists, {out['restated']} restated, {out['folded']} findings folded,"
                   f" {out['faded']} faded, {out['settled']} conflicts looked at; {out['backlog']} findings still to sleep on")
        return out

    # ---- what is kept sharp ---------------------------------------------------------------------------
    def protected(self, topic_id: int | None = None) -> set[int]:
        db = self.mem.db
        keep = {r[0] for r in db.execute("SELECT x.finding_id FROM insight_findings x JOIN insights i ON i.id = x.insight_id"
                                         " WHERE i.status IN ('new', 'supported')")}
        keep |= self.mem.open_tension_ids(topic_id)
        keep |= {r[0] for r in db.execute("SELECT finding_id FROM finding_sources GROUP BY finding_id HAVING COUNT(*) >= ?",
                                          (self.cfg["keep_sources"],))}
        keep |= {r[0] for r in db.execute("SELECT ft.finding_id FROM finding_tags ft JOIN tags t ON t.id = ft.tag_id"
                                          " WHERE t.name = 'keep_sharp'")}
        return keep

    # ---- 1. fade, 2. wear -------------------------------------------------------------------------------
    def fade(self) -> int:
        db, keep = self.mem.db, self.protected()
        folded = [r[0] for r in db.execute(
            "SELECT f.id FROM findings f JOIN findings g ON g.id = f.folded_into WHERE f.faded_at IS NULL AND f.kind != 'gist'"
            " AND g.faded_at IS NULL AND f.slept_at < ?", (_ago(self.cfg["fade_after_days"]),)) if r[0] not in keep]
        n = self.mem.fade(folded, "its gist keeps what matters", "sleep")
        off = [r[0] for r in db.execute(
            "SELECT id FROM findings WHERE relevance = 'off_topic' AND faded_at IS NULL AND kind NOT IN ('question', 'gist')"
            " AND created_at < ?", (_ago(self.cfg["off_topic_days"]),)) if r[0] not in keep]
        return n + self.mem.fade(off, "off the topic, and old", "sleep")

    def wear(self) -> int:
        rows = self.mem.db.execute("SELECT id, text, folded_into FROM findings WHERE faded_at < ? AND worn_at IS NULL"
                                   " AND kind != 'gist'", (_ago(self.cfg["wear_after_days"]),)).fetchall()
        for r in rows:
            self.mem.wear(r["id"], trace(r["text"], r["folded_into"]))
        return len(rows)

    # ---- 3. settle a conflict ---------------------------------------------------------------------------
    def _describe(self, f: dict) -> str:
        kinds = [r[0] for r in self.mem.db.execute(
            "SELECT DISTINCT s.kind FROM sources s JOIN finding_sources fs ON fs.source_id = s.id WHERE fs.finding_id = ?",
            (f["id"],))]
        return (f"[{LEVEL.get(f['confidence'], 'reported')}, from {', '.join(kinds) or 'unknown'},"
                f" {f['created_at'][:10]}] {f['text']}")

    def next_conflict(self) -> tuple[int | None, int, int] | None:
        """(tension id or None, finding a, finding b) - sleep's own open conflicts first, then the old flagged pairs."""
        db = self.mem.db
        row = db.execute("SELECT id, a_id, b_id FROM tensions WHERE verdict = 'open' AND b_id IS NOT NULL ORDER BY id LIMIT 1").fetchone()
        if row:
            return row["id"], row["a_id"], row["b_id"]
        row = db.execute(
            "SELECT f.id, f.relates_to FROM findings f JOIN findings o ON o.id = f.relates_to WHERE f.status = 'contradicts'"
            " AND NOT EXISTS (SELECT 1 FROM tensions t WHERE (t.a_id = f.id AND t.b_id = f.relates_to)"
            " OR (t.a_id = f.relates_to AND t.b_id = f.id)) ORDER BY f.id LIMIT 1").fetchone()
        return (None, row[0], row[1]) if row else None

    def settle_one(self) -> str | None:
        """Look at one conflict; its verdict, or None if there is none left."""
        got = self.next_conflict()
        if got is None:
            return None
        tid, a_id, b_id = got
        a, b = self.mem.get_finding(a_id), self.mem.get_finding(b_id)
        topic = self.mem.get_topic(a["topic_id"])
        r = self.llm.json(P.SLEEP_SETTLE, f"Topic: {topic['name']}\n\nFinding 1: {self._describe(a)}\nFinding 2: {self._describe(b)}",
                          P.SLEEP_SETTLE_SCHEMA)
        verdict = r.get("verdict") if r.get("verdict") in ("outdated", "conditional", "no_conflict", "unresolved") else "unresolved"
        note = tidy_remark(r.get("note", ""))
        weaker = {1: a_id, 2: b_id}.get(r.get("weaker")) if verdict == "outdated" else None
        if verdict == "outdated" and weaker is None:
            verdict = "unresolved"
        if tid is None:
            tid = self.mem.add_tension(a_id, b_id, a["topic_id"], verdict, note, weaker, self.llm.model)
        else:
            self.mem.settle_tension(tid, verdict, note, weaker, self.llm.model)
        if weaker and weaker not in self.protected(a["topic_id"]):
            self.mem.fade([weaker], f"gave way in a conflict: {note}", "sleep")
        if verdict != "unresolved":
            self._clear_flag(a_id, b_id)
        return verdict

    def _clear_flag(self, a_id: int, b_id: int):
        for n in self.mem.notable():
            refs = json.loads(n["refs"]) if isinstance(n["refs"], str) else n["refs"]
            if n["kind"] == "contradiction" and {a_id, b_id} <= set(refs.get("findings", [])):
                self.mem.mark_reviewed(n["id"])

    # ---- 4. gists ----------------------------------------------------------------------------------------
    def _candidate_sql(self) -> tuple[str, tuple]:
        return ("FROM findings WHERE kind NOT IN ('question', 'gist') AND faded_at IS NULL AND folded_into IS NULL"
                " AND relevance != 'off_topic' AND embedding IS NOT NULL AND created_at < ? AND (slept_at IS NULL OR slept_at < ?)",
                (_ago(self.cfg["min_age_days"]), _ago(self.cfg["revisit_days"])))

    def backlog(self) -> int:
        sql, args = self._candidate_sql()
        return self.mem.db.execute("SELECT COUNT(*) " + sql, args).fetchone()[0]

    def gist_one(self) -> dict | None:
        """Sleep on one cluster of findings. None when nothing is left."""
        sql, args = self._candidate_sql()
        row = self.mem.db.execute(f"SELECT topic_id, COUNT(*) AS n {sql} GROUP BY topic_id ORDER BY n DESC LIMIT 1", args).fetchone()
        if not row:
            return None
        tid = row["topic_id"]
        cands = {r[0] for r in self.mem.db.execute(f"SELECT id {sql} AND topic_id = ?", (*args, tid))}
        gists = {r[0] for r in self.mem.db.execute("SELECT id FROM findings WHERE topic_id = ? AND kind = 'gist' AND faded_at IS NULL",
                                                   (tid,))}
        seed = min(cands)
        vector = self.mem.finding_vector(seed)
        hits = self.mem.findings_index.search(vector, k=self.cfg["cluster_max"] * 3, min_score=self.cfg["cluster_min"],
                                              allow=lambda f: f in cands or f in gists)
        members = [f for f, _ in hits if f in cands][: self.cfg["cluster_max"]]
        if seed not in members:
            members = [seed] + members[: self.cfg["cluster_max"] - 1]
        old = next((f for f, _ in hits if f in gists), None)
        if len(members) < (2 if old else self.cfg["cluster_min_size"]):
            self.mem.mark_slept([seed])                      # nothing to simplify around it, for now
            return {"skipped": 1}
        return self.sleep_on(tid, members, old)

    def sleep_on(self, tid: int, members: list[int], old_gist: int | None) -> dict:
        mem, topic = self.mem, self.mem.get_topic(tid)
        found = [mem.get_finding(f) for f in members]
        sources = {f["id"]: len(mem.finding_source_ids(f["id"])) for f in found}
        lines = [f"[{f['stance']}, {LEVEL.get(f['confidence'], 'reported')}, {f['relevance']}, found on {sources[f['id']]}"
                 f" page{'s' if sources[f['id']] != 1 else ''}, {f['created_at'][:10]}] {f['text']}" for f in found]
        old = mem.get_finding(old_gist) if old_gist else None
        position = next((x["text"] for x in mem.remarks(tid) if x["kind"] == "position"), "")
        user = (f"Topic: {topic['name']}\n" + (f"Thesis: {topic['thesis']}\n" if topic["thesis"] else "Thesis: (none)\n")
                + (f"Your current position: {position}\n" if position else "")
                + (f"\nThe gist you already keep: {old['text']}\n" if old else "")
                + "\nFindings:\n" + P.numbered(lines))
        r = self.llm.json(P.SLEEP_GIST, user, P.SLEEP_GIST_SCHEMA)
        by, out = self.llm.model, {"gists": 0, "restated": 0, "folded": 0, "skipped": 0}
        pick = lambda ns: [found[n - 1]["id"] for n in dict.fromkeys(ns or []) if isinstance(n, int) and 1 <= n <= len(found)]  # noqa: E731
        for i, g in enumerate((r.get("gists") or [])[:2]):
            text = " ".join(str(g.get("text", "")).split())[:500]
            basis = pick(g.get("based_on"))
            restate = old is not None and i == 0
            if not text or len(basis) < (1 if restate else 2):
                continue
            known = " ".join([mem.get_finding(b)["text"] for b in basis] + ([old["text"]] if restate else []))
            if not _numbers(text) <= _numbers(known):          # a number that none of them has: invented
                mem.log("sleep_rejected", topic_id=tid, text=text, why="a number not in its findings")
                continue
            conf = min(CERTAINTY.get(g.get("certainty"), 0.6), max(mem.get_finding(b)["confidence"] for b in basis))
            stance = g.get("stance") if topic["thesis"] and g.get("stance") in STANCES else "neutral"
            if restate:
                mem.restate(old["id"], text, f"took in {len(basis)} more findings", by)
                gid = old["id"]
                out["restated"] += 1
            else:
                relevance = "core" if any(mem.get_finding(b)["relevance"] == "core" for b in basis) else "background"
                srcs = {}
                for b in basis:
                    for sid, excerpt in mem.db.execute("SELECT source_id, excerpt FROM finding_sources WHERE finding_id = ?", (b,)):
                        srcs.setdefault(sid, excerpt)
                gid = mem.add_finding(text, tid, kind="gist", confidence=conf, sources=list(srcs.items()), stance=stance,
                                      relevance=relevance, stance_reason="the gist of several findings (sleep)", judged_by=by)
                mem.revise("gist", gid, "created", after=text, why=f"the gist of {len(basis)} findings", by=by, topic_id=tid)
                out["gists"] += 1
            mem.fold(basis, gid, by)
            out["folded"] += len(basis)
        sharp = pick(r.get("keep_sharp"))[: max(1, len(found) // 3)]
        for fid in sharp:
            mem.tag(fid, "keep_sharp")
        note = tidy_remark(r.get("consistency_note", ""))
        for pair in (r.get("conflicting") or [])[:3]:
            ids = pick(pair) if isinstance(pair, list) else []
            if len(ids) == 2 and not self._paired(*ids):
                mem.add_tension(ids[0], ids[1], tid, "open", note, by=by)
        if r.get("position_fit") == "conflicts" and tidy_remark(r.get("position_note", "")) and position:
            mem.add_tension(gid if out["gists"] + out["restated"] else members[0], None, tid, "open",
                            tidy_remark(r["position_note"]), by=by)
        if not out["gists"] and not out["restated"]:
            out["skipped"] = 1
        mem.mark_slept(members)
        return out

    def _paired(self, a: int, b: int) -> bool:
        return self.mem.db.execute("SELECT 1 FROM tensions WHERE (a_id = ? AND b_id = ?) OR (a_id = ? AND b_id = ?)",
                                   (a, b, b, a)).fetchone() is not None

    # ---- the daily report ----------------------------------------------------------------------------
    def report_lines(self, since: str, until: str) -> list[str]:
        rows = [json.loads(d) for (d,) in self.mem.db.execute(
            "SELECT data FROM events WHERE kind = 'slept' AND ts >= ? AND ts < ? ORDER BY id", (since, until))]
        if not rows:
            return []
        s = {k: sum(x.get(k, 0) for x in rows) for k in ("gists", "restated", "folded", "faded", "worn", "settled", "conflicts")}
        lines = [f"- {s['folded']} findings folded into {s['gists']} new gists ({s['restated']} gists took in more);"
                 f" {s['faded']} details faded, {s['worn']} worn to a trace",
                 f"- {s['settled']} conflicts looked at, {s['conflicts']} of them unresolved; still to sleep on: {rows[-1].get('backlog', 0)}"
                 f" findings (model {rows[-1].get('model', '')})"]
        for g in self.mem.revisions(item="gist", change="created", since=since, limit=3):
            lines.append(f"- New gist #{g['item_id']}: {g['after']}")
        for t in self.mem.db.execute("SELECT verdict, note FROM tensions WHERE settled_at >= ? AND settled_at < ? AND note != ''"
                                     " AND verdict IN ('outdated', 'conditional') ORDER BY id DESC LIMIT 2", (since, until)):
            lines.append(f"- Settled ({t['verdict']}): {t['note']}")
        return lines
