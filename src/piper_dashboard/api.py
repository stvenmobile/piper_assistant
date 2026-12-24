"""
The dashboard's data: plain functions over a (read-only) MemoryStore, returning JSON-ready dicts.
server.py maps URLs onto them; tests call them directly.

Version 1.6.0 - created before 2026-11 (date not recorded), last modified 2026-12-24
History:
    1.6.0  2026-12-24  research_hold also says whether Piper is asleep (hold.sleep_state): her do-not-disturb time.
    1.5.0  2026-12-18  Her free time: self_detail carries the choices, pause_free_time is the pause switch.
    1.4.0  2026-12-16  Notes: person_notes, add_note, memories, change_memory.
    1.3.0  2026-12-15  add_visit_summary; person_context carries the visit summaries (people.summary_days).
    1.2.0  2026-12-01  Piper herself: self_context, self_detail, delete_self_fact, retire_self_question; the
                       owner's question alternates between about him and about her (one about her a day).
    1.1.0  2026-12-01  The people Piper knows: people_list, person_detail, person_context, next_question,
                       record_question, add_conversation, forget_person, delete_person_fact,
                       retire_person_question (short-lived connections, piper_memory/people.py).
                       First version block in this file.
"""
import json
from datetime import datetime, timezone

from piper_research.verify import norm, tidy_remark

CERTAINTY = {0.9: "established", 0.6: "reported", 0.3: "speculative"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _age_s(iso: str | None) -> float | None:
    return None if not iso else (_now() - datetime.fromisoformat(iso)).total_seconds()


def certainty(conf: float) -> str:
    return CERTAINTY.get(round(conf, 1), f"{conf:.1f}")


# ---- sessions (research_started ... research_ended in the event log) ---------------------------------
def sessions(mem, limit: int = 20) -> list[dict]:
    rows = mem.db.execute("SELECT id, ts, kind, data FROM events WHERE kind IN ('research_started', 'research_ended')"
                          " ORDER BY id").fetchall()
    out, cur = [], None
    for r in rows:
        data = json.loads(r["data"])
        if r["kind"] == "research_started":
            if cur:                                  # started again without an end (Piper stopped)
                out.append(cur)
            cur = {"start": r["ts"], "end": None, "model": data.get("model", ""),
                   "hours": data.get("session_hours"), "reason": None}
        elif cur:
            cur["end"], cur["reason"] = r["ts"], data.get("reason", "ended")
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    last_ev = mem.db.execute("SELECT ts FROM events ORDER BY id DESC LIMIT 1").fetchone()
    for i, s in enumerate(out):
        nxt = out[i + 1]["start"] if i + 1 < len(out) else None
        if s["end"] is None and (nxt or (_age_s(last_ev[0]) or 0) > 900):
            s["end"], s["reason"] = nxt or last_ev[0], "stopped"         # no end logged: Piper was stopped
        end = s["end"] or "9999"
        eps = mem.db.execute("SELECT outcome, stats FROM episodes WHERE started_at >= ? AND started_at <= ?",
                             (s["start"], end)).fetchall()
        tot = {}
        for e in eps:
            for k, v in json.loads(e["stats"]).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tot[k] = tot.get(k, 0) + v
        s["cycles"] = len(eps)
        s["outcomes"] = {o: sum(1 for e in eps if e["outcome"] == o) for o in ("progress", "stalled", "error", "interrupted")}
        s["totals"] = {k: round(v) for k, v in tot.items() if k in (
            "new", "extracted", "rejected", "off_topic", "duplicates", "extra_sources", "supports", "challenges",
            "neutral", "contradicts", "relations", "cross_links", "follow_ups", "seconds")}
        summ = mem.db.execute("SELECT text FROM remarks WHERE kind = 'overnight' AND topic_id IS NULL AND written_at >= ?"
                              " AND written_at <= ? ORDER BY id DESC LIMIT 1", (s["start"], end)).fetchone()
        s["summary"] = tidy_remark(summ["text"]) if summ else ""
        s["active"] = s["end"] is None
    return list(reversed(out))[:limit]


# ---- status (the header) --------------------------------------------------------------------------------
def status(mem) -> dict:
    last = mem.db.execute("SELECT ts, kind FROM events ORDER BY id DESC LIMIT 1").fetchone()
    cur = mem.db.execute("SELECT e.angle, e.started_at, t.name FROM episodes e JOIN topics t ON t.id = e.topic_id"
                         " ORDER BY e.id DESC LIMIT 1").fetchone()
    s = sessions(mem, limit=1)
    session = s[0] if s else None
    left = None
    if session and session["active"] and session.get("hours"):
        left = session["hours"] * 3600 - _age_s(session["start"])
    stats = mem.stats()
    stats["unjudged"] = mem.db.execute("SELECT COUNT(*) FROM findings WHERE judged_by IS NULL AND kind != 'question'").fetchone()[0]
    stats["live_insights"] = mem.db.execute("SELECT COUNT(*) FROM insights WHERE status IN ('new', 'supported', 'weakened')").fetchone()[0]
    ph = mem.db.execute("SELECT data FROM events WHERE kind = 'phase' ORDER BY id DESC LIMIT 1").fetchone()
    return {
        "researching": bool(session and session["active"] and _age_s(last["ts"] if last else None) is not None
                            and _age_s(last["ts"]) < 900),
        "session": session, "seconds_left": left,
        "last_event": {"ts": last["ts"], "kind": last["kind"], "age_s": _age_s(last["ts"])} if last else None,
        "current": {"topic": cur["name"], "question": cur["angle"], "started": cur["started_at"]} if cur else None,
        "stats": stats,
        "phase": json.loads(ph[0]).get("phase") if ph else None,
    }


# ---- live feed ----------------------------------------------------------------------------------------
def events(mem, since: int = 0, limit: int = 150) -> list[dict]:
    if since <= 0:                                   # first load: the latest `limit`, oldest first
        rows = mem.db.execute("SELECT * FROM (SELECT * FROM events ORDER BY id DESC LIMIT ?) ORDER BY id", (limit,))
    else:
        rows = mem.db.execute("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (since, limit))
    topics = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM topics")}
    out = []
    for r in rows:
        d = json.loads(r["data"])
        if "topic_id" in d:
            d["topic"] = topics.get(d["topic_id"], d.get("topic"))
        out.append({"id": r["id"], "ts": r["ts"], "kind": r["kind"], **d})
    return out


# ---- topics -------------------------------------------------------------------------------------------
def derived_ids(mem) -> set[int]:
    return {r[0] for r in mem.db.execute("SELECT ft.finding_id FROM finding_tags ft JOIN tags t ON t.id = ft.tag_id"
                                         " WHERE t.name = 'derived'")}


def open_questions(mem, topic_id: int) -> list[str]:
    asked = {norm(r[0]) for r in mem.db.execute("SELECT angle FROM episodes WHERE topic_id = ?", (topic_id,))}
    rows = mem.db.execute("SELECT text FROM findings WHERE topic_id = ? AND kind = 'question' ORDER BY id DESC", (topic_id,))
    return [r[0] for r in rows if r[0].rstrip().endswith("?") and norm(r[0]) not in asked]


def _research_cfg() -> dict:
    try:
        from piper_brain.config import CONFIG
        return CONFIG["research"]
    except Exception:                                # e.g. no config.yaml: the defaults in mastery.py
        return {}


def topics(mem, cfg: dict | None = None) -> list[dict]:
    from piper_research.mastery import readiness
    cfg = _research_cfg() if cfg is None else cfg
    out = []
    pending = pending_deletes(mem)
    briefs = {r["data"].get("topic_id"): r["id"] for r in reversed(mem.reports("mastery", limit=500))}
    from piper_research.mastery import pending_requests
    answered = {r["topic_id"] for r in pending_requests(mem) if r["kind"] in ("mastery_confirm", "mastery_decline")}
    for t in mem.topics():
        tid = t["id"]
        n = mem.db.execute("SELECT COUNT(*) FROM findings WHERE topic_id = ? AND kind != 'question' AND relevance != 'off_topic'",
                           (tid,)).fetchone()[0]
        by_src = {r[0]: r[1] for r in mem.db.execute(
            "SELECT s.kind, COUNT(DISTINCT f.id) FROM findings f JOIN finding_sources fs ON fs.finding_id = f.id"
            " JOIN sources s ON s.id = fs.source_id WHERE f.topic_id = ? AND f.kind != 'question' GROUP BY s.kind", (tid,))}
        last = mem.db.execute("SELECT started_at FROM episodes WHERE topic_id = ? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        eps = mem.db.execute("SELECT COUNT(*) FROM episodes WHERE topic_id = ?", (tid,)).fetchone()[0]
        remarks = {r["kind"]: {"text": tidy_remark(r["text"]), "written_at": r["written_at"]} for r in mem.remarks(tid)}
        oq = open_questions(mem, tid)
        derived = {r[0] for r in mem.db.execute(
            "SELECT f.text FROM findings f JOIN finding_tags ft ON ft.finding_id = f.id JOIN tags g ON g.id = ft.tag_id"
            " WHERE f.topic_id = ? AND g.name = 'derived'", (tid,))}
        out.append({
            "id": tid, "name": t["name"], "thesis": t["thesis"], "description": t["description"], "origin": t["origin"],
            "status": t["status"], "novelty": t["novelty"], "progress": t["progress"], "saturation": t["saturation"],
            "findings": n, "by_source": by_src, "episodes": eps, "last_researched": last[0] if last else None,
            "balance": mem.stance_balance(tid), "remarks": remarks,
            "open_questions": oq[:30], "open_questions_total": len(oq),
            "derived_questions": [q for q in oq if q in derived], "stage": t.get("stage", "explore"),
            "delete_pending": tid in pending,
            "mastery": t.get("mastery", ""), "mastered_at": t.get("mastered_at"), "brief": briefs.get(tid),
            "readiness": readiness(mem, t, cfg) if t["status"] in ("queued", "active", "resting") else None,
            "mastery_answer_pending": tid in answered,
            "guidance": next((r["text"] for r in mem.remarks(tid) if r["kind"] == "mastery_guidance"), ""),
            "insights": mem.db.execute("SELECT COUNT(*) FROM insights WHERE topic_id = ? AND status IN"
                                       " ('new', 'supported', 'weakened')", (tid,)).fetchone()[0],
        })
    return out


# ---- findings -----------------------------------------------------------------------------------------
def findings(mem, topic: int | None = None, stance: str = "", relevance: str = "", source: str = "",
             q: str = "", kind: str = "claims", judged: str = "", limit: int = 50, offset: int = 0) -> dict:
    where, args = [], []
    if topic:
        where.append("f.topic_id = ?"); args.append(topic)
    if stance:
        where.append("f.stance = ?"); args.append(stance)
    if relevance:
        where.append("f.relevance = ?"); args.append(relevance)
    if kind == "claims":
        where.append("f.kind != 'question'")
    elif kind == "questions":
        where.append("f.kind = 'question'")
    elif kind == "derived":
        where.append("f.kind = 'question' AND EXISTS (SELECT 1 FROM finding_tags ft JOIN tags g ON g.id = ft.tag_id"
                     " WHERE ft.finding_id = f.id AND g.name = 'derived')")
    if judged == "no":
        where.append("f.judged_by IS NULL")
    if source:
        where.append("EXISTS (SELECT 1 FROM finding_sources fs JOIN sources s ON s.id = fs.source_id"
                     " WHERE fs.finding_id = f.id AND s.kind = ?)"); args.append(source)
    if q:
        ids = [r[0] for r in mem.db.execute("SELECT rowid FROM findings_fts WHERE findings_fts MATCH ?", (q,))] \
            if _fts_ok(q) else []
        like = f"%{q}%"
        where.append("(f.text LIKE ? OR f.id IN (%s))" % (",".join(map(str, ids)) or "0")); args.append(like)
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    total = mem.db.execute(f"SELECT COUNT(*) FROM findings f{sql_where}", args).fetchone()[0]
    rows = mem.db.execute(f"SELECT f.*, t.name AS topic_name FROM findings f JOIN topics t ON t.id = f.topic_id{sql_where}"
                          " ORDER BY f.id DESC LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
    items = []
    derived = derived_ids(mem)
    for r in rows:
        srcs = [dict(s) for s in mem.db.execute(
            "SELECT s.kind, s.title, s.url, s.meta, fs.excerpt FROM finding_sources fs JOIN sources s ON s.id = fs.source_id"
            " WHERE fs.finding_id = ? ORDER BY s.id", (r["id"],))]
        for s in srcs:
            s["revid"] = json.loads(s.pop("meta") or "{}").get("revid", "")
        items.append({
            "id": r["id"], "text": r["text"], "kind": r["kind"], "topic": r["topic_name"], "topic_id": r["topic_id"],
            "stance": r["stance"], "relevance": r["relevance"], "reason": r["stance_reason"],
            "judged_by": r["judged_by"], "certainty": certainty(r["confidence"]), "status": r["status"],
            "relates_to": r["relates_to"], "created_at": r["created_at"], "sources": srcs,
            "tags": ["derived"] if r["id"] in derived else [],
        })
    return {"total": total, "items": items}


def _fts_ok(q: str) -> bool:
    return all(c.isalnum() or c in " -'\"*" for c in q)


# ---- notable: contradictions and cross-topic links ------------------------------------------------
def notable(mem, kind: str = "", show: str = "open", limit: int = 100) -> list[dict]:
    where, args = [], []
    if kind:
        where.append("kind = ?"); args.append(kind)
    if show == "open":
        where.append("reviewed_at IS NULL")
    # night 1's 755 cross-topic flags came before the judge (no "judged" mark): leave them out
    where.append("NOT (kind = 'cross_topic' AND refs NOT LIKE '%\"judged\": true%')")
    rows = mem.db.execute("SELECT * FROM notable WHERE " + " AND ".join(where) + " ORDER BY id DESC LIMIT ?",
                          (*args, limit)).fetchall()
    topics = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM topics")}
    out = []
    for r in rows:
        refs = json.loads(r["refs"])
        fs = []
        for fid in refs.get("findings", []):
            f = mem.db.execute("SELECT id, text, topic_id, stance FROM findings WHERE id = ?", (fid,)).fetchone()
            if f:
                src = mem.db.execute("SELECT s.title, s.url, s.kind FROM finding_sources fs JOIN sources s ON s.id = fs.source_id"
                                     " WHERE fs.finding_id = ? ORDER BY s.id LIMIT 1", (fid,)).fetchone()
                fs.append({"id": f["id"], "text": f["text"], "topic": topics.get(f["topic_id"], ""), "stance": f["stance"],
                           "source": dict(src) if src else None})
        out.append({"id": r["id"], "kind": r["kind"], "title": r["title"], "created_at": r["created_at"],
                    "reviewed_at": r["reviewed_at"], "findings": fs,
                    "topics": [topics.get(t, "") for t in refs.get("topics", [])]})
    return out


def slots(mem, cfg: dict | None = None) -> dict:
    from piper_research.mastery import free_slots
    cfg = _research_cfg() if cfg is None else cfg
    cur = mem.current_topics()
    from piper_research.mastery import pending_requests
    return {"max": cfg.get("max_current_topics", 8), "current": len(cur), "free": free_slots(mem, cfg),
            "explored": sum(1 for t in mem.topics() if t["status"] == "explored"),
            "adding": [r.get("name", "") for r in pending_requests(mem) if r["kind"] == "topic_add"]}


def proposals(mem) -> list[dict]:
    """Piper's open topic proposals (new topics and sub-topics) - you add them."""
    topics = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM topics")}
    requested = {json.loads(d).get("proposal") for (d,) in mem.db.execute(
        "SELECT data FROM events WHERE kind = 'proposal_accept'")}
    return [{"id": p["id"], "name": p["refs"].get("name", ""), "description": p["refs"].get("description", ""),
             "thesis": p["refs"].get("thesis", ""), "why": p["title"], "created_at": p["created_at"],
             "parent": topics.get(p["refs"].get("parent")), "questions": len(p["refs"].get("questions") or []),
             "accept_pending": p["id"] in requested}
            for p in mem.notable() if p["kind"] == "proposal"]


def research_hold(mem) -> dict:
    """For the Orin: is research running, and is it held for a conversation (piper_research/hold.py)?"""
    from piper_research import hold
    s = status(mem)
    return {**hold.state(mem.db), **hold.sleep_state(mem.db), "researching": s["researching"], "phase": s["phase"]}


def research_hold_request(db_path, seconds: float = 300, release: bool = False) -> dict:
    """Hold research for `seconds` (renew by asking again), or release the hold."""
    import sqlite3
    from piper_research import hold
    con = sqlite3.connect(db_path, timeout=10)
    try:
        eid = hold.release(con) if release else hold.request(con, seconds)
        return {"ok": True, "id": eid}
    finally:
        con.close()


def request(db_path, kind: str, **data) -> bool:
    """A request for the research service (mastery_confirm, mastery_decline, topic_add, topic_reopen,
    proposal_accept): written as an event, carried out by Piper between steps."""
    import sqlite3
    from piper_research.mastery import REQUESTS
    if kind not in REQUESTS:
        raise ValueError(kind)
    con = sqlite3.connect(db_path, timeout=10)
    try:
        if "topic_id" in data and not con.execute("SELECT 1 FROM topics WHERE id = ?", (data["topic_id"],)).fetchone():
            return False
        with con:
            con.execute("INSERT INTO events (ts, kind, data) VALUES (?, ?, ?)",
                        (_now().isoformat(timespec="seconds"), kind, json.dumps(data)))
        return True
    finally:
        con.close()


def topic_impact(mem, topic_id: int) -> dict | None:
    t = mem.get_topic(topic_id)
    return {"id": topic_id, "name": t["name"], **mem.topic_impact(topic_id)} if t else None


def pending_deletes(mem) -> set[int]:
    state = {}
    for k, d in mem.db.execute("SELECT kind, data FROM events WHERE kind IN ('delete_requested', 'delete_cancelled',"
                               " 'topic_deleted') ORDER BY id"):
        state[json.loads(d).get("topic_id")] = k
    return {tid for tid, k in state.items() if k == "delete_requested"}


def request_delete(db_path, topic_id: int, cancel: bool = False) -> bool:
    """Ask the research service to delete a topic (or cancel the request). The service does the
    deleting between steps - it holds the similarity indexes in RAM."""
    import sqlite3
    con = sqlite3.connect(db_path, timeout=10)
    try:
        row = con.execute("SELECT name FROM topics WHERE id = ?", (topic_id,)).fetchone()
        if not row:
            return False
        with con:
            con.execute("INSERT INTO events (ts, kind, data) VALUES (?, ?, ?)",
                        (_now().isoformat(timespec="seconds"), "delete_cancelled" if cancel else "delete_requested",
                         json.dumps({"topic_id": topic_id, "name": row[0]})))
        return True
    finally:
        con.close()


def mark_reviewed(db_path, notable_id: int) -> bool:
    """The dashboard's one write: stamp a flag as reviewed. A short-lived connection of its own
    (the dashboard's store is read-only); SQLite's WAL lets it slip in beside a research session."""
    import sqlite3
    con = sqlite3.connect(db_path, timeout=10)
    try:
        with con:
            n = con.execute("UPDATE notable SET reviewed_at = ? WHERE id = ? AND reviewed_at IS NULL",
                            (_now().isoformat(timespec="seconds"), notable_id)).rowcount
        return n > 0
    finally:
        con.close()


# ---- the concept graph ------------------------------------------------------------------------------
def graph(mem, topic: int | None = None, limit: int = 120, vague: bool = False) -> dict:
    """The best-connected concepts and the relations between them. topic: only relations from that
    topic's findings. vague: include 'related_to' links (most of night 1's)."""
    where, args = ["f.relevance != 'off_topic'"], []
    if topic:
        where.append("f.topic_id = ?"); args.append(topic)
    if not vague:
        where.append("r.predicate != 'related_to'")
    rows = mem.db.execute(
        "SELECT r.subject_id, r.predicate, r.object_id, COUNT(*) AS n FROM relations r JOIN findings f ON f.id = r.finding_id"
        " WHERE " + " AND ".join(where) + " GROUP BY r.subject_id, r.predicate, r.object_id", args).fetchall()
    degree = {}
    for r in rows:
        for c in (r["subject_id"], r["object_id"]):
            degree[c] = degree.get(c, 0) + r["n"]
    keep = set(sorted(degree, key=lambda c: -degree[c])[:limit])
    names = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM concepts")}
    edges = [{"s": r["subject_id"], "p": r["predicate"], "o": r["object_id"], "n": r["n"]} for r in rows
             if r["subject_id"] in keep and r["object_id"] in keep and r["subject_id"] != r["object_id"]]
    linked = {e["s"] for e in edges} | {e["o"] for e in edges}
    nodes = [{"id": c, "name": names.get(c, "?"), "degree": degree[c]} for c in keep if c in linked]
    return {"nodes": nodes, "edges": edges, "total_concepts": len(degree)}


def concept(mem, concept_id: int) -> dict | None:
    c = mem.get_concept(concept_id)
    if not c:
        return None
    rels = mem.db.execute(
        "SELECT r.predicate, cs.name AS s, co.name AS o, f.id AS fid, f.text, t.name AS topic"
        " FROM relations r JOIN concepts cs ON cs.id = r.subject_id JOIN concepts co ON co.id = r.object_id"
        " JOIN findings f ON f.id = r.finding_id JOIN topics t ON t.id = f.topic_id"
        " WHERE (r.subject_id = ? OR r.object_id = ?) AND f.relevance != 'off_topic' ORDER BY f.id DESC LIMIT 60",
        (concept_id, concept_id)).fetchall()
    return {"id": c["id"], "name": c["name"], "aliases": c["aliases"],
            "relations": [{"subject": r["s"], "predicate": r["predicate"], "object": r["o"], "finding": r["text"],
                           "finding_id": r["fid"], "topic": r["topic"]} for r in rels]}


# ---- insights: what synthesis concluded, and the trail that led there ------------------------------------
def _finding_card(mem, fid: int, topics: dict) -> dict | None:
    f = mem.db.execute("SELECT * FROM findings WHERE id = ?", (fid,)).fetchone()
    if not f:
        return {"id": fid, "missing": True}
    src = mem.db.execute("SELECT s.kind, s.title, s.url, s.meta, fs.excerpt FROM finding_sources fs JOIN sources s"
                         " ON s.id = fs.source_id WHERE fs.finding_id = ? ORDER BY s.id LIMIT 1", (fid,)).fetchone()
    source = None
    if src:
        source = {"kind": src["kind"], "title": src["title"], "url": src["url"], "excerpt": src["excerpt"],
                  "revid": json.loads(src["meta"] or "{}").get("revid", "")}
    return {"id": fid, "text": f["text"], "topic": topics.get(f["topic_id"], ""), "stance": f["stance"],
            "relevance": f["relevance"], "certainty": certainty(f["confidence"]), "source": source}


def insights(mem, status: str = "live", topic: int | None = None, limit: int = 200) -> list[dict]:
    where, args = [], []
    if status == "live":
        where.append("status IN ('new', 'supported', 'weakened')")
    elif status and status != "all":
        where.append("status = ?"); args.append(status)
    if topic:
        where.append("topic_id = ?"); args.append(topic)
    rows = mem.db.execute("SELECT id FROM insights" + (" WHERE " + " AND ".join(where) if where else "")
                          + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
    topics = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM topics")}
    out = []
    for (iid,) in rows:
        i = mem.get_insight(iid)
        ev = [e for e in i["events"] if e["kind"] == "evidence"]
        out.append({"id": i["id"], "statement": i["statement"], "kind": i["kind"], "confidence": i["confidence"],
                    "status": i["status"], "topic": topics.get(i["topic_id"], ""), "created_at": i["created_at"],
                    "updated_at": i["updated_at"], "basis": len(i["basis"]), "questions": len(i["questions"]),
                    "evidence": len(ev), "verdict": i["trace"].get("grounding", {}).get("verdict", ""),
                    "strategy": i["trace"].get("selection", {}).get("strategy", "")})
    return out


def insight(mem, insight_id: int) -> dict | None:
    """One insight's full trail: why that material, the material (each finding back to its source),
    the reasoning steps and their checks, the grounding check, the questions it raised (and whether
    research has taken them up), its later history, and the model's raw thinking."""
    i = mem.get_insight(insight_id)
    if not i:
        return None
    topics = {r["id"]: r["name"] for r in mem.db.execute("SELECT id, name FROM topics")}
    tr = i["trace"]
    sel = tr.get("selection", {})
    material = [_finding_card(mem, fid, topics) for fid in sel.get("findings", i["basis"])]
    for m in material:
        m["basis"] = m["id"] in i["basis"]
    questions = []
    for qid in i["questions"]:
        q = mem.db.execute("SELECT id, text, topic_id FROM findings WHERE id = ?", (qid,)).fetchone()
        if not q:
            continue
        ep = mem.db.execute("SELECT id, started_at, outcome, stats FROM episodes WHERE angle = ? AND kind = 'research'"
                            " ORDER BY id LIMIT 1", (q["text"],)).fetchone()
        questions.append({"id": q["id"], "text": q["text"], "topic": topics.get(q["topic_id"], ""),
                          "researched": {"episode": ep["id"], "when": ep["started_at"], "outcome": ep["outcome"],
                                         "new": json.loads(ep["stats"]).get("new", 0)} if ep else None})
    events = []
    for e in i["events"]:
        e = dict(e)
        if e.get("findings"):
            e["finding_cards"] = [_finding_card(mem, f, topics) for f in e["findings"]]
        events.append(e)
    ep = mem.db.execute("SELECT id, started_at FROM episodes WHERE id = ?", (i["episode_id"],)).fetchone() if i["episode_id"] else None
    return {"id": i["id"], "statement": i["statement"], "kind": i["kind"], "confidence": i["confidence"],
            "status": i["status"], "topic": topics.get(i["topic_id"], ""), "created_at": i["created_at"],
            "episode": dict(ep) if ep else None,
            "selection": {"strategy": sel.get("strategy", ""), "why": sel.get("why", "")},
            "material": material, "steps": tr.get("steps", []), "grounding": tr.get("grounding", {}),
            "stray_citations": tr.get("stray_citations", []), "thinking": tr.get("thinking", ""),
            "model": tr.get("model", ""), "prompt_version": tr.get("prompt_version"),
            "questions": questions, "events": events}


# ---- reports -------------------------------------------------------------------------------------------
def reports(mem, kind: str = "", limit: int = 60) -> list[dict]:
    return [{"id": r["id"], "kind": r["kind"], "period_start": r["period_start"], "period_end": r["period_end"],
             "created_at": r["created_at"], "title": r["text"].splitlines()[0].lstrip("# ") if r["text"] else ""}
            for r in mem.reports(kind or None, limit=limit)]


def report(mem, report_id: int) -> dict | None:
    r = mem.db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return {**dict(r), "data": json.loads(r["data"])} if r else None


# ---- the people Piper knows (piper_memory/people.py) -----------------------------------------------------
# Reads and writes both go through a short-lived connection of their own (the dashboard's main store is
# read-only); people facts have no in-RAM index, so the dashboard can change them directly.
def _people(db_path):
    from piper_memory.people import People
    return People.open(db_path)


def _bank():
    from piper_brain.config import CONFIG, ROOT_DIR
    from piper_memory.people import load_bank
    return load_bank(ROOT_DIR / CONFIG["people"]["questions_file"])


def _self_bank():
    from piper_brain.config import CONFIG, ROOT_DIR
    from piper_memory.people import load_bank
    return load_bank(ROOT_DIR / CONFIG["people"]["self_questions_file"])


def _owner() -> str:
    from piper_brain.config import CONFIG
    return str(CONFIG["people"].get("owner") or "").strip()


def people_list(db_path) -> list[dict]:
    p = _people(db_path)
    try:
        return p.all()
    finally:
        p.close()


def person_detail(db_path, name: str) -> dict | None:
    p = _people(db_path)
    try:
        person = p.get(name)
        if not person:
            return None
        return {**person, "facts": p.facts(name, current_only=False), "questions": p.questions(name),
                "conversations": p.conversations(name, limit=10), "notes": p.notes(name)}
    finally:
        p.close()


def person_context(db_path, name: str, max_facts: int = 8) -> dict:
    """For conversation (the Orin): what Piper knows about `name` ({} if nothing)."""
    p = _people(db_path)
    try:
        from piper_brain.config import CONFIG
        return p.context(name, max_facts, float(CONFIG["people"].get("summary_days", 30))) or {}
    finally:
        p.close()


def pick_question(people, me, name: str, bank, self_bank, ask_min_hours: float, owner: str,
                  self_min_hours: float = 24, at=None) -> dict | None:
    """The one question for this visit. For the owner it alternates: about him, then about Piper herself
    (at most one about her a day), and so on - whichever is due and still has questions left."""
    q_person = people.next_question(name, bank, ask_min_hours, at=at)
    if not owner or name.strip().lower() != owner.lower() or not people.visit_due(name, ask_min_hours, at):
        return q_person
    q_self = me.next_question(self_bank, self_min_hours, at=at)
    last_person, last_self = people.last_question_at(name), me.last_asked()
    her_turn = last_self is None or (last_person is not None and last_person > last_self)
    if q_self and (her_turn or not q_person):
        return q_self
    return q_person


def next_question(db_path, name: str) -> dict:
    """The one question for this visit: {"question": {"id", "key", "text", "about"?} | None}."""
    from piper_brain.config import CONFIG
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        return {"question": pick_question(p, SelfStore(p.db, p.lock), name, _bank(), _self_bank(),
                                          float(CONFIG["people"]["ask_min_hours"]), _owner(),
                                          float(CONFIG["people"].get("self_min_hours", 24)))}
    finally:
        p.close()


def record_question(db_path, name: str, body: dict) -> bool:
    """What happened to the visit's question; body["about"] == "self" for a question about Piper."""
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        outcome = str(body.get("outcome", ""))
        if outcome not in ("answered", "declined"):
            return False
        answer = str(body.get("answer", ""))[:2000]
        if body.get("about") == "self":
            p.mark_asked(name, at=body.get("at"))
            return SelfStore(p.db, p.lock).record_question(int(body.get("id", 0)), outcome, answer, asked_of=name,
                                                           at=body.get("at"))
        return p.record_question(name, int(body.get("id", 0)), outcome, answer, at=body.get("at"))
    finally:
        p.close()


def self_context(db_path) -> dict:
    """For conversation (the Orin): what piper-mind knows about Piper - Steve's facts, her research brief."""
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        return SelfStore(p.db, p.lock).context()
    finally:
        p.close()


def self_detail(db_path) -> dict:
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        me = SelfStore(p.db, p.lock)
        me.seed_questions(_self_bank())
        from piper_memory.free_store import FreeStore
        free = FreeStore(p.db, p.lock).create()
        return {"facts": me.facts(current_only=False), "questions": me.questions(), "owner": _owner(),
                "free_time": {"paused": _free_paused(free), "choices": [{k: v for k, v in c.items() if k != "thinking"}
                                                                         for c in free.recent(60)]}}
    finally:
        p.close()


def _free_paused(free) -> bool:
    import sqlite3
    try:
        return free.paused()
    except sqlite3.OperationalError:                         # a database without research (no event log)
        return False


def pause_free_time(db_path, paused: bool) -> bool:
    """Steve's switch: while paused Piper gets no free time and doesn't talk about it; nothing is erased."""
    from piper_memory.free_store import FreeStore
    p = _people(db_path)
    try:
        FreeStore(p.db, p.lock).set_paused(paused)
        return True
    finally:
        p.close()


def delete_self_fact(db_path, fact_id: int) -> bool:
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        return SelfStore(p.db, p.lock).delete_fact(fact_id)
    finally:
        p.close()


def retire_self_question(db_path, qid: int) -> bool:
    from piper_memory.self_store import SelfStore
    p = _people(db_path)
    try:
        return SelfStore(p.db, p.lock).retire_question(qid)
    finally:
        p.close()


def add_conversation(db_path, body: dict) -> dict:
    p = _people(db_path)
    try:
        cid = p.add_conversation(body, _bank())
        return {"ok": True, "id": cid}
    finally:
        p.close()


def person_notes(db_path, name: str, question: str = "", everything: bool = False) -> dict:
    """For conversation: `name`'s notes that fit the question, or all of them."""
    p = _people(db_path)
    try:
        return {"notes": p.notes(name, limit=40) if everything else p.search_notes(name, question)}
    finally:
        p.close()


def add_note(db_path, name: str, body: dict) -> dict:
    p = _people(db_path)
    try:
        note = p.add_note(name, body.get("text", ""), body.get("said", ""), at=body.get("at"))
        return {"ok": bool(note), "note": note}
    finally:
        p.close()


def memories(db_path, name: str, about: str = "") -> dict:
    p = _people(db_path)
    try:
        return {"memories": p.memories(name, about)}
    finally:
        p.close()


def change_memory(db_path, name: str, body: dict) -> dict:
    p = _people(db_path)
    try:
        return {"ok": p.change_memory(name, body.get("key", ""), body.get("text", ""))}
    finally:
        p.close()


def add_visit_summary(db_path, cid: int, body: dict) -> dict:
    """The summary of a conversation, from the Orin (piper_memory/visit_summary.py)."""
    p = _people(db_path)
    try:
        return {"ok": p.set_summary(cid, body, made_by=str(body.get("made_by", "")))}
    finally:
        p.close()


def forget_person(db_path, name: str) -> dict:
    p = _people(db_path)
    try:
        return p.forget(name)
    finally:
        p.close()


def delete_person_fact(db_path, fact_id: int) -> bool:
    p = _people(db_path)
    try:
        return p.delete_fact(fact_id)
    finally:
        p.close()


def retire_person_question(db_path, question_id: int) -> bool:
    p = _people(db_path)
    try:
        return p.retire_question(question_id)
    finally:
        p.close()
