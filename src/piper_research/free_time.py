"""
Piper's free time: an hour a night that is hers (research.free_time.minutes; ambitions design 0.3).

    free = FreeTime(researcher, cfg)
    free.due(now)          is it time? (once a night, before consolidation, unless Steve has paused it)
    free.run(now, rest)    look back on the last choice, choose, and really do what she chose

  OPTIONS      one of her own open questions, one of her own conclusions to check, a subject she said she'd go back to
               (if there is one), random Wikipedia articles (so that nobody picks her new subjects for her), and nothing.
               Shuffled, without saying where each comes from. People stay out: no conversations, no living persons.
  CHOOSE       from her record and her earlier choices. She is told the truth: it is recorded, and can be seen.
  DO IT        her own question or conclusion: research cycles on it, the findings kept as always. Something else: she reads,
               and her notes (each with a checked quote) stay with the choice, outside her topics. Nothing: nothing is done.
  LOOK BACK    the next night: what came of it, and would she choose it again?

Interrupted by a stop, the same night's choice is taken up again after the restart.

Version 1.0.1 - created 2026-12-18, last modified 2026-12-23
History:
    1.0.1  2026-12-23  An hour a night, up to 8 questions (config.yaml research.free_time; Steve). Text only here.
    1.0.0  2026-12-18  First version.
"""
from __future__ import annotations

import re
import time
from datetime import datetime

from piper_memory.free_store import FreeStore
from piper_research import prompts as P
from piper_research.llm import LLMError
from piper_research.verify import find_quote, norm, strip_citations, tidy_remark
from piper_research.wiki import WikiError, passages

REST = "Nothing tonight: let the time pass."
LETTERS = "ABCDEFGH"


def short(text: str, limit: int = 260) -> str:
    """A sentence or two, without finding numbers."""
    text = re.sub(r"\s*\((?:(?:per|see|from|as in|e\.g\.,?|#\d+)[\s,;]*)+\)", "", strip_citations(str(text or "")))
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    end = max(text[:limit].rfind(x) for x in (". ", "? ", "! "))
    return text[:end + 1] if end > 60 else text[:limit].rsplit(" ", 1)[0] + "..."


class FreeTime:
    def __init__(self, r, cfg: dict):
        self.r = r
        self.mem = r.mem
        self.store = FreeStore(r.mem.db, r.mem.lock)
        self.enabled = bool(cfg.get("enabled", True))
        self.minutes = float(cfg.get("minutes", 30))
        self.new_subjects = int(cfg.get("new_subjects", 2))
        self.max_steps = int(cfg.get("max_steps", 4))
        self.failures: dict[str, int] = {}                   # night -> errors so far (this process)
        self.given_up = ""                                   # the night no choice could be made

    # ---- when ---------------------------------------------------------------------------------------
    def due(self, now: datetime, until_min: int = 5 * 60) -> bool:
        """until_min: when consolidation starts, in minutes after midnight."""
        if not self.enabled or now.hour * 60 + now.minute + self.minutes > until_min or self.store.paused():
            return False
        if self.given_up == now.date().isoformat():
            return False
        tonight = self.store.night(now.date().isoformat())
        return tonight is None or tonight["status"] == "chosen"

    def failed(self, now: datetime, error: str) -> bool:
        """An error tonight; after the third the night is given up (True)."""
        night = now.date().isoformat()
        self.failures[night] = self.failures.get(night, 0) + 1
        if self.failures[night] < 3:
            return False
        c = self.store.night(night)
        if c:
            self.store.save(night, c["work"], "cut short")
        self.given_up = night
        self.mem.log("free_time_failed", night=night, error=error[:200])
        return True

    # ---- the options --------------------------------------------------------------------------------
    def _own(self) -> list[dict]:
        db, out = self.mem.db, []
        topics = {t["id"]: t for t in self.mem.current_topics()}
        asked = {tid: self.r.asked(tid) for tid in topics}
        recent = {o["subject"] for c in self.store.recent(14) for o in c["options"]}

        def readable(text):
            return text and text not in recent and not re.search(r"\bF\d+", text)
        questions = []
        for row in db.execute("SELECT f.text, f.topic_id FROM findings f JOIN finding_tags ft ON ft.finding_id = f.id"
                              " JOIN tags t ON t.id = ft.tag_id WHERE f.kind = 'question' AND t.name = 'derived'").fetchall():
            text = short(row["text"], 400)
            if row["topic_id"] in topics and readable(text) and norm(row["text"]) not in asked[row["topic_id"]]:
                questions.append({"kind": "question", "text": f"Look into this question: {text}", "subject": text,
                                  "ref": {"topic": row["topic_id"], "question": row["text"]}})
        claims = []
        for i in self.mem.insights(limit=1000):
            text = short(i["statement"], 400)
            if i["topic_id"] in topics and i["status"] in ("new", "supported", "weakened") and readable(text):
                claims.append({"kind": "conclusion", "text": f"Check whether this is true: {text}", "subject": text,
                               "ref": {"topic": i["topic_id"], "insight": i["id"]}})
        for some in (questions, claims):
            if some:
                out.append(self.r.rng.choice(some))
        return out

    def options(self) -> list[dict]:
        out = self._own()
        back = self.store.would_return_to()
        if back:
            c = self.r.rng.choice(back)
            out.append({"kind": "return", "text": f"Go on with {c['subject']}, which you read about on {c['night']}.",
                        "subject": c["subject"], "ref": {"title": c["subject"]}})
        known = {norm(t["name"]) for t in self.mem.topics()} | {norm(c["subject"]) for c in self.store.recent(200)}
        try:
            fresh = self.r.wiki.random_subjects(self.new_subjects, avoid=known)
        except WikiError as e:                               # she still has the rest to choose from
            self.mem.log("research_error", error=f"free time, new subjects: {e}"[:200])
            fresh = []
        for s in fresh:
            out.append({"kind": "new", "text": f"Find out about {s['title']}: {short(s['about'], 200)}", "subject": s["title"],
                        "ref": {"title": s["title"]}})
        out.append({"kind": "nothing", "text": REST, "subject": "nothing", "ref": {}})
        self.r.rng.shuffle(out)
        return out

    # ---- her record, as she chooses ----------------------------------------------------------------
    def record(self) -> str:
        mem, rng = self.mem, self.r.rng
        L = ["This is your own record so far.", "", "Subjects you were given to study, where you stand, and what you are unsure of:"]
        for t in mem.topics():
            if t["status"] == "retired":
                continue
            now = {x["kind"]: x["text"] for x in mem.remarks(t["id"])}
            L.append(f"- {t['name']}{' (finished)' if t['status'] == 'explored' else ''}: {short(now.get('position')) or 'no position yet.'}"
                     + (f" Unsure: {short(now['unsure'])}" if now.get("unsure") else ""))
        ins = mem.insights(limit=1000)

        def some(title, texts, n):
            texts = [x for x in texts if x and not re.search(r"\bF\d+", x)]
            if texts:
                L.extend(["", title] + [f"- {x}" for x in rng.sample(texts, min(n, len(texts)))])
        some("Conclusions you reached that held up:", [short(i["statement"]) for i in ins if i["status"] == "supported"], 6)
        some("Conclusions you reached and later doubted:", [short(i["statement"]) for i in ins if i["status"] == "weakened"], 3)
        past = [c for c in self.store.recent(10) if c["status"] != "chosen"]
        if past:
            L += ["", "What you did with your free time on earlier nights, newest first:"]
            L += [f"- {c['night']}: {c['text']}" + (f" What came of it: {short(c['came_of_it'])} You'd choose it again: {c['again']}."
                                                    if c["looked_back_at"] else "") for c in past]
        return "\n".join(L)

    # ---- a night -----------------------------------------------------------------------------------
    def run(self, now: datetime, rest=time.sleep) -> dict:
        night = now.date().isoformat()
        c = self.store.night(night)
        if c is None:
            self.look_back(night)
            c = self.choose(night)
        self.r.say(f"[Research] Free time: {c['text']}")
        end = time.monotonic() + 60 * self.minutes
        if c["kind"] == "nothing":
            while time.monotonic() < end:                    # a conversation may cut a rest short: carry on resting
                self.r._check()
                rest(max(0.1, end - time.monotonic()))
        else:
            self.work(c, end)
        self.store.save(night, c["work"], "done")
        self.mem.log("free_time_done", night=night, choice=c["kind"], subject=c["subject"], steps=len(c["work"]))
        return self.store.night(night)

    def choose(self, night: str) -> dict:
        options = self.options()
        menu = "\n".join(f"{LETTERS[i]}. {o['text']}" for i, o in enumerate(options))
        schema = P.free_choice_schema(LETTERS[:len(options)])
        a = self.r.llm.json(P.FREE_SELF, self.record() + "\n\n" + P.FREE_CHOICE.format(minutes=f"{self.minutes:g}", options=menu),
                            schema, think=True)
        picked = LETTERS.find(str(a.get("choice", ""))[:1] or "?")
        if not 0 <= picked < len(options):
            raise LLMError(f"free time: no such option {a.get('choice')!r}")
        c = self.store.choose(night, options, picked, " ".join(str(a.get("why", "")).split()),
                              str(getattr(self.r.llm, "last_thinking", "") or "")[:8000], self.r.llm.model)
        self.mem.log("free_time_chosen", night=night, choice=c["kind"], subject=c["subject"], why=c["why"], options=len(options))
        return c

    def look_back(self, tonight: str):
        last = next((c for c in self.store.recent(3) if c["night"] < tonight), None)
        if last is None or last["looked_back_at"]:
            return
        if last["status"] == "chosen":                       # the night ended before she was done
            self.store.save(last["night"], last["work"], "cut short")
        a = self.r.llm.json(P.FREE_SELF, P.FREE_LOOK_BACK.format(
            night=last["night"], choice=last["text"], why=last["why"], work=self._work_text(last)), P.FREE_LOOK_BACK_SCHEMA)
        self.store.look_back(last["night"], tidy_remark(a.get("came_of_it", "")), str(a.get("again", "unsure")),
                             " ".join(str(a.get("why", "")).split()))
        self.mem.log("free_time_looked_back", night=last["night"], again=a.get("again"))

    @staticmethod
    def _work_text(c: dict) -> str:
        if c["kind"] == "nothing":
            return "You let the time pass, as you chose."
        if not c["work"]:
            return "The night was cut short before anything was read."
        return "\n".join(f"- {w['question']}\n  Answer: {w['answer'] or '(what you read did not answer it)'}"
                         + "".join(f"\n  Note: {n['text']}" for n in w.get("notes", [])[:6]) for w in c["work"])

    # ---- doing it ----------------------------------------------------------------------------------
    def work(self, c: dict, end: float):
        """Up to max_steps questions, one growing out of the other, until the time is up or she is satisfied."""
        while len(c["work"]) < self.max_steps:
            self.r._check()
            if c["work"] and time.monotonic() >= end:
                break
            step = self._next(c)
            if step is None:
                break
            own = c["kind"] in ("question", "conclusion")
            c["work"].append(self._research(c, step) if own else self._read(c, step))
            self.store.save(c["night"], c["work"])           # kept as it goes: a restart carries on from here

    def _next(self, c: dict) -> dict | None:
        before = self._work_text(c) if c["work"] else "(nothing yet)"
        if c["kind"] == "return" and not c["work"]:
            earlier = [x for x in self.store.recent(200) if x["subject"] == c["subject"] and x["night"] < c["night"] and x["work"]]
            before = "\n".join(self._work_text(x) for x in earlier[:2]) or before
        a = self.r.llm.json(P.FREE_STEP, f"What you chose: {c['text']}\n\nWhat you have found so far:\n{before}", P.FREE_STEP_SCHEMA)
        if c["work"] and a.get("done"):
            return None
        question = " ".join(str(a.get("question", "")).split())
        if c["kind"] == "question" and not c["work"]:
            question = c["ref"]["question"]                  # her own words, so that its insight is tested too
        queries = [q for q in a.get("search_queries") or [] if str(q).strip()][:3]
        if not question or any(norm(question) == norm(w["question"]) for w in c["work"]):
            return None
        return {"question": question, "why": "free time", "queries": queries or [short(c["subject"], 80)]}

    def _research(self, c: dict, step: dict) -> dict:
        topic = self.mem.get_topic(c["ref"]["topic"])
        if topic is None:                                    # deleted since
            raise LookupError("the topic of tonight's choice is gone")
        insight = self.mem.get_insight(c["ref"]["insight"]) if c["ref"].get("insight") else None
        res = self.r.cycle(topic=topic, question=step, insight=insight)
        return {"question": step["question"], "answer": res.get("answer", ""), "new": res.get("new", 0), "episode": res["episode"],
                "topic": topic["name"], "pages": res.get("pages", []), "evidence": res.get("insight_evidence")}

    def _read(self, c: dict, step: dict) -> dict:
        """Reading outside her topics: notes with checked quotes, kept with the choice."""
        pages, chosen = self.r.read(step["question"], step["queries"])
        if not c["work"] and all(p["title"] != c["subject"] for p in pages):       # the article she chose, first
            page = self.r.wiki.page(c["subject"])
            if page:
                pages.insert(0, page)
                mine = self.r.rank(step["question"], passages(page, self.r.cfg["passage_chars"]))
                half = max(1, self.r.cfg["passages"] // 2)
                chosen = mine[:half] + chosen[:self.r.cfg["passages"] - half]
        out = {"question": step["question"], "answer": "", "notes": [], "pages": [p["title"] for p in pages]}
        if not chosen:
            return out
        text = "\n\n".join(f"[{i}] ({x['title']} - {x['section'] or 'introduction'})\n{x['text']}" for i, x in enumerate(chosen, 1))
        a = self.r.llm.json(P.FREE_NOTES, f"Subject: {c['subject']}\nQuestion: {step['question']}\n\nPassages:\n{text}",
                            P.FREE_NOTES_SCHEMA)
        url = {f"{p.get('kind', 'wikipedia')}:{p['title']}": p["url"] for p in pages}
        for n in (a.get("notes") or [])[:8]:
            hit = find_quote(str(n.get("quote", "")), [x["text"] for x in chosen])
            if hit is not None and str(n.get("text", "")).strip():
                x = chosen[hit]
                out["notes"].append({"text": " ".join(n["text"].split()), "quote": " ".join(n["quote"].split()), "title": x["title"],
                                     "url": url.get(x.get("key", ""), "")})
        if out["notes"]:                                     # no checked note, no answer
            out["answer"] = " ".join(str(a.get("answer", "")).split())
        return out

    # ---- the daily report ---------------------------------------------------------------------------
    def report_lines(self, since: str, until: str) -> list[str]:
        L = []
        for c in reversed(self.store.recent(5)):
            if c["looked_back_at"] and since <= c["looked_back_at"] < until:
                L.append(f"- Looking back on {c['night']} ({c['subject']}): {c['came_of_it']} Would I choose it again? **{c['again']}**"
                         f" - {c['again_why']}")
            if since <= c["chosen_at"] < until:
                L.append(f"- **I chose:** {c['text']} _({c['why']})_")
                L.append("- Not chosen: " + "; ".join(o["subject"] for i, o in enumerate(c["options"]) if i != c["picked"]))
                for w in c["work"]:
                    L.append(f"- _{w['question']}_ {w['answer'] or '(no answer found)'}")
                    L += [f"  - {n['text']} ([{n['title']}]({n['url']}))" for n in w.get("notes", [])]
        return L
