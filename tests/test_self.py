"""
Piper herself (self design 0.2) and quiet by voice: the mode phrases, her questions about herself
(Steve only, alternating, one a day), the digest's self step, the research brief, the prompt block.

Version 1.1.0 - created 2026-12-01, last modified 2026-12-18 (1.1.0: the maintenance window)
"""
from datetime import datetime, timedelta, timezone

import pytest

from piper_brain.modes import is_go_quiet, is_return
from piper_brain.self_model import changed_mind_text, maintenance_text, self_text
from piper_dashboard.api import pick_question
from piper_memory import MemoryStore
from piper_memory.people import People
from piper_memory.self_store import SelfStore, changed_mind, first_sentence, research_brief
from piper_research.people_digest import PeopleDigest

BANK = [{"key": "fun", "text": "What do you like to do for fun?"}, {"key": "age", "text": "How old are you?"}]
SELF_BANK = [{"key": "town", "text": "Which town do we live in?"}, {"key": "why", "text": "Why did you build me?"}]


# ---- quiet by voice ------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["Piper, please go quiet", "Hey Piper, can you be quiet for a while?",
                                  "Piper do not disturb", "Piper, stop talking", "piper quiet mode please"])
def test_go_quiet(text):
    assert is_go_quiet(text)


@pytest.mark.parametrize("text", ["why do owls go quiet at dawn", "tell me how to be quiet in a library",
                                  "Piper, what's the weather?", ""])
def test_not_go_quiet(text):
    assert not is_go_quiet(text)


def test_return_phrases():
    assert is_return("Piper, I have a question") and is_return("Piper, wake up") and is_return("piper you can talk again")
    assert not is_return("Piper, what time is it?")


# ---- her questions about herself -----------------------------------------------------------------------
@pytest.fixture
def stores(tmp_path):
    p = People.open(tmp_path / "m.db")
    yield p, SelfStore(p.db, p.lock)
    p.close()


def ask(p, me, name, at, outcome="answered"):
    q = pick_question(p, me, name, BANK, SELF_BANK, 12, "Steve", 24, at=at)
    if q:
        if q.get("about") == "self":
            p.mark_asked(name, at=at.isoformat())
            me.record_question(q["id"], outcome, "x", asked_of=name, at=at.isoformat())
        else:
            p.record_question(name, q["id"], outcome, "x", at=at.isoformat())
    return q


def test_steve_alternates_between_himself_and_her_one_about_her_a_day(stores):
    p, me = stores
    t = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)
    kinds = []
    for h in (0, 2, 13, 26, 39, 52):                     # visits: 2 h is too soon after the first
        q = ask(p, me, "Steve", t + timedelta(hours=h))
        kinds.append(q.get("about", "person") if q else None)
    assert kinds == ["self", None, "person", "self", "person", None]     # 52 h: both lists used up
    assert [q["status"] for q in me.questions()] == ["answered", "answered"]


def test_only_steve_is_asked_about_her(stores):
    p, me = stores
    q = ask(p, me, "Anna", datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert q and q.get("about") is None and me.questions() == []


def test_when_his_own_questions_run_out_she_still_asks_about_herself(stores):
    p, me = stores
    t = datetime(2026, 12, 1, tzinfo=timezone.utc)
    p.person("Steve", BANK)
    for q in p.questions("Steve"):
        p.retire_question(q["id"])
    assert ask(p, me, "Steve", t)["about"] == "self"
    assert ask(p, me, "Steve", t + timedelta(hours=13)) is None    # not two about her in a day
    assert ask(p, me, "Steve", t + timedelta(hours=25))["key"] == "why"


# ---- the digest's self step ----------------------------------------------------------------------------
class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def json(self, system, user, schema, **kw):
        self.prompts.append((system, user))
        return self.replies.pop(0)


def test_the_digest_learns_what_steve_tells_her_about_herself(stores):
    p, me = stores
    q = {"person": "Steve", "id": 1, "text": "Which town do we live in?", "answer": "Asheville", "outcome": "answered",
         "about": "self"}
    p.add_conversation({"started_at": 100, "ended_at": 200, "question": q, "turns": [
        {"who": "Steve", "role": "person", "text": "Asheville. I built you to be a research companion.", "t": 100}]})
    llm = FakeLLM([{"facts": []},
                   {"facts": [{"text": "you live in Asheville", "category": "place"},
                              {"text": "you live at 12 Elm Street", "category": "place"},                # too fine
                              {"text": "Steve built you to be a research companion", "category": "origin"},
                              {"text": "you are a good robot", "category": "feelings"}]}])           # category
    res = PeopleDigest(p, llm, owner="Steve").run()
    assert res["self_facts"] == 2 and res["dropped"] == 2
    assert {f["text"] for f in me.facts()} == {"you live in Asheville", "Steve built you to be a research companion"}
    assert "Asheville" in llm.prompts[1][1] and "about herself" in llm.prompts[1][1]


def test_no_self_step_without_the_owner(stores):
    p, me = stores
    p.add_conversation({"started_at": 100, "ended_at": 200, "turns": [{"who": "Anna", "role": "person", "text": "Hi", "t": 100}]})
    llm = FakeLLM([{"facts": []}])
    assert PeopleDigest(p, llm, owner="Steve").run()["self_facts"] == 0 and len(llm.prompts) == 1


# ---- the research brief and the prompt block -----------------------------------------------------------
def test_research_brief_from_the_research_tables(tmp_path):
    mem = MemoryStore(tmp_path / "r.db")
    now = datetime.now(timezone.utc).isoformat()
    with mem.db:
        for i, (name, status, stage, mastery) in enumerate([("Birds", "resting", "mature", ""), ("Death", "explored", "explored", ""),
                                                             ("AI minds", "active", "explore", "candidate"), ("Old", "retired", "retired", "")], 1):
            mem.db.execute("INSERT INTO topics (id, name, status, stage, mastery, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (i, name, status, stage, mastery, now, now))
        mem.db.execute("INSERT INTO remarks (topic_id, kind, text, written_at) VALUES (1, 'position', 'Two systems work together. More.', ?)", (now,))
        mem.db.execute("INSERT INTO remarks (topic_id, kind, text, written_at) VALUES (NULL, 'overnight', 'I read about robins.', ?)", (now,))
    b = research_brief(mem.db)
    assert [t["name"] for t in b["in_progress"]] == ["Birds", "AI minds"]
    assert b["in_progress"][0]["position"] == "Two systems work together."
    assert b["deeply_explored"] == ["Death"] and b["mastery_candidate"] == "AI minds" and b["overnight"] == "I read about robins."


def test_the_prompt_block():
    mind = {"facts": [{"text": "you live in Asheville", "category": "place"}],
            "life": {"people_known": 3, "conversations": 12, "first_conversation": "2026-11-01T00:00:00+00:00"},
            "research": {"in_progress": [{"name": "Birds", "status": "resting", "stage": "mature", "position": "Two systems."}],
                         "deeply_explored": ["Death"], "mastery_candidate": None, "overnight": "I read about robins."}}
    t = self_text(mind, body="you run on a Jetson", models="you think with qwen3:14b", schedule="", uptime_h=5)
    assert "ABOUT YOURSELF" in t and "- You live in Asheville." in t and "- You run on a Jetson." in t
    assert "Birds (resting): Two systems." in t and "Deeply explored (mastered): Death" in t and "Last night: I read" in t
    assert "never invent" in t
    assert self_text({}) == ""


def test_maintenance_window_is_told_truthfully():
    t = maintenance_text("14:00-15:00", datetime(2026, 12, 18, 14, 10))
    assert "between 2:00 PM and 3:00 PM" in t and "2:10 PM on Friday, December 18, inside that window" in t
    assert "outside that window" in maintenance_text("14:00-15:00", datetime(2026, 12, 18, 15, 0))
    assert "inside" in maintenance_text("23:30-00:30", datetime(2026, 12, 18, 0, 10))
    assert maintenance_text("", datetime.now()) == "" and maintenance_text("later", datetime.now()) == ""
    assert "- Every day between 2:00 PM" in self_text({}, maintenance=t)


def test_first_sentence():
    assert first_sentence("One. Two.") == "One." and first_sentence("no stop") == "no stop"
    assert first_sentence("x " * 200, limit=20).endswith("...")


# ---- 2026-12-19: facts about her only from Steve's words; what she has changed her mind about ---------------
def test_her_own_words_never_become_facts_about_her(stores):
    p, me = stores
    p.add_conversation({"started_at": 100, "ended_at": 200, "turns": [
        {"who": "Piper", "role": "piper", "text": "I hope to become a more intuitive and helpful household assistant.", "t": 100},
        {"who": "Steve", "role": "person", "text": "Sure. You live in Charlotte.", "t": 110}]})
    llm = FakeLLM([{"facts": []},
                   {"facts": [{"text": "you hope to become a more intuitive and helpful household assistant", "category": "hopes"},
                              {"text": "you were first switched on in 2023", "category": "history"},
                              {"text": "you live in Charlotte", "category": "place"}]}])
    res = PeopleDigest(p, llm, owner="Steve").run()
    assert res["self_facts"] == 1 and {f["text"] for f in me.facts()} == {"you live in Charlotte"}
    assert 'Lines marked "Piper"' in llm.prompts[1][0]


def _insight(mem, iid, statement, status, updated, topic=1):
    mem.db.execute("INSERT INTO insights (id, topic_id, statement, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                   (iid, topic, statement, status, updated, updated))


def test_changed_mind_from_her_insights(tmp_path):
    mem = MemoryStore(tmp_path / "c.db")
    assert changed_mind(mem.db) is None
    with mem.db:
        mem.db.execute("INSERT INTO topics (id, name, status, stage, created_at, updated_at) VALUES (1, 'Birds', 'active', 'explore', 'x', 'x')")
        _insight(mem, 1, "Robins use one compass. Details.", "weakened", "2026-12-01")
        _insight(mem, 2, "Magnetite does it all.", "dropped", "2026-12-10")
        _insight(mem, 3, "Two systems work together.", "supported", "2026-12-11")
        _insight(mem, 4, "Old idea.", "weakened", "2026-11-01")
    c = changed_mind(mem.db)
    assert c["count"] == 3 and [x["statement"] for x in c["recent"]] == ["Magnetite does it all.", "Robins use one compass."]
    assert research_brief(mem.db)["changed_mind"] == c
    t = changed_mind_text(c)
    assert "weakened or overturned 3 of your own conclusions" in t and '"Magnetite does it all." (Birds, dropped)' in t
    block = self_text({"research": {"in_progress": [], "changed_mind": c}})
    assert "YOUR RESEARCH" in block and "You have changed your mind" in block
