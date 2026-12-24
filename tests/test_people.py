"""
The people Piper knows (people design 0.2, phase 1): the store, the one question, the digest, the
dashboard endpoints, the Orin's client and conversation log, the skill.

Version 1.0.0 - created 2026-12-01, last modified 2026-12-01
"""
import io
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from piper_brain.conversation_log import ConversationLog
from piper_brain.people_client import PeopleClient
from piper_memory.people import People, load_bank
from piper_research.llm import LLMError
from piper_research.people_digest import PeopleDigest, allowed, grounded
from piper_skills import Context
from piper_skills.get_to_know import GetToKnow, classify

BANK = [{"key": "fun", "text": "What do you like to do for fun?", "when": "first"},
        {"key": "age", "text": "How old are you?", "when": "later"},
        {"key": "learn", "text": "What should I learn about?", "when": "later"}]


@pytest.fixture
def db(tmp_path):
    return tmp_path / "mem.db"


@pytest.fixture
def people(db):
    p = People.open(db)
    yield p
    p.close()


def visit(who="Steve", lines=("Hi Piper", "What's the weather?"), start=1_800_000_000, question=None):
    turns = []
    for i, text in enumerate(lines):
        turns.append({"who": who, "role": "person", "text": text, "t": start + 10 * i})
        turns.append({"who": "Piper", "role": "piper", "text": "Sure.", "t": start + 10 * i + 5})
    return {"started_at": start, "ended_at": turns[-1]["t"], "turns": turns, "question": question or {}}


# ---- the store -----------------------------------------------------------------------------------------
def test_the_starter_bank_file_loads_first_questions_first(tmp_path):
    f = tmp_path / "q.yaml"
    f.write_text("later:\n  - key: b\n    text: Later?\nfirst:\n  - key: a\n    text: First?\n  - text: no key\n")
    assert [q["key"] for q in load_bank(f)] == ["a", "b"]
    assert load_bank(tmp_path / "missing.yaml") == []


def test_the_real_bank_has_no_food_and_starts_with_fun():
    from piper_brain.config import ROOT_DIR
    bank = load_bank(ROOT_DIR / "people_questions.yaml")
    assert bank[0]["key"] == "fun" and any(q["key"] == "age" for q in bank)
    assert not any("food" in q["text"].lower() or "eat" in q["text"].lower() for q in bank)
    assert len({q["key"] for q in bank}) == len(bank)


def test_a_conversation_creates_the_person_seeds_questions_and_counts_the_visit(people):
    cid = people.add_conversation(visit(), BANK)
    assert cid
    p = people.get("steve")
    assert p["name"] == "Steve" and p["visits"] == 1 and p["last_seen"]
    assert [q["key"] for q in people.questions("Steve")] == ["fun", "age", "learn"]
    assert people.add_conversation(visit(), BANK) == cid            # resent from the spool: stored once
    assert people.get("Steve")["visits"] == 1


def test_a_visit_where_only_piper_spoke_is_not_kept(people):
    v = visit(who="Someone")
    assert people.add_conversation(v, BANK) is None
    assert people.add_conversation({"turns": [{"who": "Piper", "role": "piper", "text": "Hello", "t": 1}]}) is None
    assert people.all() == []


def test_one_question_per_visit_in_order_never_repeated(people):
    t0 = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
    q = people.next_question("Anna", BANK, ask_min_hours=12, at=t0)
    assert q["key"] == "fun"                                        # a first meeting starts with the first set
    assert people.record_question("Anna", q["id"], "answered", "I play chess", at=t0.isoformat())
    assert people.next_question("Anna", BANK, 12, at=t0 + timedelta(hours=2)) is None     # not again today
    q2 = people.next_question("Anna", BANK, 12, at=t0 + timedelta(hours=13))
    assert q2["key"] == "age"
    qs = {x["key"]: x for x in people.questions("Anna")}
    assert qs["fun"]["status"] == "answered" and qs["fun"]["answer"] == "I play chess"
    assert people.get("Anna")["answered"] == 1


def test_declines_double_the_wait_and_answers_reset_it(people):
    t = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for i in range(2):
        q = people.next_question("Bo", BANK, 12, at=t)
        people.record_question("Bo", q["id"], "declined", at=t.isoformat())
        t += timedelta(hours=13)
    assert people.get("Bo")["declines_in_row"] == 2
    assert people.next_question("Bo", BANK, 12, at=t) is None             # 13 h after: now needs 24 h
    q = people.next_question("Bo", BANK, 12, at=t + timedelta(hours=12))
    assert q and q["key"] == "learn"                                      # declined ones are never asked again
    people.record_question("Bo", q["id"], "answered", "rockets", at=(t + timedelta(hours=12)).isoformat())
    assert people.get("Bo")["declines_in_row"] == 0


def test_a_retired_question_is_skipped_and_new_bank_questions_reach_everyone(people):
    people.person("Cy", BANK[:1])
    q = people.next_question("Cy", BANK[:1], 12)
    assert people.retire_question(q["id"])
    assert people.next_question("Cy", BANK[:1], 12) is None
    assert people.next_question("Cy", BANK, 12)["key"] == "age"


def test_facts_supersede_and_context_shows_current_ones_and_repeated_interests(people):
    people.add_conversation(visit(lines=("I build robots", "Tell me about the Crusades")), BANK)
    old = people.add_fact("Steve", "is building a rover", "work_and_projects")
    people.add_fact("Steve", "is building a robot head", "work_and_projects", replaces=old)
    a = people.add_fact("Steve", "the Crusades", "asks_about", kind="observed")
    ctx = people.context("Steve")
    assert ctx["facts"][0].startswith("is building a robot head (since ") and ctx["facts"][0].endswith("before: is building a rover)")
    assert len(ctx["facts"]) == 1 and ctx["often_asks_about"] == []
    people.confirm_fact(a)
    ctx = people.context("Steve")
    assert ctx["often_asks_about"] == ["the Crusades"]
    assert ctx["last_talk"]["they_said"][0] == "I build robots"
    assert people.context("Nobody") is None
    with pytest.raises(ValueError):
        people.add_fact("Steve", "has a cold", "health")


def test_forget_removes_everything_and_redacts_shared_conversations(people):
    people.add_conversation(visit("Steve", start=100), BANK)
    shared = visit("Steve", start=200)
    shared["turns"].append({"who": "Anna", "role": "person", "text": "I like chess", "t": 260})
    shared["question"] = {"person": "Steve", "id": 1, "text": "?", "answer": "x", "outcome": "answered"}
    people.add_conversation(shared, BANK)
    people.add_fact("Steve", "plays guitar", "hobbies")
    res = people.forget("steve")
    assert res["ok"] and res["facts"] == 1 and res["conversations"] == 1 and res["redacted"] == 1
    assert people.get("Steve") is None and people.questions("Steve") == []
    (c,) = people.conversations()
    assert c["people"] == ["Anna"] and all(t["who"] != "Steve" for t in c["turns"]) and c["question"] == {}
    assert people.forget("Steve") == {"ok": False}


def test_the_tables_appear_in_an_existing_memory_store(tmp_path):
    from piper_memory import MemoryStore
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA user_version=5")
    con.close()
    m = MemoryStore(path)
    assert m.db.execute("PRAGMA user_version").fetchone()[0] == 11
    assert m.db.execute("SELECT COUNT(*) FROM people").fetchone()[0] == 0


# ---- the digest ----------------------------------------------------------------------------------------
class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def json(self, system, user, schema, **kw):
        self.prompts.append(user)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_the_digest_keeps_allowed_facts_and_drops_the_rest(people):
    q = {"person": "Steve", "id": 1, "text": "What do you like to do for fun?", "answer": "I build robots", "outcome": "answered"}
    people.add_conversation(visit(lines=("I build robots", "I've been sick all week", "What is a radical pair?"),
                                  question=q), BANK)
    llm = FakeLLM([
        {"facts": [{"person": "Steve", "text": "builds robots", "category": "hobbies"},
                   {"person": "Steve", "text": "has been sick all week", "category": "hobbies"},      # sensitive
                   {"person": "Steve", "text": "his wife likes tennis", "category": "likes"},          # sensitive
                   {"person": "Anna", "text": "likes chess", "category": "likes"},                     # not a speaker
                   {"person": "Steve", "text": "earns a lot", "category": "money"},                    # category
                   {"person": "Steve", "text": "radical pairs", "category": "asks_about"}]},
        {"portrait": "Steve builds robots and is curious about physics."},
        {"summary": "Steve asked what a radical pair is.", "piper_said": "", "open": []}])
    res = PeopleDigest(people, llm).run()
    assert res["conversations"] == 1 and res["facts"] == 2 and res["dropped"] == 4 and res["portraits"] == 1
    facts = {f["text"]: f for f in people.facts("Steve")}
    assert set(facts) == {"builds robots", "radical pairs"}
    assert facts["radical pairs"]["kind"] == "observed" and facts["builds robots"]["confidence"] == 0.9
    assert "I build robots" in llm.prompts[0]                         # her question and the answer are shown
    assert people.get("Steve")["portrait"].startswith("Steve builds robots")
    assert people.undigested() == []
    (c,) = people.conversations()
    assert c["digest"]["why_dropped"] == {"sensitive": 2, "not a speaker": 1, "category": 1}


def test_the_digest_confirms_and_updates_known_facts(people):
    people.add_conversation(visit(start=100), BANK)
    known = people.add_fact("Steve", "builds robots", "hobbies")
    old = people.add_fact("Steve", "is building a rover", "work_and_projects")
    people.add_conversation(visit(start=900, lines=("I still build robots", "Now I'm building a robot head")), BANK)
    people.mark_digested(1)
    llm = FakeLLM([{"facts": [{"person": "steve", "text": "builds robots", "category": "hobbies", "same_as": known},
                              {"person": "Steve", "text": "is building a robot head", "category": "work_and_projects",
                               "replaces": old}]},
                   {"portrait": "Steve builds robots."}])
    res = PeopleDigest(people, llm).run()
    assert res["confirmed"] == 1 and res["updated"] == 1
    assert people.fact(known)["times"] == 2
    assert people.fact(old)["superseded_by"] and "[%d]" % known in llm.prompts[0]


def test_a_failing_conversation_is_retried_then_given_up(people):
    people.add_conversation(visit(), BANK)
    for n in range(3):
        res = PeopleDigest(people, FakeLLM([LLMError("down")])).run()
        assert res["errors"] == 1
    assert people.undigested() == []
    assert people.conversations()[0]["digest"]["attempts"] == 3


@pytest.mark.parametrize("text, why", [("plays guitar", None), ("goes to church on Sundays", "sensitive"),
                                       ("is 12", None), ("x", "length")])
def test_allowed(text, why):
    assert allowed({"person": "Steve", "text": text, "category": "hobbies"}, {"steve"}) == why


# ---- the dashboard endpoints ---------------------------------------------------------------------------
def test_dashboard_people_endpoints(db, monkeypatch):
    from piper_dashboard import api
    from piper_dashboard.server import Dashboard
    monkeypatch.setattr(api, "_bank", lambda: BANK)
    dash = Dashboard(db)
    assert dash.post("/api/conversations", visit("Mary Ann"))["ok"]
    assert [p["name"] for p in dash.handle("/api/people", {})] == ["Mary Ann"]
    q = dash.handle("/api/people/Mary%20Ann/next_question", {})["question"]
    assert q["key"] == "fun"
    assert dash.post("/api/people/Mary%20Ann/question", {"id": q["id"], "outcome": "answered", "answer": "chess"})["ok"]
    assert dash.handle("/api/people/Mary%20Ann/next_question", {})["question"] is None
    detail = dash.handle("/api/people/Mary%20Ann", {})
    assert detail["questions"][0]["answer"] == "chess" and len(detail["conversations"]) == 1
    assert dash.handle("/api/people/Mary%20Ann/context", {})["name"] == "Mary Ann"
    assert dash.handle("/api/people/Nobody", {}) == {"error": "unknown person"}
    assert dash.post("/api/people/Mary%20Ann/forget", {})["ok"]
    assert dash.handle("/api/people", {}) == []


# ---- the Orin's side -----------------------------------------------------------------------------------
class FakeMind:
    """A stand-in for piper-mind's dashboard: records requests, answers from a table, or is down."""
    def __init__(self):
        self.down = False
        self.posts = []
        self.answers = {}

    def __call__(self, req, timeout=0):
        if self.down:
            raise OSError("unreachable")
        path = req.full_url.split("8080", 1)[1]
        if req.data is not None:
            self.posts.append((path, json.loads(req.data)))
            return io.BytesIO(b'{"ok": true}')
        return io.BytesIO(json.dumps(self.answers.get(path, {})).encode())


def client(tmp_path, mind, clock=lambda: 1000.0):
    return PeopleClient({"enabled": True, "spool_dir": str(tmp_path / "spool"), "context_cache_s": 300},
                        mind_url="http://mind:8080", opener=mind, clock=clock)


def test_the_client_spools_while_piper_mind_is_away_and_sends_in_order(tmp_path):
    mind = FakeMind()
    c = client(tmp_path, mind)
    mind.down = True
    assert not c.send_conversation({"turns": [1]})
    assert not c.record_question("Steve", 3, "answered", "robots")
    assert len(list((tmp_path / "spool").glob("*.json"))) == 2
    mind.down = False
    assert c.send_conversation({"turns": [2]})
    assert [p for p, _ in mind.posts] == ["/api/conversations", "/api/people/Steve/question", "/api/conversations"]
    assert list((tmp_path / "spool").glob("*.json")) == []


def test_the_client_caches_context_and_keeps_it_when_mind_goes_away(tmp_path):
    t = [1000.0]
    mind = FakeMind()
    mind.answers["/api/people/Steve/context"] = {"name": "Steve", "facts": ["builds robots"]}
    c = client(tmp_path, mind, clock=lambda: t[0])
    assert c.context("Steve")["facts"] == ["builds robots"]
    mind.down = True
    t[0] += 1000                                               # stale - but better than nothing
    assert c.context("Steve")["facts"] == ["builds robots"]
    assert c.context(None) == {} and c.next_question("Steve") is None


def test_a_conversation_log_is_one_visit():
    t = [10.0]
    log = ConversationLog(clock=lambda: t[0])
    log.add("Piper", "Piper assistant is online.", "piper")
    assert log.finish() is None                                # only Piper spoke
    log.add("Steve", "Hi Piper")
    t[0] = 20.0
    log.add("Piper", "Hi Steve", "piper")
    log.note_question({"person": "Steve", "id": 1, "outcome": "declined"})
    p = log.finish()
    assert p["started_at"] == 10.0 and p["ended_at"] == 20.0 and len(p["turns"]) == 2 and p["question"]["id"] == 1
    assert log.finish() is None


# ---- the skill -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("answer, kind", [
    ("I like building robots", "answered"), ("Chess, mostly.", "answered"), ("12", "answered"),
    ("", "declined"), ("Not now", "declined"), ("I'd rather not say", "declined"), ("no", "declined"),
    ("What's the weather like?", "request"), ("Can you set a timer for ten minutes", "request"),
    ("Goodbye", "goodbye")])
def test_classify(answer, kind):
    assert classify(answer) == kind


class FakePeople:
    on = True

    def __init__(self, q=None):
        self.q = q or {"id": 7, "key": "fun", "text": "What do you like to do for fun?"}
        self.recorded = []

    def next_question(self, name):
        return self.q

    def record_question(self, name, qid, outcome, answer="", about="person"):
        self.recorded.append((name, qid, outcome, answer))
        return True


def skill(replies, people=None, clock=lambda: 0.0):
    said, noted = [], []
    replies = list(replies)
    ctx = Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: replies.pop(0) if replies else "",
                  vision=None)
    return GetToKnow(ctx, people or FakePeople(), clock=clock, on_asked=noted.append), said, noted


def test_get_to_know_asks_records_and_thanks():
    g, said, noted = skill(["I build robots"])
    res = g.ask("Steve")
    assert said[0] == "What do you like to do for fun?" and len(said) == 2
    assert res["outcome"] == "answered" and g.people.recorded == [("Steve", 7, "answered", "I build robots")]
    assert noted == [res]
    assert g.due("Steve") is None                              # not twice in a day, even if piper-mind would


def test_get_to_know_hands_back_a_request_and_takes_no_for_an_answer():
    g, said, _ = skill(["What's the weather like?"])
    assert g.ask("Steve")["outcome"] == "declined"
    assert g.take_pending() == "What's the weather like?" and g.take_pending() is None
    assert said == ["What do you like to do for fun?"]
    g, said, _ = skill(["Not now"])
    g.ask("Anna")
    assert said[-1] == "No problem." and g.people.recorded[0][2:] == ("declined", "")


def chatty(replies, n, people=None):
    """A GetToKnow whose model words follow-ups ("F1?", "F2?" ...) and wants n of them."""
    said, replies = [], list(replies)
    count = iter(range(1, 99))
    def compose(situation, fallback, user=None, must_include=None, no_question=False):
        if fallback == "":                                   # a follow-up question
            return f"F{next(count)}?"
        return fallback
    ctx = Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: replies.pop(0) if replies else "",
                  vision=None, compose=compose)
    import random
    return GetToKnow(ctx, people or FakePeople(), followups=(n, n), rng=random.Random(0)), said


def test_follow_ups_make_it_a_short_conversation():
    g, said = chatty(["I build robots", "Mostly small desk ones", "No", "About a year"], 3)
    res = g.ask("Steve")
    assert said[:4] == ["What do you like to do for fun?", "F1?", "F2?", "F3?"] and len(said) == 5   # + her reaction
    assert [f["answer"] for f in res["followups"]] == ["Mostly small desk ones", "No", "About a year"]
    assert "then asked: F3? - answered: About a year" in g.people.recorded[0][3]
    assert res["outcome"] == "answered"


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_the_number_of_follow_ups_varies(n):
    g, said = chatty(["a", "b", "c", "d", "e"], n)
    assert len(g.ask("Steve")["followups"]) == n


def test_follow_ups_end_on_a_decline_a_request_a_goodbye_or_silence():
    g, said = chatty(["I build robots", "I'd rather not say"], 4)
    res = g.ask("Steve")
    assert said[-1] == "No problem." and res["followups"] == [] and res["outcome"] == "answered"
    g, said = chatty(["I build robots", "What's the weather like?"], 4)
    g.ask("Steve")
    assert g.take_pending() == "What's the weather like?"
    g, said = chatty(["I build robots", "Bye"], 4)
    assert g.ask("Steve")["goodbye"]
    g, said = chatty(["I build robots", ""], 4)
    g.ask("Steve")
    assert said == ["What do you like to do for fun?", "F1?"]        # they moved on: nothing more


def test_no_follow_ups_when_the_model_cant_word_them():
    g, said, _ = skill(["I build robots"])                     # the default compose: fallbacks only
    g.followups = (4, 4)
    assert g.ask("Steve")["followups"] == [] and len(said) == 2


def test_get_to_know_does_nothing_when_off_or_unreachable():
    p = FakePeople()
    p.on = False
    g, said, _ = skill(["x"], people=p)
    assert g.ask("Steve") is None and said == []


# ---- meeting people, with the question -----------------------------------------------------------------
def test_welcome_back_with_her_question_and_new_people_get_the_first_one(tmp_path, monkeypatch):
    from piper_skills import meet_person as mp
    from test_meet_person import FakeVision
    monkeypatch.setattr(mp, "PROFILES_DIR", tmp_path)
    said = []
    replies = ["I play chess"]
    ctx = Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: replies.pop(0) if replies else "",
                  vision=FakeVision(who="Steve"))
    g = GetToKnow(ctx, FakePeople())
    m = mp.MeetPerson(ctx, people=None, get_to_know=g)
    assert m.on_idle() == "Steve"
    assert said[0] in ("Welcome back, Steve!", "Hi Steve, good to see you again!")
    assert said[1] == "What do you like to do for fun?" and "How can I help" not in " ".join(said)

    said.clear()
    replies[:] = ["Anna", "yes", "drawing"]
    ctx.vision.p.update(who="", track=2)
    m2 = mp.MeetPerson(ctx, get_to_know=GetToKnow(ctx, FakePeople()))
    assert m2.on_idle() is None and said == []                # since 1.5.0: only once spoken to
    assert m2.gate("Piper, what time is it?") == (False, "Anna")
    assert "Got it. I'll remember you, Anna." in said and said[-2] == "What do you like to do for fun?"


def test_what_do_you_know_about_me_and_forget_me_forgets_knowledge_too(tmp_path, monkeypatch):
    from piper_skills import meet_person as mp
    from test_meet_person import FakeVision

    class P:
        forgot = []

        def context(self, name):
            return {"portrait": "Steve builds robots."}

        def forget(self, name):
            self.forgot.append(name)
            return True

    said = []
    ctx = Context(say=lambda t, mood="neutral": said.append(t), hear=lambda: "", vision=FakeVision(who="Steve"))
    m = mp.MeetPerson(ctx, people=P())
    assert m.handle_command("Piper, what do you know about me?", "Steve")
    assert said[-1] == "Steve builds robots."
    assert m.handle_command("Forget everything about me", "Steve")
    assert P.forgot == ["Steve"] and ctx.vision.forgotten == ["Steve"] and "what I knew about you" in said[-1]
    assert mp.describe("Bo", {}) == "Not much yet, Bo. We're still getting to know each other."
    assert mp.describe("Bo", {"facts": ["plays chess", "is 12"]}) == "A little so far: plays chess, and is 12."


# ---- 1.4.0 (2026-12-19): facts only from the person's own words ------------------------------------------
def test_a_fact_from_pipers_own_lines_or_invented_is_dropped(people):
    """2026-12-19: her own words and an invented year were stored as things Steve had said."""
    conv = visit(lines=("I build robots", "Yes, that sounds right"))
    conv["turns"][1]["text"] = "I hope to become a more intuitive household assistant."       # Piper's line
    people.add_conversation(conv, BANK)
    llm = FakeLLM([
        {"facts": [{"person": "Steve", "text": "hopes Piper becomes a more intuitive household assistant", "category": "plans"},
                   {"person": "Steve", "text": "is 75", "category": "age"},
                   {"person": "Steve", "text": "builds robots", "category": "hobbies"}]},
        {"portrait": "Steve builds robots."},
        {"summary": "Steve said he builds robots.", "piper_said": "", "open": []}])
    res = PeopleDigest(people, llm).run()
    assert res["dropped"] == 2 and [f["text"] for f in people.facts("Steve")] == ["builds robots"]
    assert people.conversations()[0]["digest"]["why_dropped"] == {"not said": 2}


@pytest.mark.parametrize("fact, said, ok", [
    ("builds robots", "I build robots", True),
    ("radical pairs", "What is a radical pair?", True),
    ("is 75", "I'm 57", False),
    ("is 12", "I am 12", True),
    ("you live in Charlotte, North Carolina", "I live in Charlotte, North Carolina.", True),
    ("you hope to become a more intuitive and helpful household assistant", "I just hope you'll be a helpful assistant.", False),
    ("you were first switched on in 2023", "", False),
    ("you were built by Steve to learn more about artificial intelligence", "to learn more about artificial intelligence.", True),
])
def test_grounded(fact, said, ok):
    assert grounded(fact, said) == ok


def test_a_pleasantry_is_not_recorded_as_the_answer():
    """2026-12-19: "Good to see you also." was recorded as the answer to "Which room am I in?"."""
    g, said, noted = skill(["Good to see you also."])
    res = g.ask("Steve")
    assert res["outcome"] == "unclear" and g.people.recorded == [] and len(said) == 1     # asked, then let go
    assert noted == [res] and g.due("Steve") is None                                    # not again today


@pytest.mark.parametrize("text, kind", [("Good to see you also.", "unclear"), ("I don't need anything right now.", "unclear"),
                                        ("Thanks!", "unclear"), ("Hi Piper", "unclear"), ("I build robots", "answered"),
                                        ("Okay, I live in Charlotte", "answered"), ("no", "declined"), ("not now", "declined")])
def test_classify_pleasantries(text, kind):
    assert classify(text) == kind
