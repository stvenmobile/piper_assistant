"""
Visit summaries, the fresh start of a visit, and "forget me" clearing everything (decision log 2026-12-15).

Version 1.0.0 - created 2026-12-15, last modified 2026-12-15
"""
import json
from urllib.parse import parse_qs
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import HumanMessage

from piper_brain import deep_think
from piper_brain.conversation_log import ConversationLog
from piper_brain.journal import ActivityJournal
from piper_brain.people_client import PeopleClient
from piper_brain.state import create_initial_state, start_visit
from piper_brain.visit_summarizer import finish_visit
from piper_dashboard import api
from piper_memory.people import People
from piper_memory.visit_summary import clean, worth_summarizing
from piper_research.llm import LLMError
from piper_research.people_digest import PeopleDigest
from piper_vision.transcript import Transcript

GOOD = {"summary": "Steve asked how robins sense north. You explained cryptochrome.",
        "piper_said": "You said you find the quantum part the most exciting.", "open": ["how the two systems combine"]}


@pytest.fixture
def people(tmp_path):
    p = People.open(tmp_path / "mem.db")
    yield p
    p.close()


def visit(who=("Steve",), text="How do robins find north in the dark?", ago_h=1.0):
    t = (datetime.now(timezone.utc) - timedelta(hours=ago_h)).timestamp()
    turns = []
    for i, w in enumerate(who):
        turns += [{"who": w, "role": "person", "text": text, "t": t + 20 * i},
                  {"who": "Piper", "role": "piper", "text": "With cryptochrome.", "t": t + 20 * i + 5}]
    return {"started_at": t, "ended_at": turns[-1]["t"], "turns": turns, "question": {}}


class LLM:
    model = "fake"

    def __init__(self, reply=None):
        self.reply, self.calls = reply, []

    def json(self, system, user, schema, **kw):
        self.calls.append(user)
        if self.reply is None:
            raise LLMError("away")
        if "summary" in schema["properties"]:
            return self.reply
        return {"facts": [], "portrait": ""}


# ---- what may be stored --------------------------------------------------------------------------------
def test_clean_drops_sensitive_sentences_and_bad_shapes():
    s = clean({"summary": "He is building a rover. He said his doctor called.", "piper_said": "You said money is tight.",
               "open": ["the lidar height", "his salary", "x"]})
    assert s == {"summary": "He is building a rover.", "piper_said": "", "open": ["the lidar height"]}
    assert clean(None)["summary"] == "" and clean({"summary": "His doctor called.", "open": ["a thing"]})["open"] == []


def test_a_lone_thank_you_is_not_a_visit_to_remember():
    assert not worth_summarizing(visit(text="Thank you.")["turns"]) and worth_summarizing(visit()["turns"])


# ---- the store -----------------------------------------------------------------------------------------
def test_context_carries_summaries_newest_first_and_quotes_only_an_unsummarized_visit(people):
    a = people.add_conversation(visit(ago_h=30))
    b = people.add_conversation(visit(ago_h=2, text="What did you read about octopuses last night?"))
    ctx = people.context("Steve")
    assert ctx["recent_visits"] == [] and ctx["visits"] == 2 and ctx["last_talk"]["they_said"] == ["What did you read about octopuses last night?"]
    assert people.set_summary(a, GOOD) and people.set_summary(b, {**GOOD, "summary": "You talked about octopuses."})
    ctx = people.context("Steve")
    assert [v["summary"] for v in ctx["recent_visits"]] == ["You talked about octopuses.", GOOD["summary"]]
    assert ctx["last_talk"] is None and ctx["recent_visits"][0]["open"] == GOOD["open"]
    assert not people.set_summary(999, GOOD)


def test_old_summaries_stay_out_and_old_open_ends_are_dropped(people):
    for h in (24 * 40, 24 * 10):
        people.set_summary(people.add_conversation(visit(ago_h=h)), GOOD)
    v = people.context("Steve")["recent_visits"]
    assert len(v) == 1 and v[0]["open"] == []


def test_someone_elses_visits_are_never_shown(people):
    people.set_summary(people.add_conversation(visit(who=("Anna",))), GOOD)
    people.add_conversation(visit(ago_h=3))
    assert people.context("Steve")["recent_visits"] == []


def test_forget_takes_the_summaries_and_they_are_not_written_again(people):
    alone = people.add_conversation(visit())
    shared = people.add_conversation(visit(who=("Steve", "Anna"), ago_h=5))
    for c in (alone, shared):
        people.set_summary(c, GOOD)
    assert people.context("Anna")["recent_visits"][0]["with"] == ["Steve"]
    people.forget("Steve")
    assert people.summary(alone) is None and people.summary(shared)["summary"] == ""
    assert people.unsummarized() == [] and people.context("Anna")["recent_visits"] == []


def test_the_digest_writes_the_missing_ones_and_retries_failures(people):
    cid = people.add_conversation(visit())
    people.add_conversation(visit(text="Thank you.", ago_h=3))
    assert PeopleDigest(people, LLM(None)).run()["summaries"] == 0 and people.summary(cid) is None
    assert PeopleDigest(people, LLM(GOOD)).run()["summaries"] == 1
    assert people.summary(cid)["summary"] == GOOD["summary"]
    assert PeopleDigest(people, LLM(GOOD)).run()["summaries"] == 0


# ---- the Orin ------------------------------------------------------------------------------------------
class Mind:
    """piper-mind's endpoints, over the real store."""
    def __init__(self, db):
        self.db, self.up, self.paths = db, True, []

    def __call__(self, req, timeout=None):
        from piper_dashboard.server import Dashboard
        if not self.up:
            raise OSError("away")
        path = req.full_url.replace("http://mind", "")
        self.paths.append(path)
        d = Dashboard(self.db)
        route, _, query = path.partition("?")
        out = d.handle(route, parse_qs(query)) if req.data is None else d.post(path, json.loads(req.data))

        class R:
            def __enter__(s): return s
            def __exit__(s, *a): pass
            def read(s): return json.dumps(out).encode()
        return R()


@pytest.fixture
def mind(tmp_path):
    return Mind(tmp_path / "mem.db")


@pytest.fixture
def client(tmp_path, mind):
    return PeopleClient({"enabled": True, "spool_dir": str(tmp_path / "spool")}, "http://mind", opener=mind)


class Research:
    def __init__(self, busy):
        self.busy = busy

    def researching(self):
        return self.busy


def test_a_visit_ends_summarized_and_the_next_one_knows_it(client):
    assert client.context("Steve") == {}                                       # cached: nothing known yet
    assert finish_visit(visit(), client, Research(False), LLM(GOOD)) == "summarized"
    assert client.context("Steve")["recent_visits"][0]["summary"] == GOOD["summary"]  # the cache was dropped


def test_no_summary_while_research_has_the_gpu_or_for_noise_or_when_the_model_fails(client):
    llm = LLM(GOOD)
    assert finish_visit(visit(), client, Research(True), llm) == "sent" and llm.calls == []
    assert finish_visit(visit(text="Bye.", ago_h=2), client, Research(False), llm) == "sent" and llm.calls == []
    assert finish_visit(visit(ago_h=3), client, Research(False), LLM(None)) == "sent"
    assert finish_visit(None, client) == "nothing"
    assert client.context("Steve")["last_talk"]


def test_forget_while_piper_mind_is_away_happens_when_it_is_back(client, mind):
    mind.up = False
    assert finish_visit(visit(), client, Research(False), LLM(GOOD)) == "sent"
    assert client.forget("Steve") is False
    mind.up = True
    assert client.flush() == 2                                                 # the visit, then the forgetting
    assert client.context("Steve") == {}


# ---- the prompt ----------------------------------------------------------------------------------------
def test_the_prompt_lists_todays_visits_and_the_last_ones_in_order():
    sup = pytest.importorskip("piper_brain.supervisor")
    now = datetime(2026, 12, 15, 17, 0).astimezone()
    at = lambda **k: (now - timedelta(**k)).astimezone(timezone.utc).isoformat()
    v = [{"when": at(hours=2), "summary": "Two.", "piper_said": "You promised a joke.", "open": ["the joke"], "with": []},
         {"when": at(hours=7, minutes=20), "summary": "One.", "piper_said": "", "open": [], "with": ["Anna"]},
         {"when": at(hours=20), "summary": "Last night.", "piper_said": "", "open": [], "with": []},
         {"when": at(days=4), "summary": "Friday.", "piper_said": "", "open": [], "with": []},
         {"when": at(days=9), "summary": "Too many.", "piper_said": "", "open": [], "with": []}]
    assert sup.visit_lines(v, now) == [
        "- 4 days ago: Friday.", "- Yesterday, 9:00 PM: Last night.", "- Earlier today, 9:40 AM (with Anna too): One.",
        "- Earlier today, 3:00 PM: Two. What you said yourself: You promised a joke.",
        "  Left open then (it may be settled by now): the joke"]
    assert "One." in sup.known_person_text("Steve", {"recent_visits": v[1:2]}) and sup.visit_lines(None) == []


def test_the_chat_model_gets_the_whole_context_size(monkeypatch):
    sup = pytest.importorskip("piper_brain.supervisor")
    monkeypatch.setattr(sup.PiperSupervisor, "_warm_up", lambda self: None)
    monkeypatch.setattr(sup, "get_local_weather", lambda: "Cloudy")
    s = sup.PiperSupervisor()
    assert s.llm.num_ctx == s.social_llm.num_ctx == 8192
    s.people = type("P", (), {"context": lambda self, n: {"facts": ["builds robots"]}})()
    assert "builds robots" in s.context_prompt("Steve")                        # what deep_think is given


def test_think_carefully_uses_researchs_context_size(monkeypatch):
    sent = {}

    class R:
        def __enter__(s): return s
        def __exit__(s, *a): pass
        def read(s, *a): return b'{"message": {"content": "Because."}}'

    monkeypatch.setattr(deep_think.urllib.request, "urlopen", lambda req, timeout: sent.update(json.loads(req.data)) or R())
    assert deep_think.answer("Why?", [], "KNOWS STEVE", {"model": "m", "url": "http://q", "num_ctx": 8192}) == "Because."
    assert sent["options"]["num_ctx"] == 8192 and "KNOWS STEVE" in sent["messages"][0]["content"]


# ---- a fresh start -------------------------------------------------------------------------------------
@pytest.mark.parametrize("who, away, cleared", [("Steve", 60, False), ("steve", 60, False), ("Steve", 3600, True),
                                                ("Anna", 5, True), (None, 5, True)])
def test_messages_carry_over_only_for_the_same_person_back_soon(who, away, cleared):
    s = create_initial_state()
    start_visit(s, "Steve", 1e9, 600)
    s["messages"].append(HumanMessage(content="My calendar?"))
    assert start_visit(s, who, away, 600) is cleared
    assert bool(s["messages"]) is not cleared and s["messages_with"] == who


# ---- forget me, on the Orin ----------------------------------------------------------------------------
def test_the_visit_that_said_forget_me_does_not_teach_her_them_again():
    log = ConversationLog()
    log.add("Steve", "I build robots. Forget me.")
    log.add("Piper", "Okay, Steve. I've forgotten you.", "piper")
    log.drop("Steve")
    assert log.finish() is None
    log.add("Steve", "Hi")
    log.add("Anna", "I play chess")
    log.add("Piper", "Nice, Anna.", "piper")
    log.drop("steve")
    assert [t["who"] for t in log.finish()["turns"]] == ["Anna", "Piper"]


def test_the_dialog_forgets_in_memory_and_in_the_whole_file(tmp_path):
    f = tmp_path / "dialog.txt"
    t = Transcript(4, f)
    for who, text in (("Steve", "old line"), ("Piper", "old reply"), ("Anna", "I play chess"), ("Piper", "Nice!"),
                      ("Steve", "Forget me"), ("Piper", "Done."), ("Anna", "Where did Steve go?")):
        t.add(who, text, "piper" if who == "Piper" else "person")
    assert t.forget("steve") == 3
    assert [l["text"] for l in t.since(0)["lines"]] == ["Nice!"]
    body = f.read_text()
    assert "chess" in body and "Nice!" in body and "old" not in body and "Steve" not in body
    t.add("Anna", "Still here")
    assert "Still here" in f.read_text() and t.forget("") == 0


def test_the_journal_forgets_their_entries_and_untagged_speech(tmp_path):
    f = tmp_path / "j.md"
    f.write_text("# Piper Activity Journal\n\n## 2026-12-01\n- `[09:00:00]` **[REPLY_LLM]** Generated: 'old, whose?'\n"
                 "- `[08:00:00]` **[STATE]** IDLE -> ENGAGED\n  - *Details*: Wake-word triggered with: 'hey'\n"
                 "- `[07:00:00]` **[SYSTEM]** Piper started.\n")
    j, who = ActivityJournal(f), ["Steve"]
    j.who = lambda: who[0]
    j.log("INTENT_LLM", "Escalated: 'my rover'")
    who[0] = "Anna"
    j.log("INTENT_LLM", "Escalated: 'chess'")
    who[0] = None
    j.log("STATE", "ENGAGED -> IDLE", "Inactivity window exceeded (30s).")
    assert j.forget("Steve") == 3
    left = f.read_text()
    assert "chess" in left and "Piper started" in left and "Inactivity" in left and "## 2026-12-01" in left
    assert "rover" not in left and "old, whose" not in left and "Wake-word" not in left


def test_the_dashboard_shows_the_summary(tmp_path, people):
    people.set_summary(people.add_conversation(visit()), GOOD)
    assert api.person_detail(tmp_path / "mem.db", "Steve")["conversations"][0]["summary"]["summary"] == GOOD["summary"]
