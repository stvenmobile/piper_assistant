"""
Piper's nightly free time: the options, the choice, doing it, looking back, the pause switch, and what reaches conversation.

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
"""
import random
from datetime import date, datetime

import pytest

from piper_brain.self_model import self_text
from piper_dashboard import api
from piper_memory import MemoryStore
from piper_memory.free_store import FreeStore
from piper_memory.self_store import research_brief
from piper_research import Interrupted, LLMError, Researcher, WikiError
from piper_research import prompts as P
from piper_research import service
from piper_research.free_time import LETTERS, FreeTime, short
from piper_research.wiki import Wikipedia
from test_memory import FakeEmbedder
from test_research import CFG, PAGE, FakeLLM, FakeWiki, finding

KNOT = {"title": "Knot", "revid": 5, "url": "https://en.wikipedia.org/w/index.php?title=Knot&oldid=5", "kind": "wikipedia",
        "text": "A knot is an intentional complication in cordage.\n\n== Friction ==\nA knot holds because friction grows as the rope "
                "is pulled tighter around itself.\n"}
N1, N2, N3 = (datetime(2026, 12, d, 2, 5) for d in (19, 20, 21))


class Wiki(FakeWiki):
    down = False

    def random_subjects(self, n=2, avoid=frozenset()):
        if self.down:
            raise WikiError("down")
        return [{"title": "Knot", "about": "A knot is an intentional complication in cordage."}] if "knot" not in avoid else []


class LLM(FakeLLM):
    """Picks the option of kind `want`; the rest of research as in test_research."""

    def __init__(self):
        super().__init__()
        self.want, self.again, self.steps, self.shown, self.last_thinking = "new", "yes", 1, [], "Hmm."
        self.quote = "friction grows as the rope is pulled tighter"
        self.marks = {"question": "Look into this", "conclusion": "Check whether", "new": "Find out about", "return": "Go on with",
                      "nothing": "Nothing tonight"}

    def json(self, system, user, schema, retries=1, think=None, **kw):
        props = schema.get("properties", {})
        if "choice" in props:
            self.shown.append(user)
            line = next(x for x in user.splitlines() if x[1:3] == ". " and x[3:].startswith(self.marks[self.want]))
            return {"choice": line[0], "why": "I have seen the family's cat do this."}
        if schema is P.FREE_STEP_SCHEMA:
            self.shown.append(user)
            n = user.count("\n- ")
            return {"done": n >= self.steps, "question": f"Follow-up {n}?", "search_queries": ["knots"]}
        if schema is P.FREE_NOTES_SCHEMA:
            return {"notes": [{"text": "Friction holds a knot.", "quote": self.quote},
                              {"text": "Made up.", "quote": "this sentence is nowhere on the page"}], "answer": "Friction."}
        if schema is P.FREE_LOOK_BACK_SCHEMA:
            self.shown.append(user)
            return {"came_of_it": "I learned that friction holds a knot.", "again": self.again, "why": "There is more to it."}
        if schema is P.EVIDENCE_SCHEMA:
            return {"effect": "weakens", "reason": "r"}
        return super().json(system, user, schema, retries, think)


@pytest.fixture
def night(tmp_path):
    mem = MemoryStore(tmp_path / "m.db", FakeEmbedder())
    birds = mem.topic("How migrating birds navigate", origin="seed")
    mem.update_topic(birds, status="active")
    mem.set_remark("position", "Two systems work together (F12).", topic_id=birds)
    f = mem.add_finding("Robins use light.", birds, judged_by="m")
    mem.add_finding("Do robins see magnetic fields?", birds, kind="question", sources=[mem.source("llm", "m")], tags=["derived"])
    ins = mem.add_insight("Birds carry two compasses.", birds, [f], confidence=0.5)
    llm = LLM()
    llm.extract = [finding("Birds use the sun.", "Birds use a sun compass by day")]
    r = Researcher(mem, llm, Wiki([PAGE, KNOT]), CFG, log=lambda *_: None, rng=random.Random(1))
    yield mem, llm, r, FreeTime(r, {"minutes": 30}), ins
    mem.close()


def test_the_options_are_real_shuffled_and_dont_say_where_they_come_from(night):
    mem, llm, r, free, ins = night
    o = free.options()
    assert sorted(x["kind"] for x in o) == ["conclusion", "new", "nothing", "question"]
    assert len({tuple(x["kind"] for x in free.options()) for _ in range(20)}) > 3
    assert not any("your" in x["text"].lower() for x in o)
    llm.want, free.minutes = "nothing", 0
    free.run(N1)
    assert "Do robins see" not in str(free.options()) and "two compasses" not in str(free.options())      # not two nights running


def test_a_new_subject_is_read_with_checked_notes_outside_her_topics(night):
    mem, llm, r, free, ins = night
    count = lambda: {k: v for k, v in mem.stats().items() if k != "events"}
    before = count()
    c = free.run(N1)
    assert (c["kind"], c["subject"], c["status"]) == ("new", "Knot", "done")
    notes = c["work"][0]["notes"]
    assert [n["text"] for n in notes] == ["Friction holds a knot."] and notes[0]["url"].endswith("oldid=5")
    assert count() == before                                        # nothing entered her research memory
    assert "recorded" in llm.shown[0] and "can see it" in llm.shown[0] and "Two systems work together." in llm.shown[0]


def test_without_a_checked_note_there_is_no_answer(night):
    mem, llm, r, free, ins = night
    llm.quote = "friction, probably, or so the model thinks"
    assert free.run(N1)["work"][0]["answer"] == ""


def test_her_own_question_and_conclusion_become_real_research(night):
    mem, llm, r, free, ins = night
    llm.want = "question"
    c = free.run(N1)
    assert c["work"][0]["question"] == "Do robins see magnetic fields?" and c["work"][0]["new"] == 1
    assert mem.episodes()[0]["angle"] == "Do robins see magnetic fields?"
    llm.want, llm.extract = "conclusion", [finding("Birds use stars.", "many species use a stellar compass")]
    mem.add_insight("Robins carry a spare compass.", 1, [1], confidence=0.5)
    c = free.run(N2)
    tested = mem.get_insight(c["ref"]["insight"])
    assert c["work"][0]["evidence"] == "weakens" and tested["status"] == "weakened"


def test_one_question_grows_out_of_the_other_until_she_is_satisfied(night):
    mem, llm, r, free, ins = night
    llm.steps = 3
    assert len(free.run(N1)["work"]) == 3
    free.minutes, llm.steps, llm.want = 0, 9, "return"
    assert len(free.run(N2)["work"]) == 1                               # out of time: the first one is always done


def test_nothing_means_nothing(night):
    mem, llm, r, free, ins = night
    llm.want, rests = "nothing", []
    free.minutes = 0.002

    def rest(seconds):
        rests.append(seconds)
        __import__("time").sleep(0.03)                                  # cut short each time: she goes on resting
    c = free.run(N1, rest)
    assert c["status"] == "done" and c["work"] == [] and len(rests) > 1 and mem.episodes() == []


def test_looking_back_and_going_back(night):
    mem, llm, r, free, ins = night
    free.run(N1)
    assert "Go on with" not in llm.shown[0]
    llm.want, llm.again = "return", "yes"
    c = free.run(N2)
    first = free.store.night("2026-12-19")
    assert first["again"] == "yes" and first["came_of_it"].startswith("I learned") and c["kind"] == "return" and c["subject"] == "Knot"
    assert "Friction holds a knot." in llm.shown[-1]                    # she carries on from what she found before
    llm.want, llm.again, free.minutes = "nothing", "no", 0
    free.run(N3)
    assert free.store.would_return_to() == []                           # she changed her mind


def test_once_a_night_before_consolidation(night):
    mem, llm, r, free, ins = night
    assert free.due(N1, 300) and free.due(datetime(2026, 12, 19, 4, 30), 300)
    assert not free.due(datetime(2026, 12, 19, 4, 31), 300) and not free.due(datetime(2026, 12, 19, 7, 30), 300)
    free.run(N1)
    assert not free.due(N1, 300) and free.due(N2, 300)
    assert not FreeTime(r, {"enabled": False}).due(N2, 300)


def test_a_restart_takes_up_the_same_choice(night):
    mem, llm, r, free, ins = night
    stop = []
    r.should_stop = lambda: bool(stop)
    real, llm.steps = free._read, 2

    def read_then_stop(c, step):
        stop.append(1)
        return real(c, step)
    free._read = read_then_stop
    with pytest.raises(Interrupted):
        free.run(N1)
    stop.clear()
    again = FreeTime(r, {"minutes": 30})
    assert again.due(N1, 300) and len(again.store.night("2026-12-19")["work"]) == 1
    choices = sum("recorded" in x for x in llm.shown)
    assert len(again.run(N1)["work"]) == 2 and sum("recorded" in x for x in llm.shown) == choices     # not asked again


def test_errors_never_stop_the_research(night, monkeypatch):
    mem, llm, r, free, ins = night
    monkeypatch.setattr(service, "nap", lambda s: None)
    monkeypatch.setattr(free, "choose", lambda n: (_ for _ in ()).throw(LLMError("away")))
    for _ in range(3):
        assert free.due(N1, 300) and service._free_time(free, mem, N1) == "retry"
    assert not free.due(N1, 300) and free.due(N2, 300)                  # given up for tonight only
    r.wiki.down = True
    assert sorted(x["kind"] for x in free.options()) == ["conclusion", "nothing", "question"]


def test_a_topic_deleted_in_the_meantime(night, monkeypatch):
    mem, llm, r, free, ins = night
    llm.want = "question"
    monkeypatch.setattr(service, "nap", lambda s: None)
    monkeypatch.setattr(mem, "get_topic", lambda tid: None)
    assert [service._free_time(free, mem, N1) for _ in range(3)] == ["retry"] * 3
    assert free.store.night("2026-12-19")["status"] == "cut short" and not free.due(N1, 300)


def test_conversation_gets_what_happened_and_never_her_stated_reason(night):
    mem, llm, r, free, ins = night
    free.run(N1)
    brief = FreeStore(mem.db).brief(date(2026, 12, 19))
    assert brief["last"] == {"when": "last night", "kind": "new", "what": "Knot", "found": "Friction."}
    text = self_text({"research": {"free_time": brief}})
    assert "last night you chose a new subject: Knot. What came of it: Friction." in text and "cat" not in text
    llm.want, free.minutes = "nothing", 0
    free.run(N2)
    text = self_text({"research": {"free_time": FreeStore(mem.db).brief(date(2026, 12, 21))}})
    assert "on the night of 2026-12-20 you chose to let the time pass." in text and "over 2 nights" in text
    assert "go back to: Knot" in text


def test_the_pause_switch_stops_it_and_erases_nothing(night, tmp_path):
    mem, llm, r, free, ins = night
    free.run(N1)
    path = tmp_path / "m.db"
    assert api.pause_free_time(path, True)
    assert not free.due(N2, 300) and research_brief(mem.db)["free_time"] is None
    d = api.self_detail(path)["free_time"]
    assert d["paused"] and len(d["choices"]) == 1 and "thinking" not in d["choices"][0]
    api.pause_free_time(path, False)
    assert free.due(N2, 300) and not api.self_detail(path)["free_time"]["paused"]


def test_the_daily_report_shows_it(night):
    mem, llm, r, free, ins = night
    free.run(N1)
    lines = "\n".join(free.report_lines("2000", "9999"))
    assert "**I chose:** Find out about Knot" in lines and "Not chosen:" in lines and "oldid=5" in lines
    llm.want, free.minutes = "nothing", 0
    free.run(N2)
    assert "Looking back on 2026-12-19 (Knot)" in "\n".join(free.report_lines("2000", "9999"))


def test_random_subjects_leave_out_stubs_lists_and_living_people(monkeypatch):
    long = "x" * 100
    pages = [{"title": "Stub", "length": 900, "extract": long}, {"title": "List of knots", "length": 90000, "extract": long},
             {"title": "Ann Lee", "length": 90000, "extract": "Ann Lee (born 4 May 1970) is a singer. " + long},
             {"title": "Jo Ray", "length": 90000, "extract": "Jo Ray (Korean: x; born 1980) is an actor. " + long},
             {"title": "Mercury", "length": 90000, "extract": long, "pageprops": {"disambiguation": ""}},
             {"title": "Seen", "length": 90000, "extract": long}, {"title": "Tide mill", "length": 90000, "extract": long}]
    w = Wikipedia()
    monkeypatch.setattr(w, "_get", lambda **k: {"query": {"pages": pages}})
    assert [s["title"] for s in w.random_subjects(1, avoid={"seen"})] == ["Tide mill"]
    assert len(w.random_subjects(2, avoid={"seen"})) == 1               # gives up rather than repeat


def test_references_to_finding_numbers_are_cleaned_away():
    assert short("Dreams (#21, #22) rely on FAD (per F12).") == "Dreams rely on FAD."


def test_there_are_letters_for_every_option():
    assert len(LETTERS) >= 2 + 1 + 2 + 1
