"""
"Remember ...", "forget that", "that's wrong, it's ..." (piper_skills/remember.py), over the real store.

Version 1.0.0 - created 2026-12-16, last modified 2026-12-16
"""
from datetime import datetime

import pytest

from piper_brain.conversation_log import ConversationLog
from piper_brain.people_client import PeopleClient
from piper_memory.people import People
from piper_research.people_digest import PeopleDigest
from piper_skills import Context
from piper_skills.remember import Remember, calendar_lines, wants
from test_visits import Mind

KEY = "Steve's spare key is in the garage."


# ---- what counts as such a request ---------------------------------------------------------------------
@pytest.mark.parametrize("text, want", [
    ("Piper, remember the spare key is in the garage.", ("remember", "the spare key is in the garage.")),
    ("Please remember that I parked on level 3", ("remember", "I parked on level 3")),
    ("Can you remember that the key is in the garage?", ("remember", "the key is in the garage?")),
    ("Don\u2019t forget that Anna comes on Friday.", ("remember", "Anna comes on Friday.")),
    ("I want you to remember my shoe size is 11", ("remember", "my shoe size is 11")),
    ("Remember where I parked, level 3.", ("remember", "where I parked, level 3.")),
    ("Make a note that the filter is 20 by 25.", ("remember", "the filter is 20 by 25.")),
    ("Remember that.", ("remember", "")), ("Remember this", ("remember", "")),
    ("Forget that.", ("forget_last", "")), ("Piper, please delete that note.", ("forget_last", "")),
    ("Forget about the spare key.", ("forget", "the spare key.")),
    ("Forget what I told you about the rover", ("forget", "the rover")),
    ("Delete the note about the filter", ("forget", "the filter")),
    ("Forget that, what's the weather?", ("forget?", None)), ("Forget the spare key.", ("forget?", "the spare key.")),
    ("No, that's wrong, it's in the shed.", ("correct", "it's in the shed.")),
    ("That's not right.", ("correct", "")), ("You got that wrong, it's Tuesday", ("correct", "it's Tuesday")),
])
def test_requests(text, want):
    got = wants(text)
    assert got and got[0] == want[0] and (want[1] is None or got[1] == want[1])


@pytest.mark.parametrize("text", [
    "Do you remember what I said?", "Can you remember what we talked about?", "What do you remember about me?",
    "Remember when we built the rover?", "Do you remember me?", "Remember me?", "Can you remember anything about robins?",
    "I remember that movie.", "Forget me.", "Forget everything you know about me.", "Forget it.", "Forget about it.",
    "I forgot my keys.", "What's wrong with the rover?", "No, thank you.", "Will you remember what I told you?", ""])
def test_not_requests(text):
    assert wants(text) is None


def test_the_calendar_names_the_days():
    c = calendar_lines(datetime(2026, 12, 16, 21, 0))
    assert c.startswith("Wednesday 16 December 2026 (today); Thursday 17 December 2026 (tomorrow)") and "Friday 25" in c


# ---- the store -----------------------------------------------------------------------------------------
@pytest.fixture
def store(tmp_path):
    p = People.open(tmp_path / "mem.db")
    yield p
    p.close()


def test_notes_are_private_to_their_owner_and_found_by_any_form_of_a_word(store):
    a = store.add_note("Steve", KEY)
    store.add_note("Anna", "Anna's key is under the mat.")
    assert store.add_note("Steve", KEY.upper())["id"] == a["id"]
    assert [n["text"] for n in store.search_notes("Steve", "Where are my keys?")] == [KEY]
    assert store.search_notes("Steve", "what is it?") == [] and store.search_notes("Steve", 'a" OR (') == []
    assert not store.change_memory("Anna", f"n{a['id']}", "") and not store.change_memory("Steve", "x1; DROP", "")
    assert store.change_memory("Steve", f"n{a['id']}", "Steve's spare key is in the shed.")
    assert store.search_notes("Steve", "garage") == [] and store.search_notes("Steve", "shed")


def test_sensitive_notes_are_kept_but_only_come_up_when_asked_about(store):
    store.add_note("Steve", "Steve has a doctor's appointment on Friday 18 December 2026.")
    ctx = store.context("Steve")
    assert ctx["notes"] == [] and ctx["more_notes"] == 1
    assert store.search_notes("Steve", "When is my appointment?")[0]["private"]


@pytest.mark.parametrize("text, private", [("Steve sees Dr. Lee on 18 December 2026.", True), (KEY, False),
                                           ("Steve takes his pills at eight.", True), ("The bins go out on Tuesday.", False)])
def test_what_makes_a_note_private(store, text, private):
    assert store.add_note("Steve", text)["private"] is private


def test_the_prompt_holds_the_newest_and_says_there_are_more(store):
    for i in range(15):
        store.add_note("Steve", f"Box {i} is on shelf {i}.")
    ctx = store.context("Steve")
    assert len(ctx["notes"]) == 12 and ctx["more_notes"] == 3 and ctx["notes"][0]["text"].startswith("Box 14")


def test_a_corrected_fact_replaces_the_old_one_and_its_portrait(store):
    old = store.add_fact("Steve", "is building a boat", "work_and_projects")
    store.set_portrait("Steve", "Steve is building a boat.")
    assert store.change_memory("Steve", f"f{old}", "is building a rover")
    ctx = store.context("Steve")
    assert ctx["facts"][0].startswith("is building a rover (corrected on ") and "boat" not in ctx["facts"][0]
    assert ctx["portrait"] == ""

    class LLM:
        def json(self, system, user, schema, **kw):
            return {"portrait": "Steve is building a rover."}
    PeopleDigest(store, LLM()).run()
    assert store.context("Steve")["portrait"] == "Steve is building a rover."
    new = store.facts("Steve")[0]["id"]
    assert store.change_memory("Steve", f"f{new}", "") and store.facts("Steve", current_only=False) == []


def test_forget_me_takes_the_notes(store):
    store.add_note("Steve", KEY)
    assert store.forget("Steve")["notes"] == 1
    store.add_note("Steve", "new")
    assert store.search_notes("Steve", "spare key garage") == []


# ---- the skill, end to end -----------------------------------------------------------------------------
class Model:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def json(self, system, user, schema, **kw):
        self.asked.append(user)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def world(tmp_path):
    class World:
        mind = Mind(tmp_path / "mem.db")
        said, answers = [], []

        def run(self, text, *replies, recent=(), name="Steve"):
            self.model = Model(*replies)
            self.skill._llm = self.model
            return self.skill.handle(text, name, recent)
    w = World()
    w.said, w.answers = [], []
    w.client = PeopleClient({"enabled": True, "spool_dir": str(tmp_path / "spool")}, "http://mind", opener=w.mind)
    w.skill = Remember(Context(say=lambda t, mood="neutral": w.said.append(t), hear=lambda: w.answers.pop(0) if w.answers else "",
                               vision=None), w.client)
    return w


def notes(w, name="Steve"):
    return [n["text"] for n in w.client.context(name).get("notes") or []]


def test_remember_then_forget_that(world):
    assert world.run("Piper, remember my spare key is in the garage", {"note": KEY})
    assert notes(world) == [KEY] and KEY in world.said[-1]
    assert world.run("Forget that") and notes(world) == [] and "deleted" in world.said[-1]
    assert world.run("Forget that") and "haven't noted" in world.said[-1]


def test_a_lost_number_or_a_silent_model_keeps_their_own_words(world):
    world.run("Remember I parked on level 3", {"note": "Steve parked on a level."})
    world.run("Remember the filter is 20 by 25", RuntimeError("away"))
    got = notes(world)
    assert any('"I parked on level 3"' in n for n in got) and any('"the filter is 20 by 25"' in n for n in got)


def test_the_confirmation_may_not_lose_a_number(world):
    world.skill.ctx.compose = lambda situation, fallback, **kw: "Sure, noted!"
    world.run("Remember I parked on level 3", {"note": "Steve parked on level 3."})
    assert "level 3" in world.said[-1]


def test_remember_that_needs_something_to_point_at(world):
    assert world.run("Remember that", {"note": ""}) and notes(world) == [] and "one sentence" in world.said[-1]
    world.run("Remember that", {"note": KEY}, recent=[("Steve", "The spare key is in the garage")])
    assert notes(world) == [KEY] and "The spare key is in the garage" in world.model.asked[0]


def test_passwords_are_refused_and_never_sent(world):
    world.mind.paths.clear()
    assert world.run("Remember my wifi password is hunter2") and "password manager" in world.said[-1]
    assert world.mind.paths == [] and world.model.asked == [] and "hunter2" not in world.said[-1]
    assert wants("Remember the LED is on pin 4") and world.run("Remember the LED is on pin 4", {"note": "The LED is on pin 4."})
    assert notes(world) == ["The LED is on pin 4."]


def test_forget_about_something(world):
    world.run("Remember my spare key is in the garage", {"note": KEY})
    key = world.client.memories("Steve", "")[0]["key"]
    assert world.run("Forget about the boat", {"id": "none", "new_text": ""}) and "nothing to delete" in world.said[-1]
    assert not world.run("Forget that, what's the weather?", {"id": "none", "new_text": ""})     # a figure of speech
    assert not world.run("Forget that, ok?", {"id": "n999", "new_text": ""})                     # not on the list
    assert notes(world) == [KEY]
    assert world.run("Forget about the spare key", {"id": key, "new_text": ""}) and notes(world) == []


def test_correcting(world):
    world.run("Remember my spare key is in the garage", {"note": KEY})
    key = world.client.memories("Steve", "")[0]["key"]
    shed = "Steve's spare key is in the shed."
    recent = [("Steve", "Where's my key?"), ("Piper", "In the garage.")]
    assert world.run("No, that's wrong, it's in the shed", {"id": key, "new_text": shed}, recent=recent)
    assert notes(world) == [shed] and shed in world.said[-1]
    assert not world.run("That's wrong, Paris is in France", {"id": "none", "new_text": ""})     # not about a memory
    world.answers = ["It's under the mat"]
    assert world.run("That's wrong", {"id": key, "new_text": ""}, {"id": key, "new_text": "Steve's spare key is under the mat."})
    assert "What should it be?" in world.said[-2] and notes(world) == ["Steve's spare key is under the mat."]
    assert world.run("That's wrong", {"id": key, "new_text": ""}) and "left it" in world.said[-1]      # silence
    assert notes(world) == ["Steve's spare key is under the mat."]


def test_nothing_is_claimed_while_piper_mind_is_away(world):
    world.run("Remember my spare key is in the garage", {"note": KEY})
    world.mind.up = False
    assert world.run("Remember the bins go out on Tuesday", {"note": "The bins go out on Tuesday."})
    assert "isn't reachable" in world.said[-1]
    assert world.run("Forget about the spare key") and "haven't deleted" in world.said[-1]
    assert not world.run("That's wrong, it's in the shed")
    world.mind.up = True
    world.client.flush()
    world.client.forget_cached("Steve")
    assert len(notes(world)) == 2


def test_asking_for_all_of_them(world):
    world.run("Remember I see the doctor on Friday", {"note": "Steve sees the doctor on Friday 18 December 2026."})
    assert len(world.client.search_notes("Steve", "What did I ask you to remember?")) == 1
    assert world.client.search_notes("Steve", "What's the weather?") == []


# ---- the prompt and the visit --------------------------------------------------------------------------
def test_the_prompt_looks_up_what_doesnt_fit(monkeypatch, world):
    sup = pytest.importorskip("piper_brain.supervisor")
    monkeypatch.setattr(sup.PiperSupervisor, "_warm_up", lambda self: None)
    monkeypatch.setattr(sup, "get_local_weather", lambda: "Cloudy")
    s = sup.PiperSupervisor()
    s.people = world.client
    world.run("Remember my spare key is in the garage", {"note": KEY})
    world.run("Remember I see the doctor on Friday", {"note": "Steve sees the doctor on Friday 18 December 2026."})
    assert KEY in s.context_prompt("Steve") and "doctor" not in s.context_prompt("Steve", "Where is my key?")
    assert "doctor" in s.context_prompt("Steve", "When do I see the doctor?")
    assert "garage" not in s.context_prompt("Anna", "Where is the spare key?")


def test_the_request_is_left_out_of_the_visit():
    log = ConversationLog()
    log.add("Steve", "How do robins find north?")
    log.add("Piper", "With their eyes.", "piper")
    log.add("Steve", "Remember I see the doctor on Friday")
    start = log.last_request()
    log.add("Piper", "Noted: you see the doctor on Friday.", "piper")
    log.cut(start)
    assert [t["text"] for t in log.finish()["turns"]] == ["How do robins find north?", "With their eyes."]
