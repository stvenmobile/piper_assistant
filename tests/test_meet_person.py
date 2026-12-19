import pytest

from piper_skills import Context
from piper_skills import meet_person as mp
from piper_skills.meet_person import MeetPerson, extract_name, is_no, is_refusal, is_yes


@pytest.mark.parametrize("text, name", [
    ("Steve", "Steve"),
    ("Steve.", "Steve"),
    ("My name is Steve.", "Steve"),
    ("My name is Mary Ann", "Mary Ann"),
    ("I'm Bob here", "Bob"),
    ("Hi Piper, I'm Anna", "Anna"),
    ("Call me Al", "Al"),
    ("It's Bob.", "Bob"),
    ("This is Bob speaking", "Bob"),
    ("S-T-E-V-E", "Steve"),
    ("s t e v e", "Steve"),
    ("What's the weather like?", None),
    ("Hello Piper", None),
    ("No.", None),
    ("I'm not telling you", None),
    ("I'm fine", None),
    ("", None),
])
def test_extract_name(text, name):
    assert extract_name(text) == name


def test_yes_no_and_refusal():
    assert is_yes("Yes, that's right.") and not is_no("Yes, that's right.")
    assert is_no("No, that's not right.") and not is_yes("No, that's not right.")
    assert is_refusal("No.") and is_refusal("I'd rather not say") and is_refusal("None of your business")
    assert not is_refusal("Steve")


class FakeVision:
    def __init__(self, who="", track=1, enroll="ENROLLED"):
        self.connected = True
        self.p = {"present": True, "track": track, "who": who, "recognition": True}
        self.enroll_result = enroll
        self.enrolled, self.forgotten = [], []
        self.away = {}

    def away_before(self, name):
        return self.away.get(name)

    def who(self):
        return dict(self.p)

    def still_here(self, track):
        return self.p["present"] and self.p["track"] == track

    def wait_for_verdict(self, timeout):
        return self.who()

    def enroll(self, name, track, timeout=15):
        self.enrolled.append((name, track))
        if self.enroll_result == "ENROLLED":
            self.p["who"] = name
            return {"t": "ENROLLED", "name": name, "looks": 5}
        return {"t": "ENROLL_FAILED", "name": name, "reason": self.enroll_result}

    def forget(self, name):
        self.forgotten.append(name)
        return True


def run(vision, replies, **kw):
    said = []
    replies = list(replies)
    ctx = Context(say=lambda text, mood="neutral": said.append(text),
                  hear=lambda: replies.pop(0) if replies else "", vision=vision)
    skill = MeetPerson(ctx, **kw)
    return skill, said


@pytest.fixture(autouse=True)
def no_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "PROFILES_DIR", tmp_path)


ASK = "Piper, what time is it?"


def spoken_to(skill, text=ASK):
    """A stranger speaks to her (since 1.5.0 the only way a meeting starts). The name, or None."""
    ok, name = skill.gate(text)
    assert not ok
    return name


def test_meets_a_stranger_and_learns_their_face():
    v = FakeVision()
    skill, said = run(v, ["I'm Steve", "Yes"])
    assert spoken_to(skill) == "Steve"
    assert v.enrolled == [("Steve", 1)]
    assert "name" in said[0] and "Steve?" in said[1] and "remember you" in said[-1]


def test_keeps_asking_until_it_gets_a_name():
    v = FakeVision()
    skill, said = run(v, ["What's the weather?", "Tell me a joke", "Anna", "Yes"])
    assert spoken_to(skill) == "Anna"
    assert sum("first I need" in s or "need your name" in s for s in said) == 3


def test_a_correction_replaces_the_misheard_name():
    v = FakeVision()
    skill, said = run(v, ["Steve", "No, it's Stephen", "Yes"])
    assert spoken_to(skill) == "Stephen"
    assert v.enrolled == [("Stephen", 1)]


def test_refusal_suggests_goodbye_and_goodbye_ends_it():
    v = FakeVision()
    skill, said = run(v, ["No", "Goodbye"])
    assert spoken_to(skill) is None
    assert any("say goodbye" in s for s in said)
    assert v.enrolled == []
    said.clear()
    assert skill.on_idle() is None and said == []          # leaves them be
    ok, name = skill.gate("What time is it?")
    assert not ok and name is None and "only help people I know" in said[-1]


def test_silence_stops_the_asking_until_they_speak():
    v = FakeVision()
    skill, said = run(v, [])
    assert spoken_to(skill) is None
    n = len(said)
    assert skill.on_idle() is None and len(said) == n       # doesn't nag
    skill.ctx.hear = lambda: "Yes"
    ok, name = skill.gate("My name is Bob")                 # they speak up - straight to the name
    assert not ok and name == "Bob"


def test_stranger_asking_a_question_gets_asked_their_name():
    v = FakeVision()
    skill, said = run(v, ["Bob", "Yes"])
    ok, name = skill.gate("What's the weather?")
    assert not ok and name == "Bob"
    assert "first I need" in said[0] or "need your name" in said[0]


def test_welcomes_back_a_known_face_once():
    v = FakeVision(who="Steve")
    skill, said = run(v, [], welcome_back_s=600, welcome_aloud=True)
    assert skill.on_idle() == "Steve" and "Steve" in said[0]   # first sighting
    assert skill.on_idle() is None                          # same visit
    v.p["track"] = 2; v.away["Steve"] = 2.0                 # looked away for a moment
    assert skill.on_idle() is None
    v.p["track"] = 3; v.away["Steve"] = 601                 # gone a while
    assert skill.on_idle() == "Steve"


def test_vision_client_measures_how_long_someone_was_away(monkeypatch):
    from piper_vision import client as vc
    t = [100.0]
    monkeypatch.setattr(vc.time, "monotonic", lambda: t[0])
    c = vc.VisionClient(enabled=False)
    def presence(track, who):
        c._update_presence({"present": track is not None, "track": track, "who": who, "recognition": True})
    presence(1, None); presence(1, "Steve")
    assert c.away_before("Steve") is None                   # first time
    t[0] = 400; presence(None, None)                        # looks away ...
    t[0] = 401; presence(2, None)
    t[0] = 402; presence(2, "Steve")                        # ... new track, recognised again
    assert c.away_before("Steve") == 2
    t[0] = 500; presence(None, None)
    t[0] = 1200; presence(3, "Steve")                       # back after ~12 minutes
    assert c.away_before("Steve") == 700


def test_known_person_passes_the_gate():
    skill, said = run(FakeVision(who="Steve"), [])
    assert skill.gate("What's the weather?") == (True, "Steve")
    assert said == []


def test_cant_see_anyone_who_asked_something():
    v = FakeVision()
    v.p["present"] = False
    skill, said = run(v, [])
    assert skill.gate("What time is it?") == (False, None) and "can't see" in said[0]


@pytest.mark.parametrize("text", ["hello", "Yeah, I'll grab it.", "Okay sounds good", "I think it's in the car"])
def test_overheard_talk_out_of_view_gets_no_reply(text):
    """2026-12-12: she used to say "I can hear you, but I can't see you" to any talk she heard while
    nobody was in view. Now only a question or request for her makes her ask to see who's asking."""
    v = FakeVision()
    v.p["present"] = False
    skill, said = run(v, [])
    assert skill.gate(text) == (False, None) and said == []


def test_unrecognised_face_only_asked_to_look_when_addressed():
    v = FakeVision(who=None)
    skill, said = run(v, [])
    assert skill.gate("yeah, right") == (False, None) and said == []
    assert skill.gate("Piper, what's on my calendar?") == (False, None) and "look at me" in said[0]


def test_someone_just_recognised_is_still_the_one_asking():
    v = FakeVision(who="Steve")
    skill, said = run(v, [])
    assert skill.gate("What's the weather?") == (True, "Steve")
    v.p.update(present=False, who=None, track=None)              # turned away, asks a follow-up
    assert skill.gate("And tomorrow?") == (True, "Steve") and said == []
    skill.GRACE_S = 0.0                                          # ... but not long after
    assert skill.gate("And tomorrow?") == (False, None) and "can't see" in said[0]


@pytest.mark.parametrize("text, addressed", [
    ("What time is it", True), ("Piper turn on the lights", True), ("is it raining?", True),
    ("Hey, can you remind me at five", True), ("tell me a joke", True),
    ("hello", False), ("yeah I'll get it", False), ("okay", False), ("", False),
])
def test_is_addressed(text, addressed):
    assert mp.is_addressed(text) == addressed


def test_lines_go_through_compose():
    v = FakeVision(who="Steve")
    said = []
    ctx = Context(say=lambda text, mood="neutral": said.append(text), hear=lambda: "", vision=v,
                  compose=lambda situation, fallback, user=None, must_include=None: f"[own words for {user}]")
    skill = MeetPerson(ctx, welcome_aloud=True)
    assert skill.on_idle() == "Steve" and said == ["[own words for Steve]"]


def test_gate_open_without_vision():
    v = FakeVision()
    v.connected = False
    skill, said = run(v, [])
    assert skill.gate("hello") == (True, None) and skill.on_idle() is None


def test_person_leaving_ends_the_meeting_quietly():
    v = FakeVision()
    skill, said = run(v, [])
    skill.ctx.hear = lambda: (v.p.update(present=False), "")[1]
    assert spoken_to(skill) is None and len(said) == 1


def test_enrol_retries_then_carries_on_with_just_the_name():
    v = FakeVision(enroll="no good look")
    skill, said = run(v, ["Steve", "Yes"])
    assert spoken_to(skill) == "Steve"
    assert len(v.enrolled) == 2 and "that's okay" in said[-1]


def test_forget_me():
    v = FakeVision(who="Steve")
    skill, said = run(v, [])
    assert skill.handle_command("Please forget me", "Steve")
    assert v.forgotten == ["Steve"]
    v.p["who"] = ""
    said.clear()
    assert skill.on_idle() is None and said == []           # doesn't ask again straight away


def test_silent_welcome_back_says_nothing():
    """welcome_aloud False (the default since 2026-12-02): she knows who it is, says nothing, and
    flags a silent welcome so main.py shows the listening face for a few minutes."""
    v = FakeVision(who="Steve")
    skill, said = run(v, [], welcome_back_s=600)
    assert skill.on_idle() == "Steve" and skill.silent_welcome and said == []
    assert skill.on_idle() is None                          # same visit
    v.p["track"] = 2; v.away["Steve"] = 601                 # back after a while: silent again
    assert skill.on_idle() == "Steve" and skill.silent_welcome and said == []


def test_stops_asking_when_vision_recognises_them_midway():
    """2026-12-04: vision went back to "Steve" but she kept asking his name."""
    v = FakeVision()
    replies = ["Hey"]
    def hear():
        v.p["who"] = "Steve"                                # placed while she was listening
        return replies.pop(0) if replies else ""
    skill, said = run(v, [])
    skill.ctx.hear = hear
    assert spoken_to(skill) == "Steve"
    assert "it's you, Steve" in said[-1] or "There you are, Steve" in said[-1]
    assert v.enrolled == []
    assert skill.on_idle() is None                          # greeted: not again this visit


def test_recognised_during_the_name_check():
    v = FakeVision()
    replies = ["Steve"]
    def hear():
        if not replies:
            v.p["who"] = "Steve"
            return "Yes"
        return replies.pop(0)
    skill, said = run(v, [])
    skill.ctx.hear = hear
    assert spoken_to(skill) == "Steve"
    assert v.enrolled == [] and "Steve" in said[-1] and "Did I get that right" not in said[-1]


def test_you_already_know_me_looks_again():
    v = FakeVision()
    skill, said = run(v, [])
    skill.LOOK_AGAIN_S = 0.3
    calls = []
    real_who = v.who
    def who():
        calls.append(1)
        if len(calls) > 4:                                  # vision places them while she looks again
            v.p["who"] = "Steve"
        return real_who()
    v.who = who
    skill.ctx.hear = lambda: "You already recognized me."
    assert spoken_to(skill) == "Steve"
    assert v.enrolled == []


def test_you_already_know_me_when_she_still_cant_tell():
    v = FakeVision()
    skill, said = run(v, ["You already know me", "Steve", "Yes"])
    skill.LOOK_AGAIN_S = 0.0
    assert spoken_to(skill) == "Steve"
    assert any("can't place your face" in s for s in said)
    assert v.enrolled == [("Steve", 1)]


# --- 1.5.0 (2026-12-19): no name asked unless she is spoken to -------------------------------------

def test_a_stranger_in_view_gets_no_comment():
    """Seen 2026-12-19: walking in and out of view, she kept asking Steve his name."""
    v = FakeVision()
    skill, said = run(v, ["Steve", "Yes"])
    for track in (1, 1, 2, 3):                              # in and out of view, new tracks
        v.p["track"] = track
        assert skill.on_idle() is None
    assert said == [] and v.enrolled == []


@pytest.mark.parametrize("text", ["yeah, I'll grab it", "okay sounds good", "hello", "I think it's in the car"])
def test_overheard_talk_from_a_stranger_starts_no_meeting(text):
    v = FakeVision()
    skill, said = run(v, ["Steve", "Yes"])
    assert skill.gate(text) == (False, None)
    assert said == [] and v.enrolled == []


def test_an_introduction_counts_as_speaking_to_her():
    v = FakeVision()
    skill, said = run(v, ["Yes"])
    assert spoken_to(skill, "My name is Bob") == "Bob"
    assert v.enrolled == [("Bob", 1)]


def test_back_in_view_she_looks_again_before_asking():
    """A known face just back in view is often voted a stranger before vision gets a clear look."""
    v = FakeVision(who="Steve")
    skill, said = run(v, [])
    assert skill.gate("What's the weather?") == (True, "Steve")
    v.p.update(track=2, who="")                             # back in view: new track, voted a stranger
    skill.LOOK_AGAIN_S = 1.0
    calls = []
    real_who = v.who
    def who():
        calls.append(1)
        if len(calls) > 3:                                  # ... then a clear look
            v.p["who"] = "Steve"
        return real_who()
    v.who = who
    assert skill.gate("And tomorrow?") == (True, "Steve")
    assert said == [] and v.enrolled == []
    assert skill.on_idle() is None                          # same visit: no welcome either


def test_back_in_view_but_really_someone_else():
    v = FakeVision(who="Steve")
    skill, said = run(v, ["Anna", "Yes"])
    assert skill.gate("What's the weather?") == (True, "Steve")
    v.p.update(track=2, who="")
    skill.LOOK_AGAIN_S = 0.0                                # vision still doesn't know them
    assert spoken_to(skill, "What time is it?") == "Anna"
    assert v.enrolled == [("Anna", 2)]


def test_introduces_self():
    assert mp.introduces_self("My name is Bob") and mp.introduces_self("I'm Anna") and mp.introduces_self("call me Al")
    assert not mp.introduces_self("I'm fine") and not mp.introduces_self("yeah I'll grab it") and not mp.introduces_self("")
