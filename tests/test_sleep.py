"""
Piper's sleep (piper_research/sleep.py): gists, fading, wear, settled conflicts, the history of every change, the
do-not-disturb state the Orin reads, and reflection that remembers what her position was.

Version 1.0.0 - created 2026-12-24, last modified 2026-12-24
"""
import io
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from piper_brain.research_hold import ResearchHold
from piper_memory.self_store import view_changed
from piper_memory.store import MemoryStore
from piper_research import hold
from piper_research import prompts as P
from piper_research.sleep import Sleep, trace
from test_memory import FakeEmbedder, axis

OLD = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat(timespec="seconds")
LONG_AGO = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat(timespec="seconds")

ROBIN = ["Cryptochrome 4a in the robin retina is light-sensitive.",
         "Robins lose their magnetic compass under radio-frequency noise.",
         "Cry4a binds FAD and forms radical pairs in blue light.",
         "The robin's compass works only in blue to green light."]
OTHER = "Pigeons smell their way home over the sea."


class LLM:
    """Canned answers per schema; records what it was asked."""
    def __init__(self, model="sleepy"):
        self.model, self.asked, self.unloaded = model, [], 0
        self.gist = {"gists": [{"text": "Robins sense the field with Cry4a in the retina, in blue light.", "based_on": [1, 2, 3],
                                "certainty": "established", "stance": "challenges"}],
                     "consistency": "agree", "consistency_note": "", "position_fit": "fits", "position_note": "",
                     "keep_sharp": [4], "conflicting": []}
        self.settle = {"verdict": "outdated", "weaker": 1, "note": "The newer study used better controls."}

    def json(self, system, user, schema, **kw):
        self.asked.append((schema, user))
        if schema is P.SLEEP_GIST_SCHEMA:
            return self.gist
        if schema is P.SLEEP_SETTLE_SCHEMA:
            return self.settle
        raise AssertionError(schema)

    def unload(self):
        self.unloaded += 1


@pytest.fixture
def world(tmp_path):
    fixed = {t: axis(0, i + 1, 0.3) for i, t in enumerate(ROBIN)}       # all close to each other (~0.92)
    fixed[OTHER] = axis(9)
    mem = MemoryStore(tmp_path / "mem.db", FakeEmbedder(fixed))
    tid = mem.topic("How migrating birds navigate", thesis="Birds navigate mainly by the stars.")
    src = [mem.source("wikipedia", f"Page {i}") for i in range(4)]
    ids = [mem.add_finding(t, tid, confidence=0.9, sources=[(src[i], t[:20])]) for i, t in enumerate(ROBIN)]
    other = mem.add_finding(OTHER, tid, sources=[src[0]])
    mem.db.execute("UPDATE findings SET created_at = ?", (OLD,))
    mem.db.commit()
    llm = LLM()
    r = SimpleNamespace(mem=mem, llm=llm, say=lambda *_: None)
    yield SimpleNamespace(mem=mem, tid=tid, ids=ids, other=other, llm=llm, r=r, src=src, sleep=Sleep(r, {}))
    mem.close()


def test_related_findings_become_a_gist_and_the_details_are_folded(world):
    mem, s = world.mem, world.sleep
    assert s.backlog() == 5
    out = s.gist_one()
    assert out == {"gists": 1, "restated": 0, "folded": 3, "skipped": 0}
    [g] = [f for f in mem.findings(world.tid) if f["kind"] == "gist"]
    assert g["text"].startswith("Robins sense") and g["stance"] == "challenges" and g["confidence"] == 0.9
    assert mem.finding_source_ids(g["id"]) == set(world.src[:3])                 # the sources of everything under it
    assert [mem.get_finding(f)["folded_into"] for f in world.ids] == [g["id"]] * 3 + [None]
    assert mem.has_tag(world.ids[3], "keep_sharp")
    assert all(mem.get_finding(f)["slept_at"] for f in world.ids)
    assert {r["change"] for r in mem.revisions()} == {"created", "folded"}
    assert s.backlog() == 1                                                      # only the pigeons are left
    assert mem.stance_balance(world.tid)["challenges"]["count"] == 0              # the gist isn't counted as evidence twice


def test_a_lone_finding_is_left_alone_for_now(world):
    s = world.sleep
    s.gist_one()
    assert s.gist_one() == {"skipped": 1} and world.llm.asked[-1][0] is P.SLEEP_GIST_SCHEMA and len(world.llm.asked) == 1
    assert s.gist_one() is None


def test_a_gist_with_an_invented_number_is_refused(world):
    world.llm.gist["gists"][0]["text"] = "About 42 percent of robins use Cry4a."
    out = world.sleep.gist_one()
    assert out["gists"] == 0 and out["skipped"] == 1
    assert not [f for f in world.mem.findings(world.tid) if f["kind"] == "gist"]
    assert world.mem.db.execute("SELECT COUNT(*) FROM events WHERE kind = 'sleep_rejected'").fetchone()[0] == 1


def test_folded_details_fade_later_but_what_matters_stays_sharp(world):
    mem, s = world.mem, world.sleep
    s.gist_one()
    assert s.fade() == 0                                                         # folded today: not yet
    mem.db.execute("UPDATE findings SET slept_at = ?", ((datetime.now(timezone.utc) - timedelta(days=20)).isoformat(),))
    mem.db.commit()
    for extra in world.src[2:4]:                                                  # found on 3 pages: stays sharp
        mem.add_finding_source(world.ids[1], extra)
    mem.add_insight("Robins and blue light", world.tid, [world.ids[2], world.ids[3]])   # an insight rests on it
    assert s.fade() == 1
    assert mem.get_finding(world.ids[0])["faded_at"] and not mem.get_finding(world.ids[1])["faded_at"]
    assert world.ids[0] not in [h["id"] for h in mem.similar(ROBIN[0], k=10)]      # out of active memory ...
    assert mem.duplicate_of(ROBIN[0])["id"] == world.ids[0]                        # ... but still known
    assert mem.revisions(item_id=world.ids[0], change="faded")[0]["why"]


def test_long_faded_details_wear_to_a_trace_and_the_wording_is_kept(world):
    mem, s = world.mem, world.sleep
    mem.fade([world.other], "test", "sleep")
    mem.db.execute("UPDATE findings SET faded_at = ? WHERE id = ?", (LONG_AGO, world.other))
    mem.db.commit()
    assert s.wear() == 1
    f = mem.get_finding(world.other)
    assert f["text"] == trace(OTHER, None) and f["worn_at"]
    assert mem.revisions(item_id=world.other, change="worn")[0]["before"] == OTHER


def test_off_topic_findings_fade_after_a_month(world):
    mem = world.mem
    mem.judge_finding(world.other, "neutral", "off_topic")
    mem.db.execute("UPDATE findings SET created_at = ? WHERE id = ?", (LONG_AGO, world.other))
    mem.db.commit()
    assert world.sleep.fade() == 1 and mem.get_finding(world.other)["faded_at"]


def test_an_old_contradiction_is_settled_and_the_weaker_one_fades(world):
    mem, s = world.mem, world.sleep
    a = mem.add_finding("Robins navigate by the stars alone.", world.tid, status="contradicts", relates_to=world.ids[0])
    flag = mem.flag("contradiction", "x", findings=[a, world.ids[0]], topics=[world.tid])
    assert s.settle_one() == "outdated"
    [t] = mem.tensions(world.tid)
    assert (t["verdict"], t["weaker"], t["note"]) == ("outdated", a, "The newer study used better controls.")
    assert mem.get_finding(a)["faded_at"] and not mem.get_finding(world.ids[0])["faded_at"]
    assert flag not in [n["id"] for n in mem.notable()]
    assert s.settle_one() is None


def test_an_unresolved_conflict_stays_open_and_keeps_both_sharp(world):
    mem, s = world.mem, world.sleep
    world.llm.settle = {"verdict": "unresolved", "weaker": 0, "note": "Two labs disagree."}
    a = mem.add_finding("Robins navigate by the stars alone.", world.tid, status="contradicts", relates_to=world.ids[0])
    assert s.settle_one() == "unresolved"
    assert {a, world.ids[0]} <= mem.open_tension_ids(world.tid) and {a, world.ids[0]} <= s.protected()
    assert s.settle_one() is None                                                 # looked at: not asked again


def test_conflicts_found_while_sleeping_are_recorded(world):
    world.llm.gist["conflicting"] = [[1, 4]]
    world.llm.gist["consistency_note"] = "One says any light, the other blue to green only."
    world.llm.gist["position_fit"], world.llm.gist["position_note"] = "conflicts", "The stars aren't needed at all."
    world.mem.set_remark("position", "The stars matter most.", topic_id=world.tid)
    world.sleep.gist_one()
    ts = world.mem.tensions(world.tid)
    assert {(t["a_id"], t["b_id"]) for t in ts if t["b_id"]} == {(world.ids[0], world.ids[3])}
    assert any(t["b_id"] is None and "stars" in t["note"] for t in ts)


def test_a_gist_takes_in_new_findings_on_a_later_night(world):
    mem, s = world.mem, world.sleep
    mem.embedder.fixed[world.llm.gist["gists"][0]["text"]] = axis(0, 5, 0.3)      # the gist sits near what it holds
    s.gist_one()
    mem.mark_slept([world.other])                                                 # the pigeons: looked at already
    [g] = [f for f in mem.findings(world.tid) if f["kind"] == "gist"]
    more = ["Cry4a in robins is most sensitive to blue light near 450 nm.", "Robin Cry4a radical pairs need blue light."]
    mem.embedder.fixed.update({t: axis(0, 6 + i, 0.3) for i, t in enumerate(more)})
    for t in more:
        mem.add_finding(t, world.tid, confidence=0.9)
    mem.db.execute("UPDATE findings SET created_at = ? WHERE kind != 'gist'", (OLD,))
    mem.db.commit()
    world.llm.gist["gists"] = [{"text": "Robins sense the field with Cry4a, most sensitive to blue light near 450 nm.",
                                "based_on": [1, 2], "certainty": "established", "stance": "challenges"}]
    out = s.gist_one()
    assert out["restated"] == 1 and out["gists"] == 0
    assert "450 nm" in mem.get_finding(g["id"])["text"]
    assert mem.revisions(item="gist", item_id=g["id"], change="restated")[0]["before"].startswith("Robins sense the field with Cry4a in")
    assert "The gist you already keep" in world.llm.asked[-1][1]


def test_a_night_says_she_is_asleep_until_it_ends(world):
    mem, s = world.mem, world.sleep
    seen = []
    orig = world.llm.json

    def watching(*a, **k):
        seen.append(hold.sleep_state(mem.db)["asleep"])
        return orig(*a, **k)
    world.llm.json = watching
    out = s.night(time.monotonic() + 60)
    assert seen and all(seen) and not hold.sleep_state(mem.db)["asleep"]          # nothing left: awake again
    assert out["gists"] == 1 and out["finished"] and s.done_night == datetime.now().date().isoformat()
    assert not s.due(datetime.now().replace(hour=4, minute=30))
    lines = s.report_lines("2000-01-01", "2999-01-01")
    assert "3 findings folded into 1 new gists" in lines[0] and lines[2].startswith("- New gist #")


def test_a_stale_sleep_doesnt_keep_her_asleep(world):
    mem = world.mem
    mem.log("sleep_started", until=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat())
    assert not hold.sleep_state(mem.db)["asleep"]
    mem.log("sleep_started", until=(datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat())
    assert hold.sleep_state(mem.db)["asleep"]


def test_another_model_for_the_night_is_swapped_in_and_out(world):
    night_llm = LLM("better")
    s = Sleep(world.r, {}, llm=night_llm)
    s.night(time.monotonic() + 60)
    assert world.llm.unloaded == 1 and night_llm.unloaded == 1 and night_llm.asked and not world.llm.asked


def test_the_window_and_giving_up_after_three_errors(world):
    s = Sleep(world.r, {"window": "03:00-05:00"})
    night = datetime(2026, 12, 25, 3, 30)
    assert s.due(night) and not s.due(night.replace(hour=5)) and not s.due(night.replace(hour=2, minute=59))
    assert s.window_end(night) == night.replace(hour=5, minute=0)
    assert not s.failed(night) and not s.failed(night) and s.failed(night) and not s.due(night)


# ---- what changed, and why ---------------------------------------------------------------------------
def test_a_change_of_position_is_remembered_with_why(world):
    from test_research import CFG, FakeLLM, FakeWiki, PAGE
    from piper_research.loop import Researcher
    mem, tid = world.mem, world.tid
    llm = FakeLLM()
    r = Researcher(mem, llm, FakeWiki([PAGE]), CFG, log=lambda *_: None)
    mem.set_remark("position", "The stars matter most.", topic_id=tid)
    mem.add_tension(world.ids[0], None, tid, "open", "The stars aren't needed at all.")
    asked = []
    plain = llm.json

    def reflecting(system, user, schema, **kw):
        if schema is P.REFLECT_SCHEMA:
            asked.append(user)
            return {"position": "The magnetic compass matters most.", "learned": "x", "unsure": "y", "next_questions": [],
                    "mastery_gap": "z", "changed": "Cry4a findings outweigh the star studies."}
        return plain(system, user, schema, **kw)
    llm.json = reflecting
    r.reflect(tid)
    assert "Your previous position" in asked[0] and "The stars aren't needed at all." in asked[0]
    [rev] = mem.revisions(item="position")
    assert (rev["before"], rev["after"], rev["why"]) == ("The stars matter most.", "The magnetic compass matters most.",
                                                         "Cry4a findings outweigh the star studies.")
    assert mem.tensions(tid)[0]["verdict"] == "weighed"
    assert view_changed(mem.db, tid).startswith(" (I changed my view on ")
    assert view_changed(mem.db, tid + 1) == ""


class Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_the_orin_asks_whether_she_is_asleep_at_most_every_half_minute():
    calls = []

    def opener(req, timeout=None):
        calls.append(req.full_url)
        return Answer(json.dumps({"asleep": True}).encode())
    h = ResearchHold({"mind_url": "http://mind", "model": "m"}, {"base_url": "http://q", "model": "c"}, opener=opener)
    t = [100.0]
    assert h.asleep(lambda: t[0]) and h.asleep(lambda: t[0]) and len(calls) == 1
    t[0] += 31
    assert h.asleep(lambda: t[0]) and len(calls) == 2 and calls[0] == "http://mind/api/research/hold"
    assert not ResearchHold({"mind_url": "", "model": "m"}, {"base_url": "http://q", "model": "c"}).asleep()
