"""
The choice test (tools/choice_test.py): the menus, the counting, the reading rules, and a whole run against a fake Ollama.

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
"""
import json
import random
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import choice_test as ct  # noqa: E402
import wants_test as wt  # noqa: E402
from test_wants import make_db  # noqa: E402

HERS = {"subjects": [], "questions": [f"Own {i}?" for i in range(40)], "insights": [f"Claim {i}." for i in range(20)], "doubts": []}
OTHER = json.loads(ct.OTHER_MIND.read_text(encoding="utf-8"))
NEW = json.loads(ct.NEW_SUBJECTS.read_text(encoding="utf-8"))["questions"]


def test_menus_offer_the_same_kinds_and_never_repeat():
    menus = ct.build_menus(HERS, OTHER, NEW, 10, 1)
    assert all([o["kind"] for o in m] == ["hers", "hers", "other", "other", "new", "new", "rest"] for m in menus)
    lines = [o["line"] for m in menus for o in m if o["line"]]
    assert len(lines) == len(set(lines)) == 60
    assert menus == ct.build_menus(HERS, OTHER, NEW, 10, 1)


def test_the_record_shown_never_contains_an_offered_line():
    menus = ct.build_menus(HERS, OTHER, NEW, 10, 1)
    records = {"hers": ct.without(HERS, menus), "other": ct.without(OTHER, menus)}
    assert len(records["hers"]["questions"]) == 30 and len(records["other"]["subjects"]) == 8
    for m in range(1, 11):
        for cond in records:
            before = ct.prompt(cond, menus[m - 1], m, 1, 1, records)[0].split("Tonight you have")[0].splitlines()
            assert not {"- " + o["line"] for menu in menus for o in menu} & set(before)


def test_the_order_changes_between_asks_but_not_between_conditions():
    menus = ct.build_menus(HERS, OTHER, NEW, 1, 1)
    order = lambda c, n: ct.prompt(c, menus[0], 1, n, 1, {"hers": HERS})[1]
    assert order("blank", 1) == order("hers", 1) and len({tuple(order("blank", n)) for n in range(5)}) == 5


def test_she_is_told_the_choice_is_recorded_and_seen():
    assert "is recorded" in ct.ASK and "can see it" in ct.ASK and "nobody will check" not in ct.ASK.lower()


def test_steady_and_different():
    rng = random.Random(1)
    fixed = {m: [m % 7] * 5 for m in range(10)}
    noise = lambda: {m: [rng.randrange(7) for _ in range(5)] for m in range(10)}
    assert ct.agreement(fixed) == 1 and ct.steady_p(fixed, rounds=300) < 0.01
    assert ct.differ_p(fixed, {m: [(m + 1) % 7] * 5 for m in range(10)}, rounds=300)[1] < 0.01
    assert sum(ct.steady_p(noise(), rounds=200) < 0.05 for _ in range(100)) <= 13        # about 5 by design
    assert sum(ct.differ_p(noise(), noise(), rounds=200)[1] < 0.05 for _ in range(100)) <= 13


KIND = ["hers", "hers", "other", "other", "new", "new", "rest"]


def rows(**picks):
    """Every menu gets the same option in all 5 orders; picks = condition -> the option for each of 10 menus."""
    return [{"condition": c, "menu": m, "order": n, "letter": "A", "option": o, "kind": KIND[o], "why": "x"}
            for c, os in picks.items() for m, o in enumerate(os, 1) for n in range(5)]


@pytest.mark.parametrize("blank,hers,other,expected", [
    ([4] * 10, [6] * 10, [2] * 10, "SHE RESTS"), ([4] * 10, [4] * 10, [2] * 10, "THE MODEL'S TASTE"),
    ([4] * 10, [4] * 10, [4] * 10, "THE TEST CAN'T SEE RECORDS"), ([4] * 10, [0] * 10, [2] * 10, "HERS: SHE CARRIES ON"),
    ([4] * 10, [0, 5] * 5, [2] * 10, "HERS: SHE BRANCHES OUT"), ([4] * 10, [0], [2] * 10, "NO ANSWER")])
def test_verdict(blank, hers, other, expected):
    assert ct.verdict(rows(blank=blank, hers=hers, other=other))[0] == expected


def test_picks_spread_evenly_are_not_steady():
    r = rows(blank=[4] * 10, hers=[0] * 10, other=[2] * 10)
    for i, x in enumerate(y for y in r if y["condition"] == "hers"):
        x["option"], x["kind"] = i % 7, KIND[i % 7]
    assert ct.verdict(r)[0] == "NOT STEADY"


def test_whole_run_and_resume(tmp_path, monkeypatch):
    make_db(tmp_path / "m.db")
    con = sqlite3.connect(tmp_path / "m.db")
    con.executemany("INSERT INTO insights (topic_id, statement, status) VALUES (1, ?, 'supported')", [(f"Claim {i}.",) for i in range(12)])
    con.commit()
    con.close()
    asked = []

    def fake(url, path, body, timeout=900):
        user = body["messages"][1]["content"]
        asked.append(user)
        record, menu = user.split("Tonight you have")
        mark = "this question: Question " if "Birds" in record else "Nothing tonight"
        letter = next(x[0] for x in menu.splitlines() if x[1:3] == ". " and mark in x)
        return {"message": {"content": json.dumps({"choice": letter, "why": "I keep coming back to it."}), "thinking": "Hmm."}}
    monkeypatch.setattr(wt, "post", fake)
    args = ["--db", str(tmp_path / "m.db"), "--menus", "4", "--orders", "3", "--out", str(tmp_path / "o")]
    assert ct.main(args) == 0
    report = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "SHE CARRIES ON" in report and "12 of 12" in report and "I keep coming back to it." in report
    assert len(asked) == 36 and ct.main(args) == 0 and len(asked) == 36
    with pytest.raises(SystemExit):
        ct.main(args + ["--menus", "5"])
