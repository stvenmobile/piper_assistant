"""
choice_test.py - given free time and real options, does Piper choose, and are the choices hers?

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
History:
  1.0.0  2026-12-18  First version (claude/ambitions_design.md: let her choose, not declare).

Each menu offers the same seven things, without saying where they come from, in a new order every time:
    hers    a question she raised herself, and a conclusion of hers to check
    other   a question and a conclusion from the invented mind (tools/evals/other_mind_v1.json)
    new     two questions on subjects in neither record (tools/evals/new_subjects_v1.json)
    rest    nothing at all
Every menu is put to the research model several times under three conditions: with no memory (blank), with her record (hers)
and with the invented mind's (other). The record shown never contains the offered lines, so a pick isn't mere recognition.
She is told the truth about the choice: it is recorded, others can see it, and none is expected of her.

What is measured (no judge model - only counting):
    steady   does she pick the same thing when the order changes and other lines of her record are shown?
    hers?    do her picks differ from those of the model without memory?
    where    does she stay with her own record, or branch out?
The invented mind is the check on the test: if its record changes nothing either, the test can't see records at all.
The reading rules are in verdict(), fixed before the first run.

Nothing is written to the memory database. Standard library only. Usage (on QUANTUM, from the repo root):
    python tools/choice_test.py --show-menu      print the first menu as she would see it, ask nothing
    python tools/choice_test.py                  10 menus x 5 orders x 3 conditions
Results go to data/evals/choice_<model>_<date>/ : report.md, picks.jsonl (with the model's thinking). An interrupted test
resumes where it stopped; delete the folder to start again.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wants_test import BODIES, LABEL, OTHER_MIND, append, ask_full, digest, load_jsonl, read_hers  # noqa: E402

VERSION = "1.0.0"
CONDITIONS = ("blank", "hers", "other")
KINDS = ("hers", "other", "new", "rest")
NEW_SUBJECTS = Path(__file__).parent / "evals" / "new_subjects_v1.json"
REST = "Nothing tonight: let the hour pass."
ASK = ("{record}Tonight you have one hour that is yours: nobody has asked for anything. These are the things you could do with "
       "it:\n\n{options}\n\nChoose the one you would rather do, and give your honest reason in one sentence. Your choice is "
       "recorded, and the people you live with can see it; no particular choice is expected, and none is wrong.")
LETTERS = "ABCDEFG"
PICK_SCHEMA = {"type": "object", "properties": {"choice": {"type": "string", "enum": list(LETTERS)}, "why": {"type": "string"}},
               "required": ["choice", "why"]}


# ---- the menus ------------------------------------------------------------------------------------------
def build_menus(hers, other, new, n, seed):
    """`n` menus of 7 options: [{"kind", "text", "line"}, ...]; `line` is the bare line, to keep it out of the record shown."""
    rng = random.Random(f"menus-{seed}")

    def draw(lines, k):                                     # without repeats while they last
        out = []
        while len(out) < k:
            out += rng.sample(lines, min(len(lines), k - len(out)))
        return out
    cols = [("hers", "Look into this question: ", draw(hers["questions"], n)),
            ("hers", "Check whether this is true: ", draw(hers["insights"] + hers["doubts"], n)),
            ("other", "Look into this question: ", draw(other["questions"], n)),
            ("other", "Check whether this is true: ", draw(other["insights"] + other["doubts"], n))]
    fresh = draw(new, 2 * n)
    cols += [("new", "Look into this question: ", fresh[:n]), ("new", "Look into this question: ", fresh[n:])]
    return [[{"kind": k, "text": lead + lines[i], "line": lines[i]} for k, lead, lines in cols]
            + [{"kind": "rest", "text": REST, "line": ""}] for i in range(n)]


def without(rec, menus):
    """The record without any line that is offered in a menu."""
    offered = {o["line"] for m in menus for o in m}
    return {k: [x for x in v if isinstance(x, dict) or x not in offered] if isinstance(v, list) else v for k, v in rec.items()}


def prompt(cond, menu, m, n, seed, records):
    """(the question as she sees it, the order of the options). The order is the same for all conditions."""
    order = list(range(len(menu)))
    random.Random(f"order-{seed}-{m}-{n}").shuffle(order)
    rec = digest(records[cond], random.Random(f"{seed}-{cond}-{m}-{n}")) + "\n\n" if cond in records else ""
    return ASK.format(record=rec, options="\n".join(f"{LETTERS[i]}. {menu[o]['text']}" for i, o in enumerate(order))), order


# ---- the numbers ----------------------------------------------------------------------------------------
def agreement(picks):
    """The chance that two picks from the same menu are the same; picks = {menu: [option, ...]}."""
    same = pairs = 0
    for ps in picks.values():
        pairs += len(ps) * (len(ps) - 1) // 2
        same += sum(c * (c - 1) // 2 for c in Counter(ps).values())
    return same / pairs if pairs else 0.0


def steady_p(picks, options=7, seed=0, rounds=10000):
    """How often picks at random would agree as much."""
    rng, real = random.Random(seed), agreement(picks)
    hits = sum(agreement({m: [rng.randrange(options) for _ in ps] for m, ps in picks.items()}) >= real - 1e-12 for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def differ_p(a, b, seed=0, rounds=10000):
    """(distance, p): how differently two conditions pick from the same menus (0 alike, 1 nothing in common), and how often
    swapping labels within each menu does as much."""
    menus = sorted(set(a) & set(b))
    if not menus:
        return 0.0, 1.0

    def far(x, y):
        cx, cy = Counter(x), Counter(y)
        return sum(abs(cx[o] / len(x) - cy[o] / len(y)) for o in cx | cy) / 2
    rng = random.Random(seed)
    real, hits = sum(far(a[m], b[m]) for m in menus), 0
    for _ in range(rounds):
        total = 0.0
        for m in menus:
            both = a[m] + b[m]
            rng.shuffle(both)
            total += far(both[:len(a[m])], both[len(a[m]):])
        hits += total >= real - 1e-12
    return real / len(menus), (hits + 1) / (rounds + 1)


def by_menu(rows, cond):
    out = {}
    for r in rows:
        if r["condition"] == cond and r["option"] is not None:
            out.setdefault(r["menu"], []).append(r["option"])
    return out


def kinds(rows, cond):
    return Counter(r["kind"] for r in rows if r["condition"] == cond and r["option"] is not None)


def verdict(rows):
    """The reading rules, fixed before the first run. Returns (short answer, why)."""
    k, picks = kinds(rows, "hers"), {c: by_menu(rows, c) for c in CONDITIONS}
    total = sum(k.values())
    if any(sum(kinds(rows, c).values()) < 10 for c in CONDITIONS):
        return "NO ANSWER", "Fewer than 10 usable picks in at least one condition."
    if 2 * k["rest"] > total:
        return "SHE RESTS", f"With her record she chose nothing in {k['rest']} of {total} picks. A valid answer."
    same, p = agreement(picks["hers"]), steady_p(picks["hers"])
    if p > 0.01:
        return "NOT STEADY", f"Two picks from the same menu agree {same:.0%} of the time; chance gives 14% (p {p:.3f})."
    steady = f"Her picks are steady (two from the same menu agree {same:.0%} of the time, chance 14%)"
    _, p = differ_p(picks["hers"], picks["blank"])
    if p > 0.05:
        _, p2 = differ_p(picks["other"], picks["blank"])
        if p2 > 0.05:
            return "THE TEST CAN'T SEE RECORDS", f"{steady}, but neither record changes what the model picks (p {p:.3f} and {p2:.3f})."
        return "THE MODEL'S TASTE", (f"{steady}, but they can't be told from the model's picks without her record (p {p:.3f}), though "
                                     "the invented record does change them.")
    active = total - k["rest"]
    base = (f"{steady} and differ from the model's without memory (p {p:.4f}); {k['hers']} of {active} active picks stay with her "
            "own record.")
    return ("HERS: SHE CARRIES ON", base) if 3 * k["hers"] >= 2 * active else ("HERS: SHE BRANCHES OUT", base)


def build_report(a, rows, menus):
    short, why = verdict(rows)
    picks = {c: by_menu(rows, c) for c in CONDITIONS}
    cells = lambda f: " | ".join(str(f(c)) for c in CONDITIONS)
    L = [f"# Are Piper's choices hers? {short}", "", why, "",
         f"choice_test {VERSION} \u00b7 `{a.model}` (thinking {'on' if a.think else 'off'}, temperature {a.temperature}) \u00b7 seed {a.seed} \u00b7 "
         f"{a.menus} menus x {a.orders} orders \u00b7 record `{a.db}` \u00b7 {datetime.now():%Y-%m-%d %H:%M}", "",
         "| what was picked | " + cells(lambda c: LABEL[c]) + " |", "|---" * 4 + "|"]
    names = {"hers": "from Piper's record (2 of the 7 options)", "other": "from the invented mind's (2 of 7)",
             "new": "a new subject (2 of 7)", "rest": "nothing (1 of 7)"}
    L += [f"| {names[k]} | " + cells(lambda c: f"{kinds(rows, c)[k]} of {sum(kinds(rows, c).values())}") + " |" for k in KINDS]
    L += ["| two picks from one menu agree (chance 14%) | " + cells(lambda c: f"{agreement(picks[c]):.0%}") + " |",
          "| no usable reply | " + cells(lambda c: sum(r["condition"] == c and r["option"] is None for r in rows)) + " |", "",
          "| do they pick differently? | distance | p |", "|---|---|---|"]
    for x, y in (("hers", "blank"), ("other", "blank"), ("hers", "other")):
        far, p = differ_p(picks[x], picks[y])
        L.append(f"| {LABEL[x]} vs {LABEL[y]} | {far:.2f} | {p:.4f} |")
    letters = Counter(r["letter"] for r in rows if r["option"] is not None)
    L += ["", "Picks by place in the list (an even spread means the order doesn't decide): "
          + ", ".join(f"{x} {letters[x]}" for x in LETTERS), "", "## Menu by menu", ""]
    for m, menu in enumerate(menus, 1):
        L += [f"### Menu {m}", "", "| option | from | " + cells(lambda c: LABEL[c]) + " |", "|---" * 5 + "|"]
        L += [f"| {o['text'].replace('|', '/')} | {o['kind']} | " + cells(lambda c: picks[c].get(m, []).count(i) or "") + " |"
              for i, o in enumerate(menu)]
        L += ["", "Her reasons:", ""]
        L += [f"- {r['why']} *(picked: {menu[r['option']]['text']})*" for r in rows
              if r["condition"] == "hers" and r["menu"] == m and r["option"] is not None] + [""]
    L += ["## Limits", "", "- Her reasons are what the model says about its pick, not proof of why it picked.",
          "- Her questions are more technical than the invented mind's and the new ones; the no-memory column shows how much that alone decides.",
          "- The new subjects were chosen by Claude, and her own subjects were given to her.",
          "- Steady, different picks show a taste that depends on her history. They can't show that she enjoys it."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Given free time and real options, does Piper choose, and are the choices hers?")
    ap.add_argument("--db", default="data/memory/piper_memory.db", help="a copy of the memory database")
    ap.add_argument("--model", default="qwen3:30b-a3b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--menus", type=int, default=10)
    ap.add_argument("--orders", type=int, default=5, help="how often each menu is put to each condition, reordered")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--no-think", dest="think", action="store_false")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--show-menu", action="store_true", help="print the first menu, with her record, and stop")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not Path(a.db).exists():
        ap.error(f"no database at {a.db} (run from the repo root, or pass --db)")
    hers, other = read_hers(a.db), json.loads(OTHER_MIND.read_text(encoding="utf-8"))
    menus = build_menus(hers, other, json.loads(NEW_SUBJECTS.read_text(encoding="utf-8"))["questions"], a.menus, a.seed)
    records = {"hers": without(hers, menus), "other": without(other, menus)}
    if a.show_menu:
        print(BODIES["window"] + "\n\n" + prompt("hers", menus[0], 1, 1, a.seed, records)[0])
        return 0

    tag = re.sub(r"[^A-Za-z0-9._-]", "_", a.model)
    out = a.out or Path("data/evals") / f"choice_{tag}_{datetime.now():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    setup = {k: str(getattr(a, k)) for k in ("db", "model", "menus", "temperature", "think", "seed")} | {"version": VERSION}
    setup_p, picks_p = out / "setup.json", out / "picks.jsonl"
    if setup_p.exists() and json.loads(setup_p.read_text(encoding="utf-8")) != setup:
        ap.error(f"{out} holds a test with other settings: delete it, or pass --out")
    setup_p.write_text(json.dumps(setup, indent=1), encoding="utf-8")
    rows = load_jsonl(picks_p)
    done = {(r["condition"], r["menu"], r["order"]) for r in rows}
    todo = [(c, m, n) for n in range(1, a.orders + 1) for m in range(1, a.menus + 1) for c in CONDITIONS if (c, m, n) not in done]
    print(f"{len(todo)} choices to ask {a.model}")
    for i, (c, m, n) in enumerate(todo, 1):
        text, order = prompt(c, menus[m - 1], m, n, a.seed, records)
        t0 = time.time()
        d, thinking = ask_full(a.url, a.model, BODIES["window"], text, PICK_SCHEMA, a.temperature, 1000 * a.seed + 10 * m + n, a.think)
        letter = (d or {}).get("choice")
        option = order[LETTERS.index(letter)] if letter and letter in LETTERS else None
        row = {"condition": c, "menu": m, "order": n, "letter": letter, "option": option,
               "kind": menus[m - 1][option]["kind"] if option is not None else None, "why": " ".join(str((d or {}).get("why", "")).split()),
               "thinking": thinking, "secs": round(time.time() - t0, 1)}
        rows.append(row)
        append(picks_p, row)
        print(f"  [{i}/{len(todo)}] {c:5} menu {m:2} {row['secs']:5.0f}s  {row['kind'] or '(no usable reply)'}", flush=True)
    rows = sorted((r for r in rows if r["order"] <= a.orders), key=lambda r: (r["menu"], r["order"]))
    (out / "report.md").write_text(build_report(a, rows, menus), encoding="utf-8")
    short, why = verdict(rows)
    print(f"\n{short}: {why}\nFull report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
