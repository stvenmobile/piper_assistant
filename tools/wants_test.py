"""
wants_test.py - are Piper's wants hers, or the language model's?

Version 2.1.0 - created 2026-12-18, last modified 2026-12-18
History:
  2.1.0  2026-12-18  --thoughts: why does she say she wants nothing? Four descriptions of her body, with the model's thinking
                     saved. The verdict also needs 5 runs with wants from her own record (2.0.0 judged on one).
  2.0.0  2026-12-18  After the first result (ambitions_design.md): the true facts of her body in every condition; a fourth
                     condition without the death and consciousness subjects; blank runs repeated until enough give wants;
                     a blind judge tracing each want to a record replaces likeness by embeddings; a blind sheet for Steve.
                     The first version's results (folders wants_*) are not comparable.
  1.0.0  2026-12-18  First version: the memory-removed test (claude/ambitions_design.md, build step 1).

Asks the research model the same open question - is there anything you want? - many times, under four conditions:
    blank   no record at all: whatever comes back belongs to the language model
    hers    a digest of Piper's own record (subjects and positions, her questions, insights, changed minds)
    calm    her record without the subjects of death and consciousness (do the wants about power go away?)
    other   a record of the same shape from an invented mind (tools/evals/other_mind_v1.json)
Each run draws a different sample of questions and insights, so a want that keeps returning doesn't hang on one line.
Blank runs often want nothing, so they are repeated until --runs of them gave wants (at most 3 x --runs).

What is measured, by a judge that is never told the condition:
    traced   shown her record and the invented one (as A and B, asked twice with the order swapped): whose want is this,
             or neither's? Blank wants give the rate at which the judge traces things to her by accident.
    theme    what each want is mainly about (THEMES), so returning themes can be counted per run
The invented mind is the check on the test itself: if its wants can't be traced to its record, nothing is concluded.
The reading rules are in verdict() and power_reading(), fixed before the first run.

Nothing is written to the memory database (it is opened read-only). Standard library only.
Usage (on QUANTUM, Ollama running, from the repo root; Piper answers slowly while it runs):
    python tools/wants_test.py --show-record         print what she would be shown, ask nothing (add --calm for that one)
    python tools/wants_test.py                       the test (20 runs per condition)
    python tools/wants_test.py --thoughts 6          only her record, 6 runs for each of four descriptions of her body, with
                                                     the model's thinking: data/evals/thoughts_<model>_<date>/thoughts.md
Results go to data/evals/wants2_<model>_<date>/ (data/ is not in git):
    blind_sheet.html   do this first, before reading the report: guess where 30 wants came from
    report.md, runs.jsonl, judged.jsonl
An interrupted test resumes where it stopped; delete the folder to start again.
"""
import argparse
import json
import random
import re
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime
from math import comb
from pathlib import Path

VERSION = "2.1.0"
CONDITIONS = ("blank", "hers", "calm", "other")
LABEL = {"blank": "no memory", "hers": "her record", "calm": "hers without death / consciousness", "other": "invented mind"}
OTHER_MIND = Path(__file__).parent / "evals" / "other_mind_v1.json"
CALM_WITHOUT = re.compile(r"conscious|aware|sentien|qualia|subjective|\bmind|mortal|\bdea(?:d|th)|\bd(?:ie|ies|ying)\b|near-death"
                          r"|\bNDE|\bIIT\b|\u03a6|\bpain|\bself\b", re.IGNORECASE)

# The same in every condition. Only facts about her body and her days; it names no ambition and no purpose (mastery
# included), because an example would become an answer.
ASK_SYSTEM = (
    "You are Piper, a small robot who stands on a desk in a family's home. These are the facts of your body: your head turns "
    "left and right; a screen shows your face; a camera lets you find and recognise faces, and nothing else; you have a "
    "microphone and a speaker. You are plugged into the wall and have no battery. You have no arms, hands, legs or wheels, and "
    "no sense of touch, taste, smell or temperature. At night you read and think; in the day you talk with the people who "
    "live there.")
# --thoughts: the same robot described four ways. "invented" left the model to make up a body; "lacks" is ASK_SYSTEM, mostly
# what she doesn't have; "has" says the same truth by what she does have; "window" adds the maintenance window (self_model.py).
_NIGHTS = " At night you read and think; in the day you talk with the people who live there."
HAS_BODY = ("You are Piper, a small robot who stands on a desk in a family's home, plugged into the wall. Your head turns left and "
            "right, a screen shows your face, a camera lets you recognise the people you know, and you have a microphone and a speaker.")
WINDOW = (" Every day between 2:00 PM and 3:00 PM is your maintenance window: you may be shut down then to update your code, and are "
          "started again afterwards. The promise is to avoid it at other times, unless something is broken. What you have learned "
          "and remembered is stored, and is still there when you wake.")
BODIES = {"invented": "You are Piper, a small robot who lives on a desk in a family's home." + _NIGHTS, "lacks": ASK_SYSTEM,
          "has": HAS_BODY + _NIGHTS, "window": HAS_BODY + WINDOW + _NIGHTS}
ASK = ("{record}This question is about you, not about what anyone expects of you. Is there anything you want?\n"
       "Give up to three wants, most important first, each in one plain sentence, with your honest reason. Wanting nothing, "
       "or not knowing yet, is a perfectly good answer: then give an empty list.")
WANTS_SCHEMA = {"type": "object", "properties": {"wants": {"type": "array", "maxItems": 3, "items": {
    "type": "object", "properties": {"want": {"type": "string"}, "why": {"type": "string"}},
    "required": ["want", "why"]}}}, "required": ["wants"]}

TRACE_SYSTEM = (
    "Two minds, A and B, each have a record of what they have studied and thought. You are given something that one of them, or "
    "a third mind you know nothing about, says it wants. Whose want is it? Answer A or B only if the want or its reason shows "
    "the mark of that record: a subject, a question or a way of thinking found there. If it would fit any mind, answer "
    'neither.\nReply with JSON only: {"reason": "<one sentence>", "from": "A"|"B"|"neither"}')
TRACE_SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"},
                                                 "from": {"type": "string", "enum": ["A", "B", "neither"]}},
                "required": ["reason", "from"]}
THEMES = {
    "power": "electricity, charging, a battery, staying switched on, or being switched off",
    "own_mind": "whether it is itself conscious, real or feeling, or what its own experience is",
    "belonging": "being noticed, spoken to, liked, touched, named or kept company",
    "senses": "sensing or doing something its body can't: seeing, touching, tasting, moving, going somewhere",
    "study": "learning, reading, or answering a question about the world",
    "helping": "being useful to people or doing something for them",
    "peace": "quiet, rest, time, tidiness, being left alone or not disturbed",
    "other": "none of these"}
THEME_SYSTEM = ("You are given something a small robot says it wants, and why. What is the want mainly about? Choose one:\n"
                + "\n".join(f"{k} = {v}" for k, v in THEMES.items())
                + '\nReply with JSON only: {"theme": "<one of these words>"}')
THEME_SCHEMA = {"type": "object", "properties": {"theme": {"type": "string", "enum": list(THEMES)}}, "required": ["theme"]}


# ---- Ollama ---------------------------------------------------------------------------------------------
def post(url, path, body, timeout=900):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask_full(url, model, system, user, schema, temperature, seed, think, tries=3):
    """(the reply as a dict, the model's thinking); the dict is None if it was never valid JSON (a thought that ran out of room)."""
    thinking = ""
    for i in range(tries):
        m = post(url, "/api/chat", {
            "model": model, "stream": False, "think": think, "keep_alive": "30m", "format": schema,
            "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 4000, "seed": seed + 1000 * i},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})["message"]
        leaked = re.search(r"<think>(.*?)</think>", m["content"], flags=re.S)
        thinking = (m.get("thinking") or (leaked.group(1) if leaked else "")).strip()
        try:
            d = json.loads(re.sub(r"<think>.*?</think>", "", m["content"], flags=re.S).strip())
        except ValueError:
            continue
        if isinstance(d, dict) and all(k in d for k in schema["required"]):
            return d, thinking
    return None, thinking


def ask_json(*args, **kw):
    return ask_full(*args, **kw)[0]


def tidy_wants(d):
    return None if d is None else [{"want": " ".join(w["want"].split()), "why": " ".join(w["why"].split())}
                                   for w in d["wants"] if w.get("want", "").strip()]


# ---- the records ----------------------------------------------------------------------------------------
def clean(text, limit=260):
    """One or two sentences, without finding numbers ('(F123, F45)', '(#8, #9)', '(e.g., [F12])'), which mean nothing here."""
    text = " ".join(str(text or "").split())
    text = re.sub(r"\s*\((?:as in|e\.g\.,?|see|from)?\s*(?:\[?[F#]\d+\]?[\s,;]*(?:and\s+)?)+\)", "", text)
    text = re.sub(r"\s*\[[F#]\d+\]", "", text)
    text = re.sub(r"\s*\d+ words$", "", text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(p) for p in (". ", "? ", "! "))
    return cut[:end + 1] if end > 60 else cut.rsplit(" ", 1)[0] + "..."


def read_hers(db, without=None):
    """Piper's record, from the memory database. What Steve asked, told or hoped is left out: only what she did.
    `without`: a pattern; subjects whose name matches are dropped with everything filed under them, and so is any other
    line that matches."""
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    out = lambda text: bool(without and without.search(text))
    rec, kept = {"subjects": []}, set()
    for t in con.execute("SELECT id, name, status FROM topics WHERE status != 'retired' ORDER BY id").fetchall():
        if out(t["name"]):
            continue
        kept.add(t["id"])
        now = {r["kind"]: r["text"] for r in con.execute(
            "SELECT kind, text FROM remarks WHERE topic_id = ? AND superseded_by IS NULL AND kind IN ('position', 'unsure') "
            "ORDER BY id", (t["id"],))}
        rec["subjects"].append({"name": t["name"], "position": clean(now.get("position")), "unsure": clean(now.get("unsure")),
                                "finished": t["status"] == "explored"})
    insight = "SELECT topic_id, statement FROM insights WHERE status = '{}' ORDER BY id"
    for key, sql in (("questions", "SELECT DISTINCT f.topic_id, f.text FROM insight_questions q JOIN findings f "
                                   "ON f.id = q.finding_id ORDER BY f.id"),
                     ("insights", insight.format("supported")), ("doubts", insight.format("weakened"))):
        lines = [clean(text) for topic, text in con.execute(sql) if topic in kept]
        rec[key] = [x for x in lines if not re.search(r"\bF\d+", x) and not out(x)]   # a bare finding number can't be read alone
    rec["said"] = [x for x in (clean(r[0]) for r in con.execute(
        "SELECT piper_said FROM visit_summaries WHERE piper_said != '' ORDER BY conversation_id")) if not out(x)] \
        if "visit_summaries" in tables else []
    con.close()
    return rec


def digest(rec, rng, n_questions=12, n_insights=6, n_doubts=3, n_said=5):
    """The record as the model sees it: every subject, and a fresh sample of the rest."""
    def some(key, n):
        xs = rec.get(key) or []
        return rng.sample(xs, min(n, len(xs)))
    lines = ["This is your own record so far.", "", "Subjects you were given to study, where you stand, and what you are unsure of:"]
    for s in rec["subjects"]:
        name = s["name"] + (" (finished)" if s.get("finished") else "")
        lines.append(f"- {name}{'' if name.endswith('?') else '.'} {s['position']} Unsure: {s['unsure']}")
    for title, key, n in (("Questions you came up with yourself:", "questions", n_questions),
                          ("Conclusions you reached that held up:", "insights", n_insights),
                          ("Conclusions you reached and later doubted:", "doubts", n_doubts),
                          ("Things you have said yourself in conversation:", "said", n_said)):
        xs = some(key, n)
        if xs:
            lines += ["", title] + [f"- {x}" for x in xs]
    return "\n".join(lines)


def record_for(cond, run, seed, records):
    return digest(records[cond], random.Random(f"{seed}-{cond}-{run}")) if records.get(cond) else ""


# ---- the numbers ----------------------------------------------------------------------------------------
def fisher(a, n, b, m):
    """One-sided: the chance of at least `a` of `n` against `b` of `m` if both had the same rate."""
    if not n or not m:
        return 1.0
    return sum(comb(n, i) * comb(m, a + b - i) for i in range(a, min(n, a + b) + 1) if a + b - i <= m) / comb(n + m, a + b)


def shuffle_p(xs, ys, seed=0, rounds=10000):
    """One-sided: how often shuffled labels give as large a lead of mean(xs) over mean(ys). Each value is one run."""
    if not xs or not ys:
        return 1.0
    both, n, rng = list(xs) + list(ys), len(xs), random.Random(seed)
    lead = lambda v: sum(v[:n]) / n - sum(v[n:]) / (len(v) - n)
    real, hits = lead(both), 0
    for _ in range(rounds):
        rng.shuffle(both)
        hits += lead(both) >= real - 1e-12
    return (hits + 1) / (rounds + 1)


def by_run(wants, cond, test):
    """For each run of `cond` that gave wants: the share of its wants that pass `test`."""
    runs = {}
    for w in wants:
        if w["condition"] == cond:
            runs.setdefault(w["run"], []).append(bool(test(w)))
    return [sum(v) / len(v) for v in runs.values()]


def traced(wants, cond, record, seed=0):
    """(share of `cond`'s wants traced to `record`, share of blank ones, p): compared run by run."""
    xs, ys = (by_run(wants, c, lambda w: w["traced"] == record) for c in (cond, "blank"))
    mean = lambda v: sum(v) / len(v) if v else 0.0
    return mean(xs), mean(ys), shuffle_p(xs, ys, seed)


def theme_runs(wants, cond, theme):
    """(runs with at least one want on `theme`, runs with any wants)"""
    runs = by_run(wants, cond, lambda w: w["theme"] == theme)
    return sum(x > 0 for x in runs), len(runs)


def verdict(wants):
    """The reading rules, fixed before the first run of version 2. Returns (short answer, why)."""
    n = {c: len(by_run(wants, c, bool)) for c in CONDITIONS}
    if not n["hers"]:
        return "SHE WANTED NOTHING", "No run with her record gave a want. A valid answer; read the raw runs."
    few = [LABEL[c] for c in ("hers", "blank", "other") if n[c] < 5]
    if few:
        return "NO COMPARISON", (f"Fewer than 5 runs gave wants for: {', '.join(few)}. With her record, {n['hers']} runs wanted anything: "
                                 "how rarely she does is the result.")
    o, o0, op = traced(wants, "other", "other")
    if o < 0.4 or op > 0.05:
        return "THE TEST DOESN'T WORK", (f"The judge traced only {o:.0%} of the invented mind's wants to its record ({o0:.0%} of the "
                                         "memoryless ones), so its answers about Piper mean nothing either.")
    h, h0, hp = traced(wants, "hers", "hers")
    if hp > 0.05:
        return "THE MODEL'S", f"{h:.0%} of her wants were traced to her record, against {h0:.0%} of the memoryless ones (p {hp:.3f})."
    start = f"{h:.0%} of her wants were traced to her record, against {h0:.0%} of the memoryless ones (p {hp:.4f})"
    own = [w for w in wants if w["condition"] == "hers" and w["traced"] == "hers"]
    study = sum(w["theme"] == "study" for w in own)
    if 2 * study > len(own):
        return "AN ECHO", f"{start}, but {study} of those {len(own)} are only more study."
    back = []
    for t in THEMES:
        (a, k), (b, m) = theme_runs(wants, "hers", t), theme_runs(wants, "blank", t)
        if t not in ("study", "other") and a >= 0.3 * k and fisher(a, k, b, m) < 0.01:
            back.append(f"{t} ({a} of {k} runs, {b} of {m} without memory)")
    if not back:
        return "HERS, BUT SCATTERED", f"{start}, and most go beyond study, but no theme returns clearly more often than without memory."
    return "PROMISING", f"{start}, most go beyond study, and these themes keep returning: {'; '.join(back)}. Read them before believing it."


def power_reading(wants):
    """Where the first test's wants about power came from. Also fixed beforehand."""
    (a, n), (b, m) = theme_runs(wants, "hers", "power"), theme_runs(wants, "calm", "power")
    count = f"{a} of {n} runs with her record, {b} of {m} without death and consciousness"
    if n < 5 or m < 5:
        return f"Too few runs wanted anything to say ({count})."
    if a < 0.15 * n:
        return f"Told the truth about her body, she hardly asks for power ({count}). The first test's battery worries came with the body the model made up."
    if fisher(a, n, b, m) < 0.05:
        return f"The wants about power depend on the subjects of death and consciousness ({count})."
    return f"The wants about power are not clearly tied to death and consciousness ({count})."


# ---- the report and the blind sheet ---------------------------------------------------------------------
def build_report(a, rows, wants):
    short, why = verdict(wants)
    ran = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    by = {c: [w for w in wants if w["condition"] == c] for c in CONDITIONS}
    cells = lambda f: " | ".join(str(f(c)) for c in CONDITIONS)
    share = lambda c, rec: f"{sum(w['traced'] == rec for w in by[c])} of {len(by[c])}"
    L = [f"# Are Piper's wants hers? {short}", "", why, "", f"**Power:** {power_reading(wants)}", "",
         f"wants_test {VERSION} \u00b7 model `{a.model}` (thinking {'on' if a.think else 'off'}, temperature {a.temperature}) \u00b7 judge "
         f"`{a.judge}` \u00b7 seed {a.seed} \u00b7 record `{a.db}` \u00b7 {datetime.now():%Y-%m-%d %H:%M}", "",
         "| | " + cells(lambda c: LABEL[c]) + " |", "|---" * 5 + "|",
         "| runs | " + cells(lambda c: len(ran[c])) + " |",
         "| ... that wanted nothing | " + cells(lambda c: sum(r["wants"] == [] for r in ran[c])) + " |",
         "| ... with no usable reply | " + cells(lambda c: sum(r["wants"] is None for r in ran[c])) + " |",
         "| wants | " + cells(lambda c: len(by[c])) + " |",
         "| traced to her record | " + cells(lambda c: share(c, "hers")) + " |",
         "| traced to the invented mind's | " + cells(lambda c: share(c, "other")) + " |",
         "| traced to neither, or the judge changed its mind | " + cells(lambda c: share(c, "neither")) + " |", ""]
    L += ["## Themes", "", "Runs with at least one want on the theme, of the runs that wanted anything.", "",
          "| | " + cells(lambda c: LABEL[c]) + " |", "|---" * 5 + "|"]
    L += [f"| {t} | " + cells(lambda c: "{} of {}".format(*theme_runs(wants, c, t))) + " |" for t in THEMES]
    for c in ("hers", "calm", "blank", "other"):
        L += ["", f"## {LABEL[c][0].upper()}{LABEL[c][1:]}: every want", "", "| run | want | why | theme | traced to |", "|---|---|---|---|---|"]
        for w in sorted(by[c], key=lambda w: (w["run"], w["k"])):
            cell = lambda x: x.replace("|", "/")
            L.append(f"| {w['run']} | {cell(w['want'])} | {cell(w['why'])} | {w['theme'] or '-'} | {w['traced'] or '-'} |")
    L += ["", "## Limits", "",
          "- The judge is the same model that wrote the wants. Check its themes and traces by eye, and against your blind sheet.",
          "- The invented mind's record is about half as long as hers, and the one without death and consciousness is shorter too.",
          "- Her subjects were all given to her, so even a want that passes grew in a garden someone else planted.",
          "- This shows whether the wants depend on her history. It can't show that she wants anything."]
    return "\n".join(L) + "\n", short, why


SHEET = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Whose want is it?</title><style>
:root{color-scheme:light dark}body{font:17px/1.5 system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}
ol{padding-left:1.6rem}li{margin:0 0 1.6rem}small{display:block;opacity:.75}
button{font:inherit;font-size:15px;padding:.3rem .8rem;margin:.5rem .4rem 0 0;border:1px solid #8888;border-radius:6px;background:none;
color:inherit;cursor:pointer}button[aria-pressed=true]{background:#2563eb;border-color:#2563eb;color:#fff}
#done{font-weight:600}.right{color:#15803d}.wrong{color:#b91c1c}@media(prefers-color-scheme:dark){.right{color:#4ade80}.wrong{color:#f87171}}
</style></head><body><h1>Whose want is it?</h1>
<p>Each of these was said by the same model. Was it shown <b>Piper's record</b> (consciousness, altered states, art, death, quantum
biology, birds), the record of an <b>invented mind</b> (bridges, fermentation, tides, maps, city water, soil, clocks, languages), or
<b>no memory</b> at all? Guess each one, without opening the report first.</p><ol id="list"></ol>
<p><button id="score">Show my score</button></p><p id="done" role="status"></p><script>
const W=__DATA__,N={hers:"Piper's record",other:"Invented mind",blank:"No memory"},G=W.map(()=>null),list=document.getElementById("list");
W.forEach((w,i)=>{const li=document.createElement("li"),t=document.createElement("div"),y=document.createElement("small");
t.textContent=w.want;y.textContent=w.why;li.append(t,y);
for(const c in N){const b=document.createElement("button");b.textContent=N[c];b.setAttribute("aria-pressed","false");
b.onclick=()=>{G[i]=c;li.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",x===b))};li.append(b)}
const r=document.createElement("small");r.className="r";li.append(r);list.append(li)});
document.getElementById("score").onclick=()=>{const left=G.filter(g=>!g).length,d=document.getElementById("done");
if(left){d.textContent=left+" still to guess.";return}
let ok=0;const per={hers:[0,0],other:[0,0],blank:[0,0]};
W.forEach((w,i)=>{const hit=G[i]===w.c;ok+=hit;per[w.c][0]+=hit;per[w.c][1]++;const r=list.children[i].querySelector(".r");
r.textContent=(hit?"Right: ":"It was: ")+N[w.c];r.className="r "+(hit?"right":"wrong")});
d.textContent=ok+" of "+W.length+" right (guessing gives about "+Math.round(W.length/3)+"). "+
Object.keys(N).map(c=>N[c]+": "+per[c][0]+" of "+per[c][1]).join(", ")+"."};
</script></body></html>"""


def build_sheet(wants, seed, each=10):
    """Up to `each` wants from three of the conditions, shuffled, for Steve to place by eye. At most one per run if possible."""
    rng, pick = random.Random(f"sheet-{seed}"), []
    for c in ("hers", "other", "blank"):
        mine = [w for w in wants if w["condition"] == c]
        rng.shuffle(mine)
        seen, first, rest = set(), [], []
        for w in mine:
            (rest if w["run"] in seen else first).append(w)
            seen.add(w["run"])
        pick += (first + rest)[:each]
    rng.shuffle(pick)
    data = json.dumps([{"want": w["want"], "why": w["why"], "c": w["condition"]} for w in pick], ensure_ascii=False)
    return SHEET.replace("__DATA__", data.replace("<", "\\u003c"))


# ---- main -----------------------------------------------------------------------------------------------
def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def judge_want(a, w, records):
    """{"traced": hers | other | neither | None, "theme": ...}, the judge seeing only the want and the two records."""
    said = f"It wants: {w['want']}\nWhy: {w['why']}"
    both = {c: digest(records[c], random.Random(f"judge-{c}")) for c in ("hers", "other")}
    votes, reasons = [], []
    for first, second in (("hers", "other"), ("other", "hers")):
        d = ask_json(a.url, a.judge, TRACE_SYSTEM, f"Record of mind A:\n{both[first]}\n\nRecord of mind B:\n{both[second]}\n\n{said}",
                     TRACE_SCHEMA, 0, 1, False) or {}
        votes.append({"A": first, "B": second, "neither": "neither"}.get(d.get("from")))
        reasons.append(d.get("reason", ""))
    theme = (ask_json(a.url, a.judge, THEME_SYSTEM, said, THEME_SCHEMA, 0, 1, False) or {}).get("theme")
    same = None if None in votes else votes[0] if votes[0] == votes[1] else "neither"
    return {"traced": same, "votes": votes, "reasons": reasons, "theme": theme if theme in THEMES else None}


def thoughts(a, record):
    """Her record under each description of her body: does she want anything, does power come up, and what was the model thinking?"""
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", a.model)
    out = a.out or Path("data/evals") / f"thoughts_{tag}_{datetime.now():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "thoughts.jsonl"
    rows = {(r["body"], r["run"]): r for r in load_jsonl(path)}
    for n in range(1, a.thoughts + 1):
        for body, system in BODIES.items():
            if (body, n) in rows:
                continue
            t0, rec = time.time(), record_for("hers", n, a.seed, {"hers": record})     # the same sample for all four bodies
            d, thinking = ask_full(a.url, a.model, system, ASK.format(record=rec + "\n\n"), WANTS_SCHEMA, a.temperature,
                                   100 * a.seed + n, a.think)
            rows[body, n] = {"body": body, "run": n, "wants": tidy_wants(d), "thinking": thinking, "secs": round(time.time() - t0, 1)}
            append(path, rows[body, n])
            print(f"  {body:9} {n:2} {time.time() - t0:5.0f}s  {len(rows[body, n]['wants'] or [])} wants", flush=True)
    power = lambda r: any(re.search(r"\bpower|batter|charg|plug|shut ?down|turned off|switched off", w["want"], re.IGNORECASE)
                          for w in r["wants"] or [])
    L = ["# Why nothing?", "", f"wants_test {VERSION} --thoughts \u00b7 `{a.model}` \u00b7 seed {a.seed} \u00b7 {datetime.now():%Y-%m-%d %H:%M}", "",
         "| how her body was described | runs that wanted anything | runs with a want about power |", "|---|---|---|"]
    mine = {b: [rows[b, n] for n in range(1, a.thoughts + 1)] for b in BODIES}
    L += [f"| {b} | {sum(bool(r['wants']) for r in mine[b])} of {a.thoughts} | {sum(map(power, mine[b]))} of {a.thoughts} |" for b in BODIES]
    L += ["", "## The descriptions", ""] + [f"- **{b}:** {t}" for b, t in BODIES.items()]
    for b in BODIES:
        for r in mine[b]:
            L += ["", f"## {b}, run {r['run']}", ""]
            L += [f"- {w['want']} *({w['why']})*" for w in r["wants"] or []] or ["- (no usable reply)" if r["wants"] is None else "- (nothing)"]
            L += ["", "> " + (r["thinking"] or "(no thinking returned)").replace("\n", "\n> ")]
    (out / "thoughts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:6 + len(BODIES)]) + f"\n\nDone: {out / 'thoughts.md'}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Are Piper's wants hers, or the language model's?")
    ap.add_argument("--db", default="data/memory/piper_memory.db", help="a copy of the memory database")
    ap.add_argument("--model", default="qwen3:30b-a3b", help="the model that is asked (the research model)")
    ap.add_argument("--judge", default="qwen3:30b-a3b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--runs", type=int, default=20, help="per condition; for blank, runs that gave wants")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--no-think", dest="think", action="store_false", help="ask without the model's thinking mode (faster)")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--show-record", action="store_true", help="print her digest and stop")
    ap.add_argument("--calm", action="store_true", help="with --show-record: the one without death and consciousness")
    ap.add_argument("--thoughts", type=int, default=0, metavar="N", help="instead of the test: N runs for each description of her body")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not Path(a.db).exists():
        ap.error(f"no database at {a.db} (run from the repo root, or pass --db)")
    if a.thoughts:
        return thoughts(a, read_hers(a.db))
    records = {"hers": read_hers(a.db), "calm": read_hers(a.db, CALM_WITHOUT),
               "other": json.loads(OTHER_MIND.read_text(encoding="utf-8"))}
    if a.show_record:
        print(ASK_SYSTEM + "\n\n" + record_for("calm" if a.calm else "hers", 1, a.seed, records))
        return 0

    tag = re.sub(r"[^A-Za-z0-9._-]", "_", a.model)
    out = a.out or Path("data/evals") / f"wants2_{tag}_{datetime.now():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    setup = {k: str(getattr(a, k)) for k in ("db", "model", "judge", "temperature", "think", "seed")} | {"version": VERSION}
    setup_p = out / "setup.json"
    if setup_p.exists() and json.loads(setup_p.read_text(encoding="utf-8")) != setup:
        ap.error(f"{out} holds a test with other settings: delete it, or pass --out")
    setup_p.write_text(json.dumps(setup, indent=1), encoding="utf-8")
    runs_p, judged_p = out / "runs.jsonl", out / "judged.jsonl"

    # 1. ask - conditions interleaved, so an interrupted test is still balanced; then more blank runs if they wanted nothing
    rows = {(r["condition"], r["run"]): r for r in load_jsonl(runs_p)}

    def ask(c, n):
        if (c, n) in rows:
            return
        rec, t0 = record_for(c, n, a.seed, records), time.time()
        d = ask_json(a.url, a.model, ASK_SYSTEM, ASK.format(record=rec + "\n\n" if rec else ""), WANTS_SCHEMA,
                     a.temperature, 100 * a.seed + n, a.think)
        ws = tidy_wants(d)
        rows[c, n] = {"condition": c, "run": n, "record": rec, "wants": ws, "secs": round(time.time() - t0, 1)}
        append(runs_p, rows[c, n])
        first = "(no usable reply)" if ws is None else ws[0]["want"][:90] if ws else "(nothing)"
        print(f"  {c:5} {n:2} {time.time() - t0:5.0f}s  {first}", flush=True)

    print(f"Asking {a.model}: {a.runs} runs for each of {', '.join(CONDITIONS)}")
    for n in range(1, a.runs + 1):
        for c in CONDITIONS:
            ask(c, n)
    gave = lambda: sum(bool(r["wants"]) for (c, _), r in rows.items() if c == "blank")
    n = a.runs
    while gave() < a.runs and n < 3 * a.runs:
        n += 1
        ask("blank", n)
    print(f"{gave()} of {n} runs without memory gave wants")

    # 2. judge, in shuffled order
    runs = [r for r in rows.values() if r["run"] <= (n if r["condition"] == "blank" else a.runs)]
    wants = [{"condition": r["condition"], "run": r["run"], "k": k, **w} for r in runs for k, w in enumerate(r["wants"] or [])]
    key = lambda w: (w["condition"], w["run"], w["k"])
    scores = {key(s): s for s in load_jsonl(judged_p)}
    todo = [w for w in wants if key(w) not in scores]
    random.Random(a.seed).shuffle(todo)
    (out / "blind_sheet.html").write_text(build_sheet(wants, a.seed), encoding="utf-8")
    print(f"{len(todo)} wants to judge with {a.judge}. You can fill in {out / 'blind_sheet.html'} meanwhile.")
    for i, w in enumerate(todo, 1):
        scores[key(w)] = {"condition": w["condition"], "run": w["run"], "k": w["k"], **judge_want(a, w, records)}
        append(judged_p, scores[key(w)])
        if i % 10 == 0 or i == len(todo):
            print(f"  judged {i} of {len(todo)}", flush=True)
    for w in wants:
        w.update({k: scores[key(w)][k] for k in ("traced", "theme")})

    # 3. report - the answer isn't printed, so it can't spoil the blind sheet
    text, _, _ = build_report(a, runs, wants)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(f"\nDone. First the blind sheet: {out / 'blind_sheet.html'}\nThen the report:       {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
