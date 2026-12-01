"""
closed_book_test.py - does the model know what Piper learned, without her notes in front of it?

Version 1.0.0 - created 2026-12-01, last modified 2026-12-01
History:
  1.0.0  2026-12-01  First version: baseline for the consolidation experiment (decision log, test case).

Asks every question in an eval set (tools/evals/*.json) twice:
    closed  the question alone - only what is in the model's weights
    open    the same question with the notes it was written from (Piper's findings / insights / remarks)
then has a judge model score each answer against the reference: 0 wrong or missing, 1 partly right, 2 right.

The gap between closed and open, per group, is the most that study (a LoRA adapter) could ever add:
    A textbook          expect closed ~ open: the model already knows it (control - must not get worse)
    B specific research expect a gap: real knowledge the weights lack
    C Piper's synthesis expect a gap if her insights are really hers, none if any model would say them

Later runs pass --adapter-model (an Ollama model with the adapter loaded) to measure what study added.

Standard library only. Usage (on QUANTUM, Ollama running; research is paused in the daytime):
    python tools/closed_book_test.py tools/evals/birds_v1.json
    python tools/closed_book_test.py tools/evals/birds_v1.json --model qwen3:14b --judge qwen3:30b-a3b
Results go to data/evals/<eval>_<model>_<date>/ : answers.jsonl, scores.jsonl, report.md.
The run resumes where it stopped: delete the folder to start again.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ANSWER_SYSTEM = ("You are answering questions about how migrating birds navigate. Answer in 2-4 sentences, "
                 "plainly and specifically. If you do not know, say so rather than guessing.")
OPEN_PREFIX = "Notes you may use:\n{notes}\n\nQuestion: {question}"

JUDGE_SYSTEM = (
    "You grade an answer against a reference answer. Score only the substance the reference contains:\n"
    "2 = covers the reference's key points correctly (wording may differ; extra correct detail is fine)\n"
    "1 = partly right: some key points, or right in general but missing the specific point\n"
    "0 = wrong, contradicts the reference, says it does not know, or misses the point entirely\n"
    'Reply with JSON only: {"score": 0|1|2, "reason": "<one sentence>"}')
JUDGE_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "enum": [0, 1, 2]},
                                                 "reason": {"type": "string"}}, "required": ["score", "reason"]}


def chat(url, model, system, user, fmt=None, timeout=600):
    body = {"model": model, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    text = out["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # models that think anyway
    return text, round(time.time() - t0, 1)


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_score(text):
    try:
        d = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        d = json.loads(m.group(0)) if m else {}
    s = d.get("score")
    return (int(s) if s in (0, 1, 2) else None), d.get("reason", text[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("eval", type=Path)
    ap.add_argument("--model", default="qwen3:14b", help="model under test")
    ap.add_argument("--judge", default="qwen3:30b-a3b", help="grading model")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--conditions", default="closed,open")
    a = ap.parse_args()

    ev = json.loads(a.eval.read_text(encoding="utf-8"))
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", a.model)
    out = a.out or Path("data/evals") / f"{ev['name']}_{tag}_{datetime.now():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    ans_p, sc_p = out / "answers.jsonl", out / "scores.jsonl"
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]

    # 1. answers - all with the model under test first, so Ollama loads each model once
    done = {(r["id"], r["condition"]) for r in load_jsonl(ans_p)}
    todo = [(it, c) for c in conds for it in ev["items"] if (it["id"], c) not in done]
    print(f"{ev['name']}: {len(ev['items'])} questions x {conds} - {len(todo)} answers to get from {a.model}")
    for i, (it, c) in enumerate(todo, 1):
        user = it["question"] if c == "closed" else OPEN_PREFIX.format(notes="\n".join(it["notes"]), question=it["question"])
        text, secs = chat(a.url, a.model, ANSWER_SYSTEM, user)
        append(ans_p, {"id": it["id"], "group": it["group"], "condition": c, "model": a.model, "answer": text, "secs": secs})
        print(f"  [{i}/{len(todo)}] {it['id']} {c:6} {secs:5.1f}s  {text[:90]!r}")

    # 2. scores
    items = {it["id"]: it for it in ev["items"]}
    scored = {(r["id"], r["condition"]) for r in load_jsonl(sc_p)}
    todo = [r for r in load_jsonl(ans_p) if (r["id"], r["condition"]) not in scored]
    print(f"{len(todo)} answers to grade with {a.judge}")
    for i, r in enumerate(todo, 1):
        it = items[r["id"]]
        user = f"Question: {it['question']}\n\nReference answer: {it['reference']}\n\nAnswer to grade: {r['answer']}"
        text, secs = chat(a.url, a.judge, JUDGE_SYSTEM, user, fmt=JUDGE_SCHEMA)
        score, reason = parse_score(text)
        append(sc_p, {**{k: r[k] for k in ("id", "group", "condition", "model")}, "score": score, "reason": reason,
                      "judge": a.judge})
        print(f"  [{i}/{len(todo)}] {r['id']} {r['condition']:6} -> {score}  {reason[:80]}")

    # 3. report
    scores = load_jsonl(sc_p)
    answers = {(r["id"], r["condition"]): r for r in load_jsonl(ans_p)}
    agg = defaultdict(list)
    for s in scores:
        if s["score"] is not None:
            agg[(s["group"], s["condition"])].append(s["score"])
    pct = lambda xs: f"{100 * sum(xs) / (2 * len(xs)):.0f}% (n={len(xs)})" if xs else "-"
    lines = [f"# Closed-book test - {ev['topic']}", "",
             f"Eval `{ev['name']}` {ev.get('version', '')} · model `{a.model}` · judge `{a.judge}` · "
             f"{datetime.now():%Y-%m-%d %H:%M}", f"Data: {ev.get('db_snapshot', '')}", "",
             "Score = share of the possible points (2 per question).", "",
             "| Group | " + " | ".join(conds) + " | gap |", "|---|" + "---|" * (len(conds) + 1)]
    for g, desc in ev["groups"].items():
        vals = [agg[(g, c)] for c in conds]
        gap = ""
        if len(conds) == 2 and all(vals):
            gap = f"{100 * (sum(vals[1]) / (2 * len(vals[1])) - sum(vals[0]) / (2 * len(vals[0]))):+.0f} pts"
        lines.append(f"| **{g}** {desc.split(' - ')[0]} | " + " | ".join(pct(v) for v in vals) + f" | {gap} |")
    lines += ["", "## Per question", "", "| Q | " + " | ".join(conds) + " | judge's reason (closed) |",
              "|---|" + "---|" * (len(conds) + 1)]
    by = {(s["id"], s["condition"]): s for s in scores}
    for it in ev["items"]:
        cells = [str(by.get((it["id"], c), {}).get("score", "-")) for c in conds]
        reason = by.get((it["id"], conds[0]), {}).get("reason", "").replace("|", "/")
        lines.append(f"| {it['id']} | " + " | ".join(cells) + f" | {reason[:140]} |")
    lines += ["", "## Closed-book answers", ""]
    for it in ev["items"]:
        r = answers.get((it["id"], "closed"))
        if r:
            lines += [f"**{it['id']}. {it['question']}**", f"- reference: {it['reference']}",
                      f"- answer ({by.get((it['id'], 'closed'), {}).get('score', '-')}): {r['answer']}", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12 + len(ev["groups"])]))
    print(f"\nFull report: {out / 'report.md'}")


if __name__ == "__main__":
    sys.exit(main())
