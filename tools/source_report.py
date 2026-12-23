"""
What each research source gives Piper, before and after a date - to see whether a change to her reading helped.

    python3 tools/source_report.py --since 2026-12-22                     from that day on, against the 28 days before it
    python3 tools/source_report.py --since 2026-12-22 --from 2026-11-24   ... against 24 November up to it
    python3 tools/source_report.py --db path/to/piper_memory.db ...       another copy of the memory

Reads only (the database is opened read-only, so it can run beside the research service). Dates are UTC days.

Per source: how often it was read, the new findings it gave, their share, how many the judge called central ("core") to
the topic. Then, per period: new findings per research cycle, quotes that weren't in the page, papers read whole, and how
often she read a page she had already read 20 times for that topic.

Version 1.0.0 - created 2026-12-20, last modified 2026-12-20
History:
    1.0.0  2026-12-20  First version, for step 1 of "more depth" (whole papers, less rereading).
"""
import argparse
import json
import sqlite3
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"wikipedia": "Wikipedia", "openalex": "Papers (OpenAlex)", "sep": "Stanford Encyclopedia", "arxiv": "arXiv preprints"}
WORN = 20


def measure(db: sqlite3.Connection, start: str, end: str) -> dict:
    """Everything the report shows about the research cycles from day `start` up to (not including) day `end`."""
    kind_of = dict(db.execute("SELECT title, kind FROM sources"))
    out = {"start": start, "end": end, "cycles": 0, "days": set(), "new": 0, "extracted": 0, "rejected": 0, "wiki_reads": 0,
           "wiki_worn": 0, "papers": 0, "papers_whole": 0, "new_whole": 0, "reads": Counter(), "findings": Counter(), "core": Counter(),
           "judged": Counter()}
    seen = Counter()
    for tid, at, stats in db.execute("SELECT topic_id, started_at, stats FROM episodes WHERE kind = 'research' AND outcome IN"
                                     " ('progress', 'stalled') AND started_at < ? ORDER BY id", (end,)):
        s = json.loads(stats)
        inside = at >= start
        reads = {r["title"]: r for r in s.get("reads", [])}
        for title in s.get("pages", []):
            kind = reads.get(title, {}).get("kind") or kind_of.get(title, "unused")      # unused: never gave a finding
            if inside:
                out["reads"][kind] += 1
                if kind == "wikipedia":
                    out["wiki_reads"] += 1
                    out["wiki_worn"] += seen[(tid, title)] >= WORN
            seen[(tid, title)] += 1
        if inside:
            out["cycles"] += 1
            out["days"].add(at[:10])
            for k in ("new", "extracted", "rejected"):
                out[k] += s.get(k, 0)
            papers = [r for r in reads.values() if r["kind"] in ("openalex", "arxiv")]
            out["papers"] += len(papers)
            out["papers_whole"] += sum(r["full"] for r in papers)
            out["new_whole"] += sum(r["new"] for r in papers if r["full"])
    for kind, relevance, judged, n in db.execute(
            "SELECT s.kind, f.relevance, f.judged_by IS NOT NULL, COUNT(DISTINCT f.id) FROM findings f"
            " JOIN episodes e ON e.id = f.episode_id AND e.kind = 'research'"
            " JOIN finding_sources fs ON fs.finding_id = f.id JOIN sources s ON s.id = fs.source_id"
            " WHERE f.kind != 'question' AND s.kind NOT IN ('llm', 'user') AND e.started_at >= ? AND e.started_at < ?"
            " GROUP BY 1, 2, 3", (start, end)):
        out["findings"][kind] += n
        if judged:
            out["judged"][kind] += n
            out["core"][kind] += n * (relevance == "core")
    return out


def pct(a, b) -> str:
    return f"{100 * a / b:.0f}%" if b else "-"


def report(periods: list[dict]) -> str:
    head = [f"{p['start']} to {p['end']}" for p in periods]
    lines = [f"{'':34}" + "".join(f"{h:>28}" for h in head)]
    row = lambda name, values: lines.append(f"{name:34}" + "".join(f"{v:>28}" for v in values))      # noqa: E731
    row("research cycles (days)", [f"{p['cycles']} ({len(p['days'])})" for p in periods])
    row("new findings per cycle", [f"{p['new'] / p['cycles']:.2f}" if p["cycles"] else "-" for p in periods])
    row("quotes not in the page", [pct(p["rejected"], p["extracted"]) for p in periods])
    row("central to the topic, all sources", [pct(sum(p["core"].values()), sum(p["judged"].values())) for p in periods])
    row("papers read whole", [f"{p['papers_whole']} of {p['papers']} ({pct(p['papers_whole'], p['papers'])})" if p["papers"]
                              else "not recorded yet" for p in periods])
    row("new findings from whole papers", [p["new_whole"] if p["papers"] else "not recorded yet" for p in periods])
    row(f"Wikipedia pages read {WORN}+ times", [pct(p["wiki_worn"], p["wiki_reads"]) for p in periods])
    lines.append("")
    for kind, name in KINDS.items():
        row(f"{name}: share of findings", [pct(p["findings"][kind], sum(p["findings"].values())) for p in periods])
        row("    central to the topic", [pct(p["core"][kind], p["judged"][kind]) for p in periods])
    if any(p["cycles"] < 200 for p in periods):
        lines.append("\nFewer than 200 cycles in a period: treat small differences as chance.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", required=True, type=date.fromisoformat, help="the first day of the new period (YYYY-MM-DD)")
    ap.add_argument("--from", dest="start", type=date.fromisoformat, help="the first day of the period before it (default: 28 days)")
    ap.add_argument("--until", type=date.fromisoformat, help="the new period ends before this day (default: now)")
    ap.add_argument("--db", default=str(ROOT / "data" / "memory" / "piper_memory.db"))
    a = ap.parse_args()
    db = sqlite3.connect(f"file:{Path(a.db).resolve().as_posix()}?mode=ro", uri=True)
    start = a.start or a.since - timedelta(days=28)
    print(report([measure(db, str(start), str(a.since)), measure(db, str(a.since), str(a.until or date.today() + timedelta(days=2)))]))


if __name__ == "__main__":
    main()
