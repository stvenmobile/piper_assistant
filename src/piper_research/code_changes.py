"""
What changed in Piper's own code - read from the repository she runs from, for her weekly review.

    code_changes(root, since, after)    {"commits": [...], "head": "<hash>"}, or None if git can't be read
    change_lines(changes)               the same as plain lines, oldest first, for the report and the report writer

Two sources, both true by construction: the commits, and the version history lines that every module carries
(".. 1.3.0  2026-12-15  what changed and why") as far as those commits added them. `after` is the last commit she was
told about, so nothing is missed or told twice however late a change is pulled; without it, the commits since `since`.
Read-only: she sees the changes, she can't make or undo any.

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
History:
    1.0.0  2026-12-18  First version.
"""
from __future__ import annotations

import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

NOTE = re.compile(r"^\s*#?\s*\(?(\d+\.\d+(?:\.\d+)?):?\s+(20\d\d-\d\d-\d\d)\s+(\S.*)$")


def _git(root, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, timeout=60).stdout.decode("utf-8", "replace")


def _notes(patch: str, not_before: str) -> list[dict]:
    """The version history lines a commit added: [{"module", "version", "text"}]. Lines it only moved don't count."""
    removed = {" ".join(x[1:].split()) for x in patch.splitlines() if x.startswith("-") and not x.startswith("---")}
    out, module, note = [], "", None
    for line in patch.splitlines():
        if line.startswith("+++ "):
            module, note = line[6:].strip(), None            # "+++ b/src/..."
        elif line.startswith("+"):
            text = line[1:].rstrip()
            m = NOTE.match(text)
            if m:
                note = None
                if m.group(2) >= not_before and " ".join(text.split()) not in removed:
                    note = {"module": module, "version": m.group(1), "text": m.group(3).strip(), "indent": len(text) - len(text.lstrip())}
                    out.append(note)
            elif note and text.strip() and '"""' not in text and len(text) - len(text.lstrip()) > note["indent"]:
                note["text"] += " " + text.strip()           # the note runs on
            else:
                note = None
        else:
            note = None
    return [{k: v for k, v in n.items() if k != "indent"} for n in out]


def code_changes(root, since: str, after: str | None = None) -> dict | None:
    try:
        head = _git(root, "rev-parse", "HEAD").strip()
        span = [f"--since={since}", "HEAD"]
        if after:
            try:
                _git(root, "merge-base", "--is-ancestor", after, "HEAD")
                span = [f"{after}..HEAD"]
            except subprocess.CalledProcessError:
                pass                                         # history was rewritten: fall back to the date
        log = _git(root, "log", "--reverse", "--no-merges", "--no-color", "--no-ext-diff", "-p", "-U0",
                   "--format=%x1e%h%x1f%cs%x1f%s%x1f", *span)
    except (OSError, subprocess.SubprocessError):
        return None
    commits = []
    for part in log.split("\x1e")[1:]:
        short, day, subject, patch = part.split("\x1f", 3)
        files = sorted({x[6:].strip() for x in patch.splitlines() if x.startswith("+++ b/")}
                       | {x[6:].strip() for x in patch.splitlines() if x.startswith("--- a/")})
        commits.append({"commit": short, "date": day, "subject": subject.strip(), "files": files,
                        "notes": _notes(patch, (date.fromisoformat(day) - timedelta(days=7)).isoformat())})
    return {"commits": commits, "head": head}


def change_lines(changes: dict, limit: int | None = None) -> list[str]:
    """One line per commit, then one per module note. With `limit` (characters), the oldest are left out and that is said."""
    groups = []
    for c in changes["commits"]:
        lines = [f"- **{c['date']}** {c['subject']} _({len(c['files'])} file{'' if len(c['files']) == 1 else 's'}, {c['commit']})_"]
        lines += [f"  - `{Path(n['module']).name}` {n['version']}: {n['text']}" for n in c["notes"]]
        groups.append(lines)
    if limit is not None:
        kept, size = [], 0
        for g in reversed(groups):
            size += sum(len(x) + 1 for x in g)
            if size > limit and kept:
                kept.append([f"- (and {len(groups) - len(kept)} earlier changes, not shown here)"])
                break
            kept.append(g)
        groups = kept[::-1]
    return [x for g in groups for x in g]
