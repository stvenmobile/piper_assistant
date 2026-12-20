"""
Which code is running: the git commit, for the start-up log and the journal.

    describe()  ->  "c6415cf (2026-12-19 14:58) Piper asks a name only when spoken to"
                    "... + local changes" when a tracked file has been edited since that commit
                    "unknown (no git)" when git isn't there

Each module keeps its own version block; the commit says exactly which set of them is running. The "local
changes" flag also checks the rule that the Orin and piper-mind are never edited by hand.

Version 1.0.0 - created 2026-12-19, last modified 2026-12-19
History:
    1.0.0  2026-12-19  First version.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def describe(max_subject: int = 72) -> str:
    """One line naming the running commit. Never raises."""
    head = _git("log", "-1", "--format=%h|%ci|%s")
    if not head:
        return "unknown (no git)"
    commit, when, subject = (head.split("|", 2) + ["", ""])[:3]
    if len(subject) > max_subject:
        subject = subject[:max_subject - 3].rstrip() + "..."
    line = f"{commit} ({when[:16]}) {subject}".rstrip()
    if _git("status", "--porcelain", "--untracked-files=no"):
        line += " + local changes"
    return line
