"""
Piper Journal: Date-grouped activity logging to daily_journal.md.

Entries made while Piper is with someone end in _(Name)_, so "forget me" can remove that person's.

Version 1.1.1 - created before 2026-11-24 (see git history), last modified 2026-12-16
History:
    1.1.1  2026-12-16  NOTE entries count as speech too.
    1.1.0  2026-12-15  Entries say who Piper was with (self.who); forget(name). First version block here.
"""

import re
from pathlib import Path
from datetime import datetime

JOURNAL_FILE = Path(__file__).resolve().parent.parent.parent / "daily_journal.md"

# entries that quote what was said
SPEECH = re.compile(r"\*\*\[(?:INTENT\w*|REPLY\w*|FACE_TEST|CALENDAR|PERSON|NOTE)\]|\*\*\[STATE\][^\n]*\n[^\n]*'")
TAGGED = re.compile(r"_\([^()\n]+\)_\s*$", re.MULTILINE)


class ActivityJournal:
    def __init__(self, journal_path: Path = JOURNAL_FILE):
        self.journal_path = journal_path
        self.who = None                     # () -> the person Piper is with, or None (main.py sets it)
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        if not self.journal_path.exists():
            self.journal_path.write_text("# Piper Activity Journal\n\n", encoding="utf-8")

    def log(self, category: str, message: str, details: str | None = None):
        """Appends a timestamped activity entry under today's date header."""
        today_header = f"## {datetime.now().strftime('%Y-%m-%d')}"
        timestamp = datetime.now().strftime("%H:%M:%S")

        content = self.journal_path.read_text(encoding="utf-8") if self.journal_path.exists() else ""

        who = self.who() if self.who else None
        entry = f"- `[{timestamp}]` **[{category.upper()}]** {message}" + (f" _({who})_" if who else "") + "\n"
        if details:
            entry += f"  - *Details*: {details}\n"

        if today_header in content:
            # Find the section and append below it
            sections = content.split(today_header)
            header_part = sections[0] + today_header + "\n"
            rest = sections[1]
            
            # Insert entry at the start of the current date's section
            updated_content = header_part + entry + rest.lstrip("\n")
        else:
            # Add new date header and first entry
            updated_content = content.rstrip() + f"\n\n{today_header}\n{entry}"

        self.journal_path.write_text(updated_content.strip() + "\n", encoding="utf-8")


    def forget(self, name: str) -> int:
        """Remove the entries made with `name` or naming them - and older entries that quote speech without saying
        whose it was (before 1.1.0), since they may be theirs. Returns how many went."""
        name = (name or "").strip()
        if not name or not self.journal_path.exists():
            return 0
        named = re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
        # an entry runs from its "- `[" to the next entry or heading
        parts = re.split(r"(?m)^(?=- `\[|#)", self.journal_path.read_text(encoding="utf-8"))
        kept = [p for p in parts if not (p.startswith("- `[") and
                                         (named.search(p) or (SPEECH.search(p) and not TAGGED.search(p))))]
        if len(kept) != len(parts):
            self.journal_path.write_text("".join(kept), encoding="utf-8")
        return len(parts) - len(kept)


if __name__ == "__main__":
    journal = ActivityJournal()
    journal.log("STATE", "System transitioned to ENGAGED via wake-word.")
    journal.log("INTENT", "Processed local intent.", "Text: 'what time is it'")
    print("Journal entry written.")