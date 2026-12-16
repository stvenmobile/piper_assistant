"""
The running dialog shown on the vision preview page: what Piper heard and what she said, newest
last. A fixed-size ring buffer (vision.transcript_lines): when it is full the oldest lines drop off.

It is also kept in a plain text file (vision.transcript_file, log/dialog.txt - git-ignored), one
line per line of dialog:

    2026-11-29 22:41:05 | Steve | Give me a short history of the Crusades.
    2026-11-29 22:41:09 | Piper | The Crusades were a series of religious wars ...

At start-up the last transcript_lines lines are read back, so the page shows what was said before
the restart. The file is trimmed back to transcript_lines whenever it grows to twice that, so it
never gets big. If the file can't be written, the dialog carries on in memory (said once).

Each line gets a sequence number, so the page asks only for what it hasn't seen yet
(`since(n)`), and notices when lines it had have already fallen off.

Version 1.2.0 - created 2026-11-29, last modified 2026-12-15
History:
    1.2.0  2026-12-15  forget(name): "forget me" also clears their lines here, in memory and in the file.
    1.1.0  2026-11-29  Persistent: appended to a text file and read back at start-up (restored_upto).
    1.0.0  2026-11-29  First version (memory only).
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

MAX_TEXT = 2000                     # one line can't be longer than this (characters)
SEP = " | "
STAMP = "%Y-%m-%d %H:%M:%S"


def _who(who) -> str:
    return " ".join(str(who or "Someone").replace("|", "/").split())[:40] or "Someone"


class Transcript:
    def __init__(self, max_lines: int = 500, path: str | Path | None = None):
        self.lines: deque = deque(maxlen=max(1, int(max_lines)))
        self.next_n = 1
        self.lock = threading.Lock()
        self.path = Path(path) if path else None
        self.file_lines = 0                     # lines in the file (to know when to trim it)
        self.write_failed = False
        self.restored_upto = 0                  # the last line read back from the file (0 = none)
        if self.path is not None:
            self._load()

    # --- the file ------------------------------------------------------------------------------
    def _load(self):
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return
        except OSError as e:
            print(f"[Vision] Can't read the dialog file {self.path}: {e}")
            return
        rows = text.splitlines()
        self.file_lines = len(rows)
        for row in rows[-self.lines.maxlen:]:
            parts = row.split(SEP, 2)
            if len(parts) != 3:
                continue
            try:
                t = datetime.strptime(parts[0], STAMP).timestamp()
            except ValueError:
                continue
            who = parts[1]
            self._append(who, parts[2], "piper" if who == "Piper" else "person", t)
        self.restored_upto = self.next_n - 1
        if self.restored_upto:
            print(f"[Vision] Dialog: {self.restored_upto} earlier lines from {self.path}")

    def _write(self, line: dict):
        if self.path is None:
            return
        try:
            if self.file_lines >= 2 * self.lines.maxlen:            # trim: keep what's in memory
                self.path.write_text("".join(self._row(l) for l in self.lines), encoding="utf-8")
                self.file_lines = len(self.lines)
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(self._row(line))
                self.file_lines += 1
            self.write_failed = False
        except OSError as e:
            if not self.write_failed:
                print(f"[Vision] Can't write the dialog file {self.path}: {e} (keeping it in memory)")
            self.write_failed = True

    @staticmethod
    def _row(l: dict) -> str:
        return f"{datetime.fromtimestamp(l['t']).strftime(STAMP)}{SEP}{l['who']}{SEP}{l['text']}\n"

    # --- lines ---------------------------------------------------------------------------------
    def _append(self, who, text, role, t) -> dict:
        line = {"n": self.next_n, "t": t, "who": _who(who),
                "role": "piper" if role == "piper" else "person", "text": text}
        self.next_n += 1
        self.lines.append(line)
        return line

    def add(self, who: str, text: str, role: str = "person", at: float | None = None) -> dict | None:
        """role: "piper" or "person". Empty text is ignored."""
        text = " ".join(str(text or "").split())[:MAX_TEXT]
        if not text:
            return None
        with self.lock:
            line = self._append(who, text, role, at if at is not None else time.time())
            self._write(line)
            return dict(line)

    @staticmethod
    def _without(rows: list[tuple[str, str]], name: str) -> list[bool]:
        """Which (who, text) rows stay once `name` is forgotten: not their lines, not Piper's replies to them, nor
        anything that names them."""
        low, named = name.lower(), re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
        keep, with_them = [], False
        for who, text in rows:
            if who != "Piper":
                with_them = who.lower() == low
            keep.append(not with_them and not named.search(text))
        return keep

    def forget(self, name: str) -> int:
        """Remove `name` from the dialog (memory and file). Returns how many lines in memory went."""
        name = _who(name) if str(name or "").strip() else ""
        if not name:
            return 0
        with self.lock:
            lines = list(self.lines)
            keep = self._without([(l["who"], l["text"]) for l in lines], name)
            self.lines = deque((l for l, k in zip(lines, keep) if k), maxlen=self.lines.maxlen)
            if self.path is not None and self.path.exists():
                try:                                     # the file can hold older lines than memory does
                    rows = [r.split(SEP, 2) for r in self.path.read_text(encoding="utf-8", errors="replace").splitlines()]
                    rows = [r for r in rows if len(r) == 3]
                    left = [r for r, k in zip(rows, self._without([(r[1], r[2]) for r in rows], name)) if k]
                    self.path.write_text("".join(SEP.join(r) + "\n" for r in left), encoding="utf-8")
                    self.file_lines = len(left)
                except OSError as e:
                    print(f"[Vision] Can't clear {name} from the dialog file {self.path}: {e}")
            return keep.count(False)

    def since(self, n: int = 0) -> dict:
        """Lines numbered above n, and the number to ask from next time. `first` is the oldest line
        still kept: a page whose last line is older than that has missed some (they fell off).
        `restored_upto`: lines up to this number were read back from the file at start-up."""
        with self.lock:
            out = [dict(l) for l in self.lines if l["n"] > n]
            first = self.lines[0]["n"] if self.lines else self.next_n
            return {"lines": out, "next": self.next_n - 1, "first": first, "max": self.lines.maxlen,
                    "restored_upto": self.restored_upto}
