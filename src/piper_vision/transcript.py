"""
The running dialog shown on the vision preview page: what Piper heard and what she said, newest
last. A fixed-size ring buffer in memory (vision.transcript_lines): when it is full the oldest lines
drop off, and a restart of the vision service clears it. Nothing is written to disk.

Each line gets a sequence number, so the page asks only for what it hasn't seen yet
(`since(n)`), and notices when lines it had have already fallen off.

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version.
"""
from __future__ import annotations

import threading
import time
from collections import deque

MAX_TEXT = 2000                     # one line can't be longer than this (characters)


class Transcript:
    def __init__(self, max_lines: int = 500):
        self.lines: deque = deque(maxlen=max(1, int(max_lines)))
        self.next_n = 1
        self.lock = threading.Lock()

    def add(self, who: str, text: str, role: str = "person", at: float | None = None) -> dict | None:
        """role: "piper" or "person". Empty text is ignored."""
        text = " ".join(str(text or "").split())[:MAX_TEXT]
        if not text:
            return None
        with self.lock:
            line = {"n": self.next_n, "t": at if at is not None else time.time(),
                    "who": str(who or "Someone")[:40], "role": "piper" if role == "piper" else "person",
                    "text": text}
            self.next_n += 1
            self.lines.append(line)
            return line

    def since(self, n: int = 0) -> dict:
        """Lines numbered above n, and the number to ask from next time. `first` is the oldest line
        still kept: a page whose last line is older than that has missed some (they fell off)."""
        with self.lock:
            out = [dict(l) for l in self.lines if l["n"] > n]
            first = self.lines[0]["n"] if self.lines else self.next_n
            return {"lines": out, "next": self.next_n - 1, "first": first, "max": self.lines.maxlen}
