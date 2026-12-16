"""
One visit's conversation, collected as it happens, sent to piper-mind when it ends.

    log = ConversationLog()
    log.add("Steve", "What's the weather?")            a line someone said (vision's name for them)
    log.add("Piper", "Sunny, 18 degrees.", "piper")    a line Piper said
    log.note_question({"person", "id", "text", "answer", "outcome"})   the one question, if she asked it
    payload = log.finish()                             the visit (None if nobody but Piper spoke),
                                                       and the log is empty again

A visit starts with its first line and ends when Piper goes IDLE (main.py calls finish()).

Version 1.1.0 - created 2026-12-01, last modified 2026-12-15
History:
    1.1.0  2026-12-15  drop(name): after "forget me" the visit's own lines go too (it was sent to piper-mind
                       afterwards, and the person was learned all over again).
    1.0.0  2026-12-01  First version (people design 0.2, phase 1).
"""
from __future__ import annotations

import re
import threading
import time


class ConversationLog:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.lock = threading.Lock()
        self._reset()

    def _reset(self):
        self.turns: list[dict] = []
        self.question: dict = {}
        self.started = None

    def add(self, who: str, text: str, role: str = "person"):
        text = " ".join(str(text or "").split())
        if not text:
            return
        with self.lock:
            t = self.clock()
            if self.started is None:
                self.started = t
            self.turns.append({"who": "Piper" if role == "piper" else (who or "Someone"),
                               "role": "piper" if role == "piper" else "person", "text": text, "t": t})

    def note_question(self, q: dict | None):
        if q:
            with self.lock:
                self.question = dict(q)

    def people(self) -> list[str]:
        with self.lock:
            return sorted({t["who"] for t in self.turns if t["role"] == "person" and t["who"] != "Someone"})

    def drop(self, name: str):
        """Forget `name`'s part of this visit: their lines, Piper's lines that name them, their question."""
        low = str(name or "").lower()
        named = re.compile(r"\b" + re.escape(low) + r"\b", re.IGNORECASE)
        with self.lock:
            self.turns = [t for t in self.turns if t["who"].lower() != low and not (low and named.search(t["text"]))]
            if str(self.question.get("person", "")).lower() == low:
                self.question = {}

    def finish(self) -> dict | None:
        with self.lock:
            spoke = any(t["role"] == "person" and t["who"] != "Someone" for t in self.turns)
            payload = None
            if spoke:
                payload = {"started_at": self.started, "ended_at": self.turns[-1]["t"],
                           "turns": list(self.turns), "question": dict(self.question)}
            self._reset()
            return payload
