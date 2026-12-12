"""
Get to know someone: one question per visit, to learn a little more about the people Piper knows.

    gtk = GetToKnow(ctx, people_client)
    q = gtk.due("Steve")    -> the question due on this visit, or None (asks nobody anything)
    gtk.ask("Steve", q)     -> {"person", "id", "text", "answer", "outcome"} or None (nothing asked)

When (meet_person.py calls it, only on the greeting path - never when someone came to ask something):
  * right after meeting someone new (name and face done), and
  * when someone known comes back after a real absence.
piper-mind decides whether a question is due (at most one per person per people.ask_min_hours; two
declines in a row double the wait) and which one (the starter set, people_questions.yaml, never one
already answered or declined). This skill also remembers locally, so a piper-mind restart can't make
her ask twice in a day.

Declining is easy: silence, "not now", "skip", "I'd rather not" - she says "No problem" and moves on.
Answering with a question or a request ("what's the weather?") counts as declining too, and the
request is handed back (`pending`) for Piper to answer as usual. Goodbye ends it.

A question may be about Piper herself (q["about"] == "self": only for Steve, alternating with his own,
one a day - piper-mind decides); she thanks him differently and it is recorded as hers.

Version 1.2.0 - created 2026-12-01, last modified 2026-12-12
History:
    1.2.0  2026-12-12  Her own words (ctx.compose): the question in her phrasing (same meaning), a thank-you that
                       reacts to the answer; the old lines are the fallbacks.
    1.1.0  2026-12-01  Questions about Piper herself (about == "self").
    1.0.0  2026-12-01  First version (people design 0.2, phase 1).
"""
from __future__ import annotations

import random
import re
import time

from piper_skills import Context

DECLINE = ("not now", "skip", "pass", "rather not", "don't want", "dont want", "no thanks", "no thank you",
           "later", "next time", "never mind", "nevermind", "not telling", "prefer not", "none of your business",
           "i don't know", "i dont know", "dunno", "no comment")
GOODBYE = ("goodbye", "bye", "see you", "see ya", "good night")
REQUEST = re.compile(r"^\s*(?:hey\s+|hi\s+|ok\s+|okay\s+)?(?:piper[,.]?\s+)?(?:what|what's|whats|how|why|when|where|who|"
                     r"can you|could you|would you|will you|tell me|please|set|play|remind|turn|show|do you|are you|is it)\b",
                     re.IGNORECASE)
THANKS = ["Thanks, good to know.", "Nice! Thanks for telling me.", "Thanks. I'll remember that.", "Good to know, thanks!"]
THANKS_SELF = ["Thanks! I like knowing that about myself.", "Oh, that's good to know. Thanks!",
               "Thank you. I'll remember that about me."]


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9'\s]", " ", (text or "").lower()).split())   # digits: "12" is an answer


def classify(answer: str) -> str:
    """answered | declined | request | goodbye"""
    t = _clean(answer)
    if not t:
        return "declined"
    if any(re.search(r"\b" + re.escape(g) + r"\b", t) for g in GOODBYE) and len(t.split()) <= 4:
        return "goodbye"
    if t in ("no", "nope", "nah") or any(p in t for p in DECLINE) and len(t.split()) <= 8:
        return "declined"
    if REQUEST.match(answer or "") and ((answer or "").strip().endswith("?") or len(t.split()) <= 12):
        return "request"
    return "answered"


class GetToKnow:
    def __init__(self, ctx: Context, people, ask_min_hours: float = 12, enabled: bool = True, clock=time.time,
                 on_asked=lambda q: None):
        self.ctx = ctx
        self.on_asked = on_asked                     # called with what happened (main.py: the conversation log)
        self.people = people
        self.ask_min_s = 3600 * float(ask_min_hours)
        self.enabled = enabled
        self.clock = clock
        self.asked_at: dict[str, float] = {}         # local memory: name -> when last asked
        self.pending: str | None = None              # a request given instead of an answer
        self.last: dict | None = None                # the last question asked and what happened

    def take_pending(self) -> str | None:
        p, self.pending = self.pending, None
        return p

    def due(self, name: str) -> dict | None:
        """The question for `name` on this visit, or None (none due, or piper-mind unreachable)."""
        if not self.enabled or not name or not getattr(self.people, "on", False):
            return None
        last = self.asked_at.get(name.lower())
        if last is not None and self.clock() - last < self.ask_min_s:
            return None
        return self.people.next_question(name)

    def ask(self, name: str, q: dict | None = None) -> dict | None:
        """Ask `name` question `q` (default: the one due). Returns what happened, or None."""
        q = q or self.due(name)
        if not q:
            return None
        self.asked_at[name.lower()] = self.clock()
        about = "self" if q.get("about") == "self" else "person"
        topic = "about you, Piper - something only they can tell you" if about == "self" else "about them"
        self.ctx.say(self.ctx.compose(
            f'Ask {name} your one question for this visit ({topic}), in your own words but keeping its meaning: '
            f'"{q["text"]}". Just the question - "not now" is always a fine answer.',
            q["text"], user=name), "curious")
        answer = self.ctx.hear() or ""
        kind = classify(answer)
        outcome = "answered" if kind == "answered" else "declined"
        if kind == "answered":
            self.ctx.say(self.ctx.compose(
                f'{name} answered your question ("{q["text"]}") with: "{answer[:300]}". Thank them briefly, '
                "reacting to what they said - no follow-up question.",
                random.choice(THANKS_SELF if about == "self" else THANKS), user=name), "warm")
        elif kind == "declined" and answer:
            self.ctx.say(self.ctx.compose(f"{name} would rather not answer your question. Say that's fine, briefly.",
                                          "No problem.", user=name), "neutral")
        elif kind == "request":
            self.pending = answer                    # answered as usual, straight after this
        elif kind == "goodbye":
            self.ctx.say(self.ctx.compose(f"{name} is saying goodbye instead of answering. Say goodbye briefly.",
                                          "Okay. Goodbye!", user=name), "neutral")
        self.people.record_question(name, q["id"], outcome, answer if outcome == "answered" else "", about=about)
        self.ctx.log("PERSON", f"Asked {name}: {q['text']}", f"{kind}: {answer[:80]}")
        self.last = {"person": name, "id": q["id"], "text": q["text"],
                     "answer": answer if outcome == "answered" else "", "outcome": outcome, "about": about,
                     "goodbye": kind == "goodbye"}
        self.on_asked(self.last)
        return self.last
