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

A reply that isn't an answer at all - a pleasantry or something meant for another moment ("good to see you
too", "I don't need anything right now") - is "unclear": nothing is recorded, so the question stays and can
be asked on another visit, and she lets it go without comment.

Declining is easy: silence, "not now", "skip", "I'd rather not" - she says "No problem" and moves on.
Answering with a question or a request ("what's the weather?") counts as declining too, and the
request is handed back (`pending`) for Piper to answer as usual. Goodbye ends it.

A real answer can turn into a little conversation: a random number of follow-up questions
(people.followups_min..followups_max, 1 to 4 by default), each one hers, about what they just said.
Any decline, request, goodbye or silence ends it there; a short "no" or "I don't know" to a follow-up
is an answer, not a decline. Then she reacts to what she heard, without another question. Everything
said is in the visit's conversation for the nightly digest, and the recorded answer carries the
follow-ups too.

A question may be about Piper herself (q["about"] == "self": only for Steve, alternating with his own,
one a day - piper-mind decides); she thanks him differently and it is recorded as hers.

Version 1.4.0 - created 2026-12-01, last modified 2026-12-19
History:
    1.4.0  2026-12-19  "Unclear": a pleasantry instead of an answer is no longer recorded as the answer (it stays
                       unasked). Seen 2026-12-19: "Which room am I in?" was recorded as answered with "Good to see you
                       also.", "Why did you call me Piper?" with "I don't need anything right now."
    1.3.0  2026-12-12  Follow-up questions: 1 to 4 (random) after a real answer, so it is a short conversation,
                       not always one question and one thank-you. No follow-ups when the model can't word them.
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


# replies that aren't answers to anything she asked: greetings, thanks, "I don't need anything" (said as she spoke)
PLEASANTRIES = re.compile(
    r"\b(?:(?:it's |its )?(?:good|nice|great) to see you(?: too| also| again)?|good (?:morning|afternoon|evening)|"
    r"how are you(?: doing)?|i'm (?:good|fine|ok|okay)|im (?:good|fine|ok|okay)|thank you|thanks|"
    r"i don't need anything(?: right now| now)?|i dont need anything(?: right now| now)?|nothing right now|"
    r"not right now|hello|hi|hey|ok|okay|yeah|yes|sure|well|oh|um|uh|piper|you too|me too|also|again)\b")


def is_pleasantry(answer: str) -> bool:
    """Nothing but greetings, thanks or "I don't need anything" - not an answer to her question."""
    t = _clean(answer)
    return bool(t) and not PLEASANTRIES.sub(" ", t).strip()


# to a follow-up ("do you build them yourself?") these are answers, not declines
FOLLOWUP_ANSWERS = ("no", "nope", "nah", "not really", "i don't know", "i dont know", "dunno", "no comment")


def classify(answer: str, followup: bool = False) -> str:
    """answered | declined | request | goodbye | unclear"""
    t = _clean(answer)
    if not t:
        return "declined"
    if not followup and t not in ("no", "nope", "nah") and is_pleasantry(answer):
        return "unclear"
    if any(re.search(r"\b" + re.escape(g) + r"\b", t) for g in GOODBYE) and len(t.split()) <= 4:
        return "goodbye"
    if followup and t in FOLLOWUP_ANSWERS:
        return "answered"
    if t in ("no", "nope", "nah") or any(p in t for p in DECLINE) and len(t.split()) <= 8:
        return "declined"
    if REQUEST.match(answer or "") and ((answer or "").strip().endswith("?") or len(t.split()) <= 12):
        return "request"
    return "answered"


class GetToKnow:
    def __init__(self, ctx: Context, people, ask_min_hours: float = 12, enabled: bool = True, clock=time.time,
                 on_asked=lambda q: None, followups: tuple[int, int] = (1, 4), rng: random.Random | None = None):
        self.ctx = ctx
        self.on_asked = on_asked                     # called with what happened (main.py: the conversation log)
        self.people = people
        self.ask_min_s = 3600 * float(ask_min_hours)
        self.enabled = enabled
        self.clock = clock
        self.asked_at: dict[str, float] = {}         # local memory: name -> when last asked
        self.pending: str | None = None              # a request given instead of an answer
        self.last: dict | None = None                # the last question asked and what happened
        self.followups = (max(0, int(followups[0])), max(0, int(followups[1])))
        self.rng = rng or random.Random()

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
        if kind == "unclear":                        # not an answer: nothing recorded, the question stays for later
            self.ctx.log("PERSON", f"Asked {name}: {q['text']}", f"unclear (not recorded): {answer[:80]}")
            self.last = {"person": name, "id": q["id"], "text": q["text"], "answer": "", "outcome": "unclear",
                         "about": about, "followups": [], "goodbye": False}
            self.on_asked(self.last)
            return self.last
        outcome = "answered" if kind == "answered" else "declined"
        follow = []                                  # [(her follow-up question, their answer)]
        if kind == "answered":
            kind = self._follow_up(name, q, answer, about, follow)
        else:
            self._respond(name, kind, answer)
        recorded = answer + "".join(f" [then asked: {fq} - answered: {fa}]" for fq, fa in follow)
        self.people.record_question(name, q["id"], outcome, recorded if outcome == "answered" else "", about=about)
        self.ctx.log("PERSON", f"Asked {name}: {q['text']}", f"{kind}: {answer[:80]}")
        self.last = {"person": name, "id": q["id"], "text": q["text"],
                     "answer": recorded if outcome == "answered" else "", "outcome": outcome, "about": about,
                     "followups": [{"text": fq, "answer": fa} for fq, fa in follow],
                     "goodbye": kind == "goodbye"}
        self.on_asked(self.last)
        return self.last

    def _follow_up(self, name: str, q: dict, answer: str, about: str, follow: list) -> str:
        """A few follow-up questions after a real answer, then her reaction. Returns how it ended
        (answered / declined / request / goodbye)."""
        exchange = [(q["text"], answer)]
        lo, hi = self.followups
        wanted = self.rng.randint(lo, hi) if hi >= lo else 0
        subject = "you, Piper" if about == "self" else "them"
        for _ in range(wanted):
            so_far = " ".join(f'You asked: "{a}" They said: "{b[:300]}"' for a, b in exchange)
            question = self.ctx.compose(
                f"You're getting to know {name}, chatting about {subject}. So far - {so_far} "
                "React to what they just said in a few words, then ask ONE natural, curious follow-up question "
                "about it. Casual and short; don't ask something they already told you.",
                "", user=name)
            if not question:                         # the model couldn't word one: no canned follow-ups
                break
            self.ctx.say(question, "curious")
            reply = self.ctx.hear() or ""
            kind = classify(reply, followup=True)
            if kind != "answered":
                if reply:                            # silence: they've moved on - nothing to say
                    self._respond(name, kind, reply)
                return kind
            follow.append((question, reply))
            exchange.append((question, reply))
        last_q, last_a = exchange[-1]
        self.ctx.say(self.ctx.compose(
            f'{name} answered your question ("{last_q}") with: "{last_a[:300]}". React to it briefly and warmly, '
            "and thank them for telling you - no further question.",
            random.choice(THANKS_SELF if about == "self" else THANKS), user=name, no_question=True), "warm")
        return "answered"

    def _respond(self, name: str, kind: str, answer: str):
        """What she says when they don't answer: declined, a request instead, or goodbye."""
        if kind == "declined" and answer:
            self.ctx.say(self.ctx.compose(f"{name} would rather not answer your question. Say that's fine, briefly.",
                                          "No problem.", user=name), "neutral")
        elif kind == "request":
            self.pending = answer                    # answered as usual, straight after this
        elif kind == "goodbye":
            self.ctx.say(self.ctx.compose(f"{name} is saying goodbye instead of answering. Say goodbye briefly.",
                                          "Okay. Goodbye!", user=name, no_question=True), "neutral")
