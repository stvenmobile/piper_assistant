"""
Spoken mode switches: "Piper, please go quiet" and "Piper, I have a question".

    is_go_quiet(text)    asks her to go quiet: no greetings, questions, reminders or replies until
                         someone brings her back
    is_return(text)      brings her back from quiet ("I have a question", "wake up", ...)

Quiet by voice keeps the microphone open - it has to, to hear the way back - but main.py ignores
everything except a return phrase, and logs nothing it hears while quiet. Started with --quiet
(start_quiet.sh) the microphone stays closed as before, so only a restart ends that one.

Version 1.0.0 - created 2026-12-01, last modified 2026-12-01
History:
    1.0.0  2026-12-01  First version.
"""
from __future__ import annotations

import re

# what may come before the request: her name, "please", "can you" ...
LEAD = re.compile(r"^((hey|hi|ok|okay|so|alright|now|um|uh|piper|paper|please|can you|could you|would you|"
                  r"will you|just|you can|you could|time to|i need you to|i want you to)\s+)*")
GO_QUIET = re.compile(
    r"^(go quiet|be quiet|stay quiet|keep quiet|quiet mode|quiet please|hush|do not disturb|"
    r"don't disturb( me)?|stop talking|go silent|silent mode|mute yourself)\b")
RETURN = re.compile(
    r"\b(i have a question|i('ve| have)? got a question|i need you|wake up|you can talk( again)?|"
    r"you can speak( again)?|normal mode|come back|stop being quiet|un ?mute|talk to me)\b")


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^a-z'\s]", " ", (text or "").lower()).split())


def is_go_quiet(text: str) -> bool:
    """A request, not a mention: the phrase comes first (after her name, "please", "can you" ...) and
    little follows it - "Piper, please go quiet for a while", not "why do owls go quiet at dawn?"."""
    t = LEAD.sub("", _clean(text))
    return bool(GO_QUIET.match(t)) and len(t.split()) <= 7


def is_return(text: str) -> bool:
    return bool(RETURN.search(_clean(text)))
