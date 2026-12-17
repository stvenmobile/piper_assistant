"""
Piper's skills: self-contained behaviours that hold a short conversation of their own (ask,
listen, act) instead of a single reply. Each skill gets a Context - the few things it may use -
so it can be unit-tested with a scripted fake conversation.

    meet_person   who are you? - the name gate, meeting new people, welcoming people back
    get_to_know   one question per visit
    remember      "remember ...", "forget that", "that's wrong, it's ..."
    backups       "when was the last backup?", "back up now" (through Quantum tools)

ctx.compose(situation, fallback, user=None, must_include=None, no_question=False) -> the line Piper says, in her own
words (main.py wires it to supervisor.compose); `fallback` is said when the model can't word it in
time. The default just returns the fallback, so tests see the old lines.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass
class Context:
    say: Callable[..., None]                 # say(text, mood="neutral") - speak, the mouth shows mood
    hear: Callable[..., str]                 # hear() -> what was said ("" = nothing)
    vision: object                           # piper_vision.client.VisionClient (or a fake)
    log: Callable[..., None] = lambda *a, **k: None     # journal.log(category, message, details)
    compose: Callable[..., str] = lambda situation, fallback, **kw: fallback   # her own words for a moment
