"""
Piper Brain: Deterministic quick-response router for low-latency boilerplate interactions.

"Nothing right now" / "I don't need anything" (kind "nothing"): a short answer that says there's
nothing she can do just now is answered here, and main.py ends the conversation - it used to go to
the LLM. Only short, plain answers: "nothing, but tell me a joke" or a question still go to the LLM.

Version 1.1.0 - created before 2026-11-24 (see git history), last modified 2026-12-01
History:
    1.1.0  2026-12-01  "Nothing right now" answered locally (kind "nothing"). First version block in this file.
"""

import re
import random
from datetime import datetime
from piper_brain.tools import get_local_weather


# "nothing right now", "I don't need anything", "I'm good, thanks", "not right now", "that's all"
NOTHING = re.compile(r"\b(nothing|i don'?t need anything|i do not need anything|don'?t need anything|not right now|"
                     r"not now|no thanks|no thank you|i'?m (good|fine|all set)|all set|that'?s all|that'?s it|"
                     r"never ?mind)\b")
# ... but not when they go on to ask for something, or ask about nothing ("why is there something rather than nothing?")
NOT_NOTHING = re.compile(r"\b(but|tell me|can you|could you|would you|what|why|how|who|where|when|explain|"
                         r"rather than|about nothing|out of nothing|nothing is)\b")


def is_nothing(text: str) -> bool:
    """A short answer that there's nothing she can do just now."""
    t = " ".join(re.sub(r"[^a-z'\s]", " ", (text or "").lower()).split())
    if not t or "?" in (text or "") or len(t.split()) > 8:
        return False
    if re.match(r"(is|are|was|were|does|do|did|can|could|will|would|should|isn't|aren't|doesn't)\b", t):
        return False                                   # a question without its "?" ("is there nothing faster ...")
    return bool(NOTHING.search(t)) and not NOT_NOTHING.search(t)


class QuickResponder:
    def __init__(self):
        self.last_kind = None
        # Strips punctuation, so Whisper's "Goodbye, Piper." becomes "goodbye piper"
        self.clean_re = re.compile(r"[^a-z0-9\s]")

        # Whole-utterance routes: (kind, pattern matched against the cleaned text, reply)
        self.routes = [
            # Greetings: "hey piper", "hello", "hi paper"
            (
                "greeting",
                r"(hello|hi|hey|good morning|good afternoon|good evening)(\s+(piper|paper))?",
                lambda: random.choice([
                    "Hello! How can I help you?",
                    "Hey there! What are we working on?",
                    "Hi! I'm listening.",
                ])
            ),
            # Farewells & exit: "bye piper", "goodbye", "shut down" (main.py acts on these)
            (
                "farewell",
                r"(goodbye|bye|see you|shut down|exit|stop listening)(\s+(piper|paper))?",
                lambda: random.choice([
                    "Goodbye!",
                    "See you later.",
                    "Standing by.",
                ])
            ),
            # Conversational checks
            (
                "chat",
                r"(whats up|what is up|how are you|hows it going)(\s+(piper|paper))?",
                lambda: random.choice([
                    "All systems operational. What's on your mind?",
                    "Doing well, ready to assist.",
                    "Everything is running smoothly.",
                ])
            ),
            # Asking for attention: "can I ask you a question?" (main.py pauses research first)
            (
                "chat",
                r"((can|could|may) i ask (you )?(a )?question|are you (there|busy|free))(\s+(piper|paper))?",
                lambda: random.choice([
                    "Of course! What would you like to know?",
                    "Sure, go ahead.",
                ])
            ),
            # Status check
            (
                "status",
                r"(status|system status|ping)",
                lambda: "All local subsystems online and ready."
            ),
        ]

    # warm replies (main.py: mood "warm" - the plain talking mouth for now; see piper_head/expression.py)
    WARM_KINDS = ("greeting", "farewell", "chat", "nothing")

    def match(self, text: str) -> str | None:
        """The local reply, or None. self.last_kind says which kind of reply it was."""
        self.last_kind = None
        t = text.lower().strip()
        clean = " ".join(self.clean_re.sub("", t).split())

        # Date queries
        if any(q in t for q in ["what is today", "what's today", "what date", "what is the date", "today's date"]):
            now = datetime.now()
            self.last_kind = "date"
            return f"Today is {now.strftime('%A, %B %d, %Y')}."

        # Time queries
        if any(q in t for q in ["what time is it", "what's the time", "current time"]):
            now = datetime.now()
            self.last_kind = "time"
            return f"It is currently {now.strftime('%I:%M %p')}."

        # Weather queries
        if any(q in t for q in ["what is the weather", "what's the weather", "current weather", "weather outside"]):
            self.last_kind = "weather"
            return f"Right now it's {get_local_weather()}."

        # "Nothing right now" - she says so and the conversation ends (main.py)
        if is_nothing(text):
            self.last_kind = "nothing"
            return random.choice(["Okay. I'll be here if you need me.", "Alright, just let me know.",
                                  "Sounds good. I'm here when you need me."])

        # Whole-utterance routes (greetings, farewells, status) - these were defined but never
        # checked before, so "goodbye" went to the LLM and never ended the conversation
        for kind, pattern, reply in self.routes:
            if re.fullmatch(pattern, clean):
                self.last_kind = kind
                return reply()

        return None
