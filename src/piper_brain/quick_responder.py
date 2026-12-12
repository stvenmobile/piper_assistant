"""
Piper Brain: the quick router - spots the few utterances that change what Piper does next
(goodbye, "nothing right now", shut down, status) without asking the model what they mean.

It no longer decides what she SAYS. match() returns a QuickIntent: its kind (for main.py: end the
conversation, shut down, ...), a `situation` for supervisor.compose() - what is happening and what
she should get across - and a `fallback` line, said only if the model can't word it in time.
Everything else, date, time and weather included, goes to the model, which already has the date,
time and weather in front of it.

"Nothing right now" / "I don't need anything" (kind "nothing"): a short answer that there's nothing
she can do just now; main.py ends the conversation. Only short, plain answers: "nothing, but tell me
a joke" or a question still go to the model.

Version 2.0.0 - created before 2026-11-24 (see git history), last modified 2026-12-12
History:
    2.0.0  2026-12-12  Intents, not canned replies: match() returns QuickIntent(kind, situation, fallback)
                       and main.py has Piper word the line herself (supervisor.compose). Date, time and
                       weather are no longer answered from templates; "how are you" / "what's up" and
                       "can I ask you a question" go to the model too (and research_hold.just_attention).
                       "shut down" / "exit" is its own kind ("shutdown"), no longer a farewell.
    1.1.0  2026-12-01  "Nothing right now" answered locally (kind "nothing"). First version block in this file.
"""

import re
import random
from dataclasses import dataclass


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


@dataclass
class QuickIntent:
    kind: str           # greeting | farewell | shutdown | status | nothing
    situation: str      # for supervisor.compose(): what is happening, what to get across
    fallback: str       # said only if the model can't word it in time
    no_question: bool = False   # a goodbye / shutting down / "nothing": a line that asks something is rejected

    def __str__(self):
        return self.fallback


class QuickResponder:
    def __init__(self):
        self.last_kind = None
        # Strips punctuation, so Whisper's "Goodbye, Piper." becomes "goodbye piper"
        self.clean_re = re.compile(r"[^a-z0-9\s]")

        # Whole-utterance routes: (kind, pattern matched against the cleaned text, situation, fallbacks)
        self.routes = [
            # Greetings: "hey piper", "hello", "hi paper" (main.py usually catches these first, as
            # research_hold.just_attention)
            ("greeting", r"(hello|hi|hey|good morning|good afternoon|good evening)(\s+(piper|paper))?",
             "They just greeted you. Greet them back, and let them know you're listening.",
             ["Hello! How can I help you?", "Hey there! What are we working on?", "Hi! I'm listening."]),
            # Shut down: main.py stops the program after she has said it
            ("shutdown", r"(shut down|shutdown|exit)(\s+(piper|paper))?(\s+now)?",
             "You are being shut down right now - powering OFF, not starting up. Say a short goodbye - no question.",
             ["Shutting down. Goodbye!"]),
            # Farewells: main.py ends the conversation after she has said it
            ("farewell", r"(ok(ay)?\s+)?(goodbye|good bye|bye( bye)?|see you( later)?|see ya|good night|stop listening)"
                         r"(\s+(piper|paper))?(\s+(now|then|for now))?",
             "They're saying goodbye and the conversation ends here. Say goodbye briefly - no question.",
             ["Goodbye!", "See you later.", "Standing by."]),
            # Status check
            ("status", r"(status|system status|status check|ping)(\s+(piper|paper))?",
             "They asked for your status. Tell them in a sentence how you're doing - that you're up and "
             "listening, and anything worth mentioning from ABOUT YOURSELF.",
             ["All local subsystems online and ready."]),
        ]

    # warm replies (main.py: mood "warm" - the plain talking mouth for now; see piper_head/expression.py)
    WARM_KINDS = ("greeting", "farewell", "nothing")
    # kinds after which main.py ends the conversation
    ENDING_KINDS = ("farewell", "nothing")

    def match(self, text: str) -> QuickIntent | None:
        """The intent, or None (the model answers). self.last_kind says which kind it was."""
        self.last_kind = None
        clean = " ".join(self.clean_re.sub("", (text or "").lower().strip()).split())

        # "Nothing right now" - she says so and the conversation ends (main.py)
        if is_nothing(text):
            self.last_kind = "nothing"
            return QuickIntent("nothing",
                               "They said they don't need anything right now, and the conversation ends here. "
                               "Acknowledge it briefly and let them know you're around - no question.",
                               random.choice(["Okay. I'll be here if you need me.", "Alright, just let me know.",
                                              "Sounds good. I'm here when you need me."]), no_question=True)

        for kind, pattern, situation, fallbacks in self.routes:
            if re.fullmatch(pattern, clean):
                self.last_kind = kind
                return QuickIntent(kind, situation, random.choice(fallbacks),
                                   no_question=kind in ("farewell", "shutdown"))

        return None
