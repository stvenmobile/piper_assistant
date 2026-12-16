"""
A visit in a few sentences - what Piper remembers of a conversation, from both sides.

    worth_summarizing(turns)      was enough said? (a lone "thank you" - often only noise - isn't a visit to remember)
    request(conversation)         the text to put to the model, with PROMPT and SCHEMA
    clean(reply)                  {"summary", "piper_said", "open"}, checked - what may be stored

The person digest keeps facts about the PERSON; this keeps the CONVERSATION: what it was about, what Piper herself
said (an opinion, a promise) and what was left open - so the next visit can carry on from it. Written when the
visit ends, by the chat model (piper_brain/visit_summarizer.py on the Orin), or overnight for any that were missed
(piper_research/people_digest.py). Stored in visit_summaries, deleted with the conversation.

The limits are those of the digest: a sentence that touches health, money, relationships, religion or politics is
dropped here whatever the model wrote.

Version 1.0.0 - created 2026-12-15, last modified 2026-12-15
History:
    1.0.0  2026-12-15  First version (test case).
"""
from __future__ import annotations

import re

from piper_memory.people import SENSITIVE

MIN_WORDS = 6                    # said by people, over the whole visit
MAX_CHARS = 9000                 # transcript sent to the model (the newest part if longer)
MAX_OPEN = 2

PROMPT = """You are the memory of Piper, a friendly home robot. A conversation has just ended. Write down what she
should remember of it, speaking to Piper: she is "you", the people are called by their names.

- "summary": 1 to 3 short sentences: what they talked about and what came of it. Be specific ("Steve asked how
  robins sense north; you explained cryptochrome"), never "you had a nice chat".
- "piper_said": only if Piper gave an opinion of her own or promised something: that, in one sentence, starting
  with "you". Otherwise "".
- "open": at most 2 things that were really left unfinished - a question she couldn't answer, something they said
  they would come back to. Usually there is nothing: an empty list is a good answer. Never invent one.

Use only what was said. The robot hears through a microphone: a line that makes no sense where it stands is probably
misheard noise - leave it out. Leave out the weather, the time, greetings and goodbyes unless nothing else was said.
Never write down anything about health, money, relationships, religion or politics, or about people who weren't there."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 450},
        "piper_said": {"type": "string", "maxLength": 200},
        "open": {"type": "array", "items": {"type": "string", "maxLength": 160}, "maxItems": MAX_OPEN},
    },
    "required": ["summary", "piper_said", "open"],
}

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def worth_summarizing(turns: list[dict]) -> bool:
    said = " ".join(t.get("text", "") for t in turns or [] if t.get("role") == "person")
    return len(said.split()) >= MIN_WORDS


def request(conv: dict) -> str:
    text = "\n".join(f"{t['who']}: {t['text']}" for t in conv["turns"])
    if len(text) > MAX_CHARS:
        text = "...\n" + text[-MAX_CHARS:]
    names = sorted({t["who"] for t in conv["turns"] if t.get("role") == "person"})
    return f"People in this conversation: {', '.join(names)}\n\nConversation:\n{text}"


def _safe(text, limit: int) -> str:
    """`text` on one line without its sensitive sentences, or one the length cap cut off."""
    text = " ".join(str(text or "").split())
    kept = [s for s in _SENTENCE.split(text) if s and not SENSITIVE.search(s)]
    if len(text) >= limit and len(kept) > 1 and not re.search(r"[.!?]$", kept[-1]):
        kept = kept[:-1]
    return " ".join(kept)[:limit]


def clean(reply: dict | None) -> dict:
    """What may be stored of the model's reply. An empty summary means: nothing to remember."""
    reply = reply if isinstance(reply, dict) else {}
    summary = _safe(reply.get("summary"), 450)
    if not summary:
        return {"summary": "", "piper_said": "", "open": []}
    items = reply.get("open") if isinstance(reply.get("open"), list) else []
    return {"summary": summary, "piper_said": _safe(reply.get("piper_said"), 200),
            "open": [x for x in (_safe(i, 160) for i in items[:MAX_OPEN]) if len(x) > 3]}
