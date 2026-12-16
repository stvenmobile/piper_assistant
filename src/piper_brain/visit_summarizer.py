"""
When a visit ends: send the conversation to piper-mind, then its summary (piper_memory/visit_summary.py).

    finish_visit(payload, people, research)      runs in the background (main.py), never raises

The conversation goes first, so nothing is lost if the summary fails. The summary is written by the chat model,
which is still loaded. While research is in its hours it isn't written here - the GPU goes straight back to
research, and the 05:00 digest writes the missing summaries instead.

Version 1.0.0 - created 2026-12-15, last modified 2026-12-15
History:
    1.0.0  2026-12-15  First version (test case).
"""
from __future__ import annotations

from piper_brain.config import CONFIG
from piper_memory.visit_summary import PROMPT, SCHEMA, clean, request, worth_summarizing


def chat_llm(cfg: dict | None = None):
    """The chat model, with the same settings as the supervisor's (others would make Ollama reload it)."""
    from piper_research.llm import OllamaChat
    cfg = cfg or CONFIG["llm"]
    return OllamaChat(cfg["base_url"], cfg["model"], temperature=0.2, num_ctx=int(cfg.get("num_ctx", 8192)),
                      think=False, keep_alive=cfg.get("keep_alive", "2h"), timeout=60.0, max_tokens=400)


def finish_visit(payload: dict | None, people, research=None, llm=None) -> str:
    """Returns what happened: "nothing", "sent" (no summary needed or possible now) or "summarized"."""
    if not payload:
        return "nothing"
    try:
        cid = people.send_visit(payload)
        names = [t["who"] for t in payload["turns"] if t["role"] == "person"]
        for n in set(names):
            people.forget_cached(n)
        if not cid or not CONFIG["people"].get("summaries", True) or not worth_summarizing(payload["turns"]):
            return "sent"
        if research is not None and research.researching():
            return "sent"
        summary = clean((llm or chat_llm()).json(PROMPT, request(payload), SCHEMA))
        summary["made_by"] = CONFIG["llm"]["model"]
        return "summarized" if people.send_summary(cid, summary, set(names)) else "sent"
    except Exception as e:
        print(f"[People] No visit summary: {type(e).__name__}: {e}")
        return "sent"
