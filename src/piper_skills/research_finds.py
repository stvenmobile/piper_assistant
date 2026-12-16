"""
Piper Skills: research finds - "Piper, what did the research scan find?", "anything new in the vault?",
and right after, "what else?".

Reads the ResearchVault dashboard's pending items (piper_brain/vault_client.py, read-only) and Piper tells
the person what's new since she last told them: a few at a time, newest first, with the gist of each.
What she has told is remembered (data/research_vault_seen.json), so the next time it's only the newer
ones - and "what else?" within a couple of minutes gives the next few. Finds for Piper's own speech
(the AI scan's "Piper speech:" watch) are pointed out.

Reviewing (promote / delete) stays on the dashboard for now - phase 2 brings it to voice.

    skill = FindsSkill(ctx, VaultClient.from_config(), seen_path)
    skill.wants(text) -> bool;  skill.handle(text, user) -> what goes in the conversation history

Version 1.0.0 - created 2026-12-16
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from piper_skills import Context

PER_TURN = 3                 # finds told at a time
MORE_WITHIN_S = 180          # "what else?" this soon after counts as asking for more finds

MENTION = re.compile(r"\b(?:research (?:scan|vault|inbox|finds?)|the scan|scans? (?:find|found|turn(?:ed)? up)|"
                     r"new finds?|(?:the|my|research) vault|vault finds?|anything new in the vault|"
                     r"research inbox)\b")
MORE = re.compile(r"\b(?:what else|anything else|any more|more finds?|the rest|next ones?|keep going|go on)\b")


def gist(body: str) -> str:
    """"GitHub. One-sentence summary. _Why it might be worth pursuing._" -> the summary, plain."""
    text = re.sub(r"[_*`]", "", body or "").strip()
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if len(parts) >= 2 and len(parts[0]) <= 40:          # the first one is the source ("GitHub.", "HN.")
        parts = parts[1:]
    out = parts[0] if parts else text
    return out[:200]


def is_speech_find(item: dict) -> bool:
    return "piper speech:" in (item.get("body") or "").lower()


class FindsSkill:
    def __init__(self, ctx: Context, client, seen_path: Path | str | None = None, clock=time.time):
        self.ctx = ctx
        self.client = client
        self.seen_path = Path(seen_path) if seen_path else None
        self.clock = clock
        self.last_told = 0.0
        self.seen = self._load()

    # ---- what she has told already --------------------------------------------------------------
    def _load(self) -> set[str]:
        try:
            return set(json.loads(self.seen_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, AttributeError, TypeError):
            return set()

    def _save(self):
        if not self.seen_path:
            return
        try:
            self.seen_path.parent.mkdir(parents=True, exist_ok=True)
            self.seen_path.write_text(json.dumps(sorted(self.seen)[-3000:]), encoding="utf-8")
        except OSError as e:
            print(f"[Vault] couldn't save what was told: {e}")

    # ---- the skill ------------------------------------------------------------------------------
    def wants(self, text: str) -> bool:
        t = (text or "").lower()
        if "password" in t:                              # "my password vault" is Bitwarden, not research
            return False
        if MENTION.search(t):
            return True
        return bool(MORE.search(t)) and self.clock() - self.last_told < MORE_WITHIN_S

    def _say(self, situation: str, fallback: str, user, mood: str = "neutral") -> str:
        line = self.ctx.compose(situation, fallback, user=user)      # "want to hear the rest?" is fine here
        self.ctx.say(line, mood)
        return line

    def handle(self, text: str, user: str | None = None) -> str:
        who = user or "they"
        data = self.client.pending() if self.client else None
        if data is None:
            self.ctx.log("VAULT", "Dashboard unreachable", getattr(self.client, "last_error", "not set up"))
            return self._say(f"{who} asked about the research scan's finds, but you couldn't reach the review "
                             "dashboard on piper-mind. Say so briefly.",
                             "I couldn't reach the research dashboard just now.", user)
        items = data["items"]
        new = [it for it in items if it.get("url") not in self.seen]
        if not new:
            self.last_told = 0.0
            facts = (f"Nothing new since you last told them; {len(items)} finds are still waiting for review on the "
                     "dashboard." if items else "The research inbox is empty - everything has been reviewed.")
            return self._say(f"{who} asked about the research scan's finds. {facts} Say so briefly.", facts, user)

        told = new[:PER_TURN]
        lines = []
        for i, it in enumerate(told, 1):
            tag = " (a speech-model find for you, Piper)" if is_speech_find(it) else ""
            when = f", found {it['found']}" if it.get("found") else ""
            lines.append(f"{i}. [{it.get('topic')}{when}] {it.get('title')}: {gist(it.get('body', ''))}{tag}")
        left = len(new) - len(told)
        topics = sorted({it.get("topic") for it in new})
        facts = (f"{len(new)} new finds since you last told them (in {', '.join(topics)}); {len(items)} waiting "
                 f"for review in all. The newest: " + " ".join(lines)
                 + (f" There are {left} more new ones after these." if left else ""))
        self.ctx.log("VAULT", f"Told {len(told)} of {len(new)} new finds", "; ".join(it.get("title", "") for it in told))
        spoken = self._say(
            f"{who} asked what the research scan found (\"{text}\"). The facts: {facts} Tell them conversationally: "
            "how many new, then each of these finds in a short sentence - what it is and why it's interesting. "
            + (f"End by mentioning there are {left} more if they want to hear them. " if left else "")
            + "They review them (promote or delete) on the dashboard.",
            facts, user, "warm")
        self.seen.update(it["url"] for it in told if it.get("url"))
        self._save()
        self.last_told = self.clock() if left else 0.0
        details = " | ".join(f"{it.get('title')} ({it.get('topic')}): {it.get('body')} <{it.get('url')}>" for it in told)
        return spoken + f"\n[The finds I described: {details}]"
