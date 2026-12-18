"""
Piper's picture of herself, for the conversation prompt ("ABOUT YOURSELF").

    me = SelfModel(people_client)
    me.text()       the prompt block: her body, models and schedule (read here, on the Orin, from her own
                    systems), what Steve has told her about herself and the brief of her own research
                    (from piper-mind, /api/self/context, cached) - or less, if piper-mind is away

Nothing here is stored: it is read fresh (the source is always the truth). What Steve tells her about
herself is learned by the nightly digest (piper_research/people_digest.py, self_store.py).

Version 1.1.0 - created 2026-12-01, last modified 2026-12-18
History:
    1.1.0  2026-12-18  The maintenance window (maintenance.window), and whether her last start fell inside it.
                       What changed in her code, from her last weekly review.
    1.0.0  2026-12-01  First version (self design 0.2).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from piper_brain.config import CONFIG

STARTED = time.time()


def _body() -> str:
    try:
        from piper_health import probe
        info = probe.machine_info()
    except Exception:
        return ""
    cpu = info.get("cpu") or "a computer"
    return f"you run on {cpu} ({info.get('cores')} cores, {info.get('memory_gb')} GB memory)"


def _models() -> str:
    a, llm, rs = CONFIG["audio"], CONFIG["llm"], CONFIG["research"]
    voice = f"Kokoro ({a.get('kokoro_voice')})" if a.get("tts_engine") == "kokoro" else "Piper TTS"
    return (f"you think with {llm.get('model')} in conversation and {rs.get('model')} for research, both on the "
            f"PC called QUANTUM; you hear with Whisper ({a.get('whisper_model')}) and speak with {voice}")


def _schedule() -> str:
    rh = CONFIG["research"].get("rhythm", {})
    pause = rh.get("pause") or []
    research = "from 2 to 8 in the morning" if pause == ["08:00-02:00"] else f"outside {', '.join(pause) or 'no set hours'}"
    return (f"you research {research}; between {rh.get('consolidate', '05:00-07:00')} you go over the day's "
            f"conversations and reflect on your research, and write a report at {rh.get('report_at', '07:00')}")


def maintenance_text(window: str, started: datetime, owner: str = "Steve") -> str:
    """The promise about updates, and whether her last start kept it. "" without a (valid) window."""
    try:
        a, b = (datetime.strptime(t.strip(), "%H:%M").time() for t in str(window or "").split("-"))
    except ValueError:
        return ""
    say = lambda t: t.strftime("%I:%M %p").lstrip("0")
    at = started.time()
    inside = a <= at < b if a <= b else at >= a or at < b
    return (f"every day between {say(a)} and {say(b)} is your maintenance window: {owner} may shut you down then to update your "
            f"code, and starts you again afterwards. The promise is to avoid it at other times, unless something is broken. "
            f"What you have learned and remembered is stored, and is still there when you wake. Your last start was at "
            f"{say(started)} on {started:%A, %B} {started.day}, {'inside' if inside else 'outside'} that window")


def _ago(iso: str | None) -> str:
    try:
        d = datetime.now(timezone.utc) - datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return ""
    return f"{d.days} days" if d.days >= 1 else "less than a day"


def self_text(mind: dict, body: str = "", models: str = "", schedule: str = "", uptime_h: float | None = None,
              maintenance: str = "") -> str:
    """The ABOUT YOURSELF block, from the pieces (testable without hardware)."""
    lines = []
    for part in (body, models, schedule, maintenance):
        if part:
            lines.append(f"- {part[0].upper()}{part[1:]}.")
    for f in (mind or {}).get("facts") or []:
        t = f["text"]
        lines.append(f"- {t[0].upper()}{t[1:]}" + ("" if t.endswith(".") else "."))
    life = (mind or {}).get("life") or {}
    if life.get("conversations"):
        since = _ago(life.get("first_conversation"))
        lines.append(f"- You know {life.get('people_known', 0)} people and have had {life['conversations']} conversations"
                     + (f" over {since}." if since else "."))
    if uptime_h is not None:
        lines.append(f"- You were last started {uptime_h:.0f} hours ago." if uptime_h >= 1 else "- You were started a few minutes ago.")
    r = (mind or {}).get("research") or {}
    if r.get("code_changes"):
        lines.append(f"- What changed in your code, from your last weekly review: {r['code_changes']}")
    rl = []
    for t in r.get("in_progress") or []:
        rl.append(f"  - {t['name']} ({'resting' if t['status'] == 'resting' else t['stage']})"
                  + (f": {t['position']}" if t.get("position") else ""))
    if r.get("deeply_explored"):
        rl.append("  - Deeply explored (mastered): " + "; ".join(r["deeply_explored"]))
    if r.get("mastery_candidate"):
        rl.append(f"  - You have asked for mastery of: {r['mastery_candidate']} (waiting for your household to confirm)")
    if r.get("overnight"):
        rl.append(f"  - Last night: {r['overnight']}")
    if rl:
        lines.append("- YOUR RESEARCH (true, current - talk about it from this):")
        lines += rl
    if not lines:
        return ""
    return ("\n\nABOUT YOURSELF:\n" + "\n".join(lines)
            + "\nUse this when it's relevant or someone asks. If asked something about yourself that isn't here, "
              "say you don't know yet - never invent it.")


class SelfModel:
    def __init__(self, people=None, clock=time.time):
        self.people = people                 # a PeopleClient (its connection to piper-mind)
        self.clock = clock
        self._fixed = None                   # body, models, schedule, maintenance: read once

    def text(self) -> str:
        if self._fixed is None:
            self._fixed = (_body(), _models(), _schedule())
            self._maintenance = maintenance_text(CONFIG.get("maintenance", {}).get("window", ""), datetime.fromtimestamp(STARTED),
                                                 CONFIG.get("people", {}).get("owner") or "your household")
        mind = self.people.self_context() if self.people is not None else {}
        return self_text(mind, *self._fixed, uptime_h=(self.clock() - STARTED) / 3600,
                         maintenance=self._maintenance)
