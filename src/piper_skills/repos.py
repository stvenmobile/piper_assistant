"""
Piper Skills: repos - "Piper, anything new in my repos?", "did I forget to push anything?",
"what did I commit this week?".

Asks Quantum tools (/repos/activity: the git repos in E:\\Projects, read-only - it fetches from GitHub
first, which never touches your files) and Piper sums it up in her own words, most useful first:

    "what's new?"       their commits in the period, then commits new on GitHub in the period (the research
                        scan, the Jetson), then unsaved work in those repos; older unsaved work in one line
    "forget to push?"   every repo with unpushed commits or uncommitted changes, biggest first

    skill = RepoSkill(ctx, QuantumClient.from_config())
    skill.wants(text) -> bool;  skill.handle(text, user) -> what goes in the conversation history

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.1.0  2026-12-16  Leads with what happened in the period; older unsaved work gets one line unless they ask
                       about it ("did I forget to push anything?"); an ignore list for other people's projects.
"""
from __future__ import annotations

import re

from piper_skills import Context

MENTION = re.compile(r"\b(?:repos?|repositor(?:y|ies)|github|git|commits?|committed|uncommitted|unpushed|"
                     r"unpulled)\b|\bnew in my projects\b"
                     r"|\b(?:forgot|forget|haven't|have not|didn't|did not|did i)\b.{0,25}\bpush")


def wants(text: str) -> bool:
    return bool(MENTION.search((text or "").lower()))


def period_days(text: str) -> int:
    t = (text or "").lower()
    if "week" in t:
        return 7
    if "yesterday" in t:
        return 2
    return 1


def spoken_name(repo: str) -> str:
    """"piper_assistant" -> "piper assistant", "piper-watch" -> "piper watch"."""
    return re.sub(r"[_\-.]+", " ", repo).strip()


def _names(repos: list[dict], extra) -> str:
    shown = [f"{spoken_name(r['name'])} ({extra(r)})" for r in repos[:4]]
    more = len(repos) - len(shown)
    return ", ".join(shown) + (f", and {more} more" if more > 0 else "")


RISK_Q = re.compile(r"\b(?:forgot|forget|unpushed|uncommitted|not (?:been )?pushed|haven't pushed|"
                    r"need(?:s)? (?:to be )?push|anything to push|left to (?:commit|push)|unsaved|didn't push)\b")


def focus_of(text: str) -> str:
    """"risk" when they're asking what's unsaved or unpushed, else "active" (what's been happening)."""
    return "risk" if RISK_Q.search((text or "").lower()) else "active"


def _at_risk(r: dict) -> bool:
    return bool(r.get("uncommitted") or r.get("ahead"))


def _risk_text(r: dict) -> str:
    bits = []
    if r.get("ahead"):
        bits.append(f"{r['ahead']} unpushed commits")
    if r.get("uncommitted"):
        bits.append(f"{r['uncommitted']} uncommitted files")
    return " and ".join(bits)


def repo_facts(activity: dict, days: int, focus: str = "active", ignore=(), now: float | None = None
               ) -> tuple[str, bool]:
    """The facts for her answer, and whether work in an active repo is at risk.

    focus "active": what happened in the period first (their commits, new commits on GitHub), then unsaved
    work in those same repos; older leftovers elsewhere get one line. focus "risk": every repo with
    uncommitted changes or unpushed commits, biggest first. Repos in `ignore` (clones of other people's
    projects) are left out either way."""
    import time as _time
    now = _time.time() if now is None else now
    skip = {n.lower() for n in ignore}
    repos = [r for r in activity.get("repos") or [] if r.get("name", "").lower() not in skip]
    period = {1: "today", 2: "since yesterday"}.get(days, "this week")
    since = now - days * 86400
    facts = [f"{len(repos)} git repos checked on Quantum."]

    if focus == "risk":
        unpushed = sorted([r for r in repos if r.get("ahead")], key=lambda r: -r["ahead"])
        uncommitted = sorted([r for r in repos if r.get("uncommitted")], key=lambda r: -r["uncommitted"])
        if unpushed:
            facts.append("Committed but not pushed to GitHub: " + _names(unpushed, lambda r: f"{r['ahead']} commits") + ".")
        if uncommitted:
            facts.append("Uncommitted changes in: " + _names(uncommitted, lambda r: f"{r['uncommitted']} files") + ".")
        local = [r for r in repos if "ahead" in r and r["ahead"] is None]
        if local:
            facts.append("Not on GitHub at all (only on Quantum): " + ", ".join(spoken_name(r["name"]) for r in local[:4]) + ".")
        if not (unpushed or uncommitted):
            facts.append("Everything is committed and pushed.")
        return " ".join(facts), bool(unpushed or uncommitted)

    worked = sorted([r for r in repos if r.get("recent")], key=lambda r: -len(r["recent"]))
    def new_in(r):
        return [c for c in r.get("incoming") or [] if (c.get("time") or 0) >= since]
    incoming = [r for r in repos if new_in(r)]
    if worked:
        facts.append(f"Your commits {period} in: " + _names(worked, lambda r: f"{len(r['recent'])}, latest "
                                                                           f"'{r['recent'][0]['subject']}'") + ".")
    else:
        facts.append(f"No commits of yours {period}.")
    if incoming:
        def inc(r):
            latest = new_in(r)[0]
            who = f" by {latest['author']}" if latest.get("author") else ""
            return f"{len(new_in(r))} new, latest '{latest.get('subject', '?')}'{who}"
        facts.append(f"New on GitHub {period}, not pulled to Quantum yet: " + _names(incoming, inc) + ".")
    active = {r["name"] for r in worked + incoming}
    risky_active = [r for r in repos if r["name"] in active and _at_risk(r)]
    if risky_active:
        facts.append("In those, still unsaved: " + _names(risky_active, _risk_text) + ".")
    older = [r for r in repos if r["name"] not in active and _at_risk(r)]
    if older:
        top = max(older, key=lambda r: (r.get("ahead") or 0, r.get("uncommitted") or 0))
        facts.append(f"Separately, {len(older)} older repos have unsaved work (the biggest: "
                     f"{spoken_name(top['name'])}, {_risk_text(top)}) - mention this in a few words only.")
    no_github = [r for r in repos if r.get("fetched") is False and r.get("ahead") is not None]
    if no_github:
        facts.append("Couldn't reach GitHub for: " + ", ".join(spoken_name(r["name"]) for r in no_github[:4]) + ".")
    return " ".join(facts), bool(risky_active)


class RepoSkill:
    def __init__(self, ctx: Context, client, ignore=()):
        self.ctx = ctx
        self.client = client
        self.ignore = tuple(ignore)

    @staticmethod
    def wants(text: str) -> bool:
        return wants(text)

    def _say(self, situation: str, fallback: str, user, mood: str = "neutral") -> str:
        line = self.ctx.compose(situation, fallback, user=user, no_question=True)
        self.ctx.say(line, mood)
        return line

    def handle(self, text: str, user: str | None = None) -> str:
        who = user or "they"
        if self.client is None:
            return self._say(f"{who} asked about their git repos, but you have no connection to Quantum's tools "
                             "set up yet. Say so briefly.",
                             "I can't check the repos yet - I'm not connected to Quantum's tools.", user)
        days = period_days(text)
        activity = self.client.repos_activity(days)
        if activity is None:
            self.ctx.log("REPOS", "Quantum unreachable", getattr(self.client, "last_error", ""))
            return self._say(f"{who} asked what's new in their git repos, but you couldn't reach Quantum - it may "
                             "be off or asleep. Say so briefly.",
                             "I couldn't reach Quantum to check the repos. It might be asleep.", user)
        focus = focus_of(text)
        facts, at_risk = repo_facts(activity, days, focus, self.ignore)
        self.ctx.log("REPOS", "Activity", facts)
        spoken = self._say(
            f"{who} asked what's new in their git repos (\"{text}\"). The facts: {facts} Tell them in two or three "
            "short spoken sentences, using only these facts, in their order. Name only a few repos; no commit "
            "hashes, no file paths.",
            facts, user, "uncertain" if at_risk else "neutral")
        return spoken + f"\n[What I checked: {facts}]"
