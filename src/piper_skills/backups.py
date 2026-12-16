"""
Piper Skills: backups - "Piper, when was the last backup?", "did the backup run?", "back up now".

The backups themselves are Quantum's job (deploy/backup: restic, daily at 4 AM, to piper-mind). This
skill asks Quantum tools (piper_brain/quantum_client.py) and Piper tells the person in her own words
(ctx.compose), from the facts only:

    status   when the last one finished, how it went, how much changed, whether one is running now;
             says so if the last good one is older than STALE_H (the daily one may have been missed)
    run      starts one right away - no approval needed: it only reads Quantum and adds a new snapshot
             to the backups on piper-mind, which can't delete or change the old ones

    skill = BackupSkill(ctx, QuantumClient.from_config())
    skill.handle(text, user) -> the line she said, or None (not about backups: carry on as usual)

Version 1.2.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.2.0  2026-12-16  Shorter, speakable answers: folder names ("your Projects and Dropbox folders"), not
                       E:\\Projects paths; when, how it went and what changed - not every number.
    1.1.0  2026-12-16  Whisper's "pack up" for "backup" ("Piper, when was the last pack up?" went to the model):
                       read as backup when the sentence is otherwise a backup question or command.
    1.0.0  2026-12-16  First version (Piper's GitHub skill, phase 1).
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta

from piper_skills import Context

STALE_H = 36             # the last good backup is older than this: the daily one was probably missed

MENTION = re.compile(r"\bback(?:ed)?[\s-]?ups?\b")
# "back up now", "run a backup", "back up my projects", "start the backup", "kick off a backup"
RUN = re.compile(r"\b(?:run|start|do|kick off|take|make|trigger|launch)\b[\w\s]{0,15}?\bback[\s-]?up\b"
                 r"|\bback[\s-]?up (?:now|right now|everything|it all)\b"
                 r"|\bback up (?:my|the|all|our)\b")
# ... but a question about a past run is a status question: "did you run a backup?", "when was the last backup?"
ASKS_ABOUT = re.compile(r"\b(?:when|last|did|was|were|has|have|status|how long|ago|latest|recent|working|work|"
                        r"ok|okay|succeed|fail|happen|done|finish)\b")


# Whisper sometimes hears "backup" as "pack up". Only read it that way in a backup-shaped sentence, so
# "help me pack up for the trip" still goes to the model.
PACK_UP = re.compile(r"\bpack(ed)?[\s-]?(ups?)\b")
PACK_UP_AS_BACKUP = re.compile(r"\b(?:last|latest|recent|when|did|status|was|ran|run|start|now)\b")


def is_backup_request(text: str) -> str | None:
    """"run", "status" or None (not about backups)."""
    t = " ".join((text or "").lower().replace("’", "'").split())
    if PACK_UP.search(t) and PACK_UP_AS_BACKUP.search(t):
        t = PACK_UP.sub(lambda m: "back" + (m.group(1) or "") + " " + m.group(2), t)
    if not MENTION.search(t):
        return None
    if RUN.search(t) and not ASKS_ABOUT.search(t):
        return "run"
    return "status"


def parse_time(stamp: str | None) -> datetime | None:
    """PowerShell's round-trip time ("2026-12-16T04:00:02.0965757-05:00", 7 fraction digits) -> aware datetime."""
    if not stamp:
        return None
    s = re.sub(r"(\.\d{6})\d+", r"\1", stamp.strip())
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def describe_when(when: datetime, now: datetime) -> str:
    """'today at 4:00 AM', 'yesterday at 4:16 PM', 'on Monday at 4:00 AM', 'on Dec 9 at 4:00 AM'."""
    when = when.astimezone(now.tzinfo) if now.tzinfo else when.astimezone().replace(tzinfo=None)
    clock = when.strftime("%I:%M %p").lstrip("0")
    days = (now.date() - when.date()).days
    if days <= 0:
        return f"today at {clock}"
    if days == 1:
        return f"yesterday at {clock}"
    if days < 7:
        return f"on {when.strftime('%A')} at {clock}"
    return f"on {when.strftime('%b')} {when.day} at {clock}"


def friendly_sources(sources: str | None) -> str:
    """"E:\\Projects, E:\\Dropbox" -> "your Projects and Dropbox folders" (paths don't speak well)."""
    names = [re.split(r"[\\/]", p.strip().rstrip("\\/"))[-1] for p in (sources or "").split(",") if p.strip()]
    names = [n for n in names if n and not n.endswith(":")]
    if not names:
        return "your files"
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"your {joined} folder" + ("s" if len(names) > 1 else "")


def amount(mb) -> str:
    """42.5 -> "42 MB", 0.1 -> "hardly anything", 2300 -> "2.2 GB"."""
    try:
        mb = float(mb)
    except (TypeError, ValueError):
        return "an unknown amount"
    if mb < 1:
        return "hardly anything"
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def status_facts(status: dict, now: datetime) -> tuple[str, bool]:
    """The facts for her answer, and whether something is wrong (failed, or too old)."""
    facts, wrong = [], False
    last = status.get("last")
    if status.get("running"):
        facts.append("A backup is running on Quantum right now.")
    if not last:
        facts.append("There's no record of any backup having finished yet.")
        return " ".join(facts), not status.get("running")

    finished = parse_time(last.get("finished"))
    when = describe_when(finished, now) if finished else "at an unknown time"
    sources = friendly_sources(last.get("sources"))
    if last.get("ok"):
        facts.append(f"The last backup of {sources} finished {when} and went fine; "
                     f"{amount(last.get('data_added_mb'))} had changed since the one before "
                     f"({last.get('total_gb', '?')} GB backed up in all).")
        if last.get("warnings"):
            facts.append(f"It noted: {last['warnings']}.")
        if finished and now - finished.astimezone(now.tzinfo) > timedelta(hours=STALE_H):
            facts.append("That's older than it should be - the daily 4 AM backup seems to have been missed.")
            wrong = True
    else:
        err = (last.get("error") or "no details").replace("\\", "")
        facts.append(f"The last backup attempt {when} FAILED. The error was: {err[:200]}")
        wrong = True
    return " ".join(facts), wrong


class BackupSkill:
    @staticmethod
    def wants(text: str) -> bool:
        return is_backup_request(text) is not None

    def __init__(self, ctx: Context, client, clock=None):
        self.ctx = ctx
        self.client = client
        self.clock = clock or (lambda: datetime.now().astimezone())

    def _say(self, situation: str, fallback: str, user, mood: str = "neutral") -> str:
        line = self.ctx.compose(situation, fallback, user=user, no_question=True)
        self.ctx.say(line, mood)
        return line

    def handle(self, text: str, user: str | None = None) -> str | None:
        kind = is_backup_request(text)
        if kind is None:
            return None
        who = user or "they"
        if self.client is None:
            self.ctx.log("BACKUP", "Asked, but Quantum tools isn't set up", text)
            return self._say(f"{who} asked about backups, but you have no connection to Quantum's backup tools "
                             "set up yet. Say so briefly.",
                             "I can't check the backups yet - I'm not connected to Quantum's tools.", user)
        if kind == "run":
            return self._run(who, user)
        return self._status(who, user)

    def _status(self, who: str, user) -> str:
        status = self.client.backup_status()
        if status is None:
            self.ctx.log("BACKUP", "Status: Quantum unreachable", getattr(self.client, "last_error", ""))
            return self._say(f"{who} asked about the backups, but you couldn't reach Quantum to check - it may be "
                             "off or asleep. Say so briefly.",
                             "I couldn't reach Quantum to check on the backups. It might be asleep.", user)
        facts, wrong = status_facts(status, self.clock())
        self.ctx.log("BACKUP", "Status", facts)
        return self._say(f"{who} asked about the backups of Quantum. The facts: {facts} Tell them in one short "
                         "sentence, using only these facts: when, and whether it went fine - add the amounts only "
                         "if they asked for detail" + (" - and make clear something needs attention." if wrong
                                                       else "."),
                         facts, user, "uncertain" if wrong else "neutral")

    def _run(self, who: str, user) -> str:
        result = self.client.backup_run()
        if result is None:
            self.ctx.log("BACKUP", "Run: Quantum unreachable", getattr(self.client, "last_error", ""))
            return self._say(f"{who} asked you to back up now, but you couldn't reach Quantum - it may be off or "
                             "asleep. Say so briefly.",
                             "I couldn't reach Quantum to start a backup. It might be asleep.", user)
        if result.get("started"):
            self.ctx.log("BACKUP", "Started a backup", "on request")
            return self._say(f"{who} asked you to back up now, and you've just started a backup of their projects and "
                             "Dropbox on Quantum, to piper-mind. It usually takes a minute or two. Tell them it's "
                             "running and that they can ask you later how it went.",
                             "Okay, I've started a backup. It usually takes a minute or two - ask me later how it went.",
                             user, "warm")
        reason = result.get("reason", "")
        self.ctx.log("BACKUP", "Didn't start a backup", reason + " " + result.get("error", ""))
        if reason in ("already running", "just started"):
            return self._say(f"{who} asked you to back up now, but a backup is already running on Quantum. Say so "
                             "briefly - no need to start another.",
                             "A backup is already running - no need to start another.", user)
        return self._say(f"{who} asked you to back up now, but Quantum couldn't start it ({result.get('error') or reason}). "
                         "Say so briefly, and that the 4 AM backup will still run.",
                         "I couldn't start a backup just now. The 4 AM one will still run.", user, "uncertain")
