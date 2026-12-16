"""
Piper's mail sorter: it reads unread inbox mail, decides where each message belongs, writes that down and - with
mail.move on - files junk under [AI] Junk and possible junk under [AI] Potential Junk. Filed mail stays unread and
nothing is ever deleted. With mail.move off (PIPER_MAIL_MOVE=false in .env) it only reports, and opens the inbox
read-only.

A message is moved once: put it back in the inbox yourself and it stays there.

    python3 src/piper_mail/service.py                   one pass over every account (the systemd timer runs this)
    python3 src/piper_mail/service.py --check           sign in, read the whitelists, judge nothing
    python3 src/piper_mail/service.py --report [DAYS]   what it decided in the last DAYS (default 1)
    python3 src/piper_mail/service.py --undo [DAYS]     put what it moved in the last DAYS (default 1) back in the inbox
    python3 src/piper_mail/service.py --redo            judge again what it hasn't moved (after a whitelist change)

Runs on piper-mind; the model is Piper's chat model on QUANTUM, so no mail leaves the house. A pass waits while research
is working or held for a conversation, and looks again before every message. If anything goes wrong - the
whitelist can't be read, Ollama is away - the message is left alone and tried again on the next pass.

Accounts: data/mail/accounts.yaml (git-ignored, like all of data/; keep it readable by you only):
    - address: someone@gmail.com
      app_password: "abcd efgh ijkl mnop"
      whitelist: whitelist-someone.csv          # beside this file (piper_mail/rules.py)
Decisions: data/mail/mail.db - sender, subject and reason, never the text; kept mail.keep_days.

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.1.0  2026-12-16  Moves mail (mail.move): junk to [AI] Junk, possible junk to [AI] Potential Junk. --undo. The report
                       says what was moved and what only would be. --redo keeps what was already moved.
    1.0.0  2026-12-16  First version, report only (test case).
"""
from __future__ import annotations

import argparse
import imaplib
import json
import sqlite3
import sys
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml                                                    # noqa: E402

from piper_brain.config import CONFIG, ROOT_DIR                # noqa: E402
from piper_mail.classify import classify                       # noqa: E402
from piper_mail.mailbox import FOLDERS, Mailbox                # noqa: E402
from piper_mail.rules import Whitelist, sender                 # noqa: E402
from piper_research.llm import LLMError, OllamaChat            # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS decisions (account TEXT, gmail_id TEXT, decided_at TEXT, sender TEXT,"
               " subject TEXT, folder TEXT, kind TEXT, reason TEXT, PRIMARY KEY (account, gmail_id))")
    have = {r["name"] for r in db.execute("PRAGMA table_info(decisions)")}
    for col in ("moved_at", "undone_at"):
        if col not in have:                             # a 1.0.0 database
            db.execute(f"ALTER TABLE decisions ADD COLUMN {col} TEXT")
    return db


def load_accounts(path: Path) -> list[dict]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    for a in rows:
        missing = [k for k in ("address", "app_password", "whitelist") if not a.get(k)]
        if missing:
            raise ValueError(f"{a.get('address', 'an account')} in {path} needs: {', '.join(missing)}")
    return rows


def gpu_busy(opener=urllib.request.urlopen) -> bool:
    """Research is working, or held because someone is talking to Piper (asked of the dashboard on this machine).
    No answer: not busy - the dashboard being down is no reason to stop sorting."""
    try:
        with opener(f"http://127.0.0.1:{CONFIG['dashboard']['port']}/api/research/hold", timeout=5) as r:
            s = json.loads(r.read())
    except Exception:
        return False
    return bool(s.get("held") or (s.get("researching") and s.get("phase") in ("explore", "consolidate", None)))


def sort_account(acc: dict, folder: Path, db, llm, cfg: dict, mailbox=Mailbox, busy=gpu_busy) -> dict:
    """One pass over one inbox: how many went where. Errors reading the whitelist or Gmail are raised."""
    whitelist = Whitelist.load(folder / acc["whitelist"])
    out = {"junk": 0, "potential": 0, "inbox": 0, "failed": 0, "moved": 0, "waited": False}
    if not len(whitelist):
        raise ValueError(f"the whitelist {acc['whitelist']} has no address or domain in it")
    me = acc["address"].lower()
    move = bool(cfg.get("move"))
    with db:        # waiting to be moved, but whitelisted since: judge again
        for r in db.execute("SELECT gmail_id, sender FROM decisions WHERE account = ? AND folder != 'inbox'"
                            " AND moved_at IS NULL", (me,)).fetchall():
            if whitelist.match(*sender(r["sender"])) and not _forged(db, me, r["gmail_id"]):
                db.execute("DELETE FROM decisions WHERE account = ? AND gmail_id = ?", (me, r["gmail_id"]))
    known = {r[0] for r in db.execute("SELECT gmail_id FROM decisions WHERE account = ?", (me,))}
    with mailbox(acc["address"], acc["app_password"], write=move) as box:
        for msg in box.unread(cfg["lookback_days"], known, cfg["max_per_run"]):
            if busy():
                out["waited"] = True
                break
            try:
                d = classify(msg, whitelist, llm, cfg["mixed_senders"])
            except LLMError as e:
                out["failed"] += 1
                print(f"[Mail] {e}")
                if out["failed"] >= 3:                  # Ollama is away: the next pass tries again
                    break
                continue
            with db:
                db.execute("INSERT OR REPLACE INTO decisions (account, gmail_id, decided_at, sender, subject, folder,"
                           " kind, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (me, msg["id"], now(), msg["from"], msg["subject"], d["folder"], d["kind"], d["reason"]))
            out[d["folder"]] += 1
        for folder_key in FOLDERS if move else ():
            waiting = [r[0] for r in db.execute("SELECT gmail_id FROM decisions WHERE account = ? AND folder = ? AND"
                                                " moved_at IS NULL", (me, folder_key))]
            moved = box.file(waiting, folder_key, cfg["lookback_days"]) if waiting else []
            with db:
                db.executemany("UPDATE decisions SET moved_at = ? WHERE account = ? AND gmail_id = ?",
                               [(now(), me, g) for g in moved])
            out["moved"] += len(moved)
    return out


def _forged(db, account: str, gmail_id: str) -> bool:
    """It claimed a whitelisted sender that Gmail didn't confirm (classify.py says so in the reason)."""
    r = db.execute("SELECT reason FROM decisions WHERE account = ? AND gmail_id = ?", (account, gmail_id)).fetchone()
    return "not confirmed by Gmail" in (r["reason"] or "")


def undo(accounts: list[dict], db, days: float = 1, mailbox=Mailbox) -> int:
    """Put back in the inbox what was moved in the last `days`, unless it has been taken out of its folder since."""
    since, total = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds"), 0
    for a in accounts:
        me, back = a["address"].lower(), 0
        with mailbox(a["address"], a["app_password"], write=True) as box:
            for key in FOLDERS:
                ids = [r[0] for r in db.execute("SELECT gmail_id FROM decisions WHERE account = ? AND folder = ? AND"
                                                " moved_at >= ? AND undone_at IS NULL", (me, key, since))]
                done = box.put_back(ids, key) if ids else []
                with db:
                    db.executemany("UPDATE decisions SET undone_at = ? WHERE account = ? AND gmail_id = ?",
                                   [(now(), me, g) for g in done])
                back += len(done)
        print(f"[Mail] {a['address']}: {back} put back in the inbox")
        total += back
    return total


def report(db, days: float = 1) -> str:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.execute("SELECT * FROM decisions WHERE decided_at >= ? ORDER BY account, decided_at DESC", (since,)).fetchall()
    if not rows:
        return "Nothing decided in that time."
    lines = []
    for account in sorted({r["account"] for r in rows}):
        mine = [r for r in rows if r["account"] == account]
        lines.append(f"\n=== {account}: {len(mine)} messages ===")
        groups = []
        for key, label in FOLDERS.items():
            these = [r for r in mine if r["folder"] == key]
            groups += [(f"Moved to {label}", [r for r in these if r["moved_at"] and not r["undone_at"]]),
                       (f"Would go to {label} - NOT moved", [r for r in these if not r["moved_at"]]),
                       (f"Moved to {label}, then put back (--undo)", [r for r in these if r["undone_at"]])]
        groups.append(("Left in the inbox", [r for r in mine if r["folder"] == "inbox"]))
        for title, group in groups:
            if not group:
                continue
            lines.append(f"\n{title} ({len(group)})")
            lines += [f"  {r['sender'][:45]:45}  {r['subject'][:60]}\n      {r['kind']}: {r['reason']}" for r in group]
    return "\n".join(lines)


def check(accounts: list[dict], folder: Path, mailbox=Mailbox) -> bool:
    good = True
    for a in accounts:
        try:
            w = Whitelist.load(folder / a["whitelist"])
            print(f"[Mail] {a['address']}: whitelist has {len(w.addresses)} addresses, {len(w.domains)} domains")
            if w.ignored:
                print(f"       skipped (not an address or a domain): {', '.join(w.ignored)}")
            with mailbox(a["address"], a["app_password"]):
                print("       signed in")
            good = good and len(w) > 0
        except (OSError, ValueError, imaplib.IMAP4.error) as e:
            print(f"[Mail] {a['address']}: {type(e).__name__}: {e}")
            good = False
    return good


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Piper's mail sorter")
    ap.add_argument("--check", action="store_true", help="sign in and read the whitelists, judge nothing")
    ap.add_argument("--report", nargs="?", type=float, const=1.0, metavar="DAYS", help="what was decided lately")
    ap.add_argument("--undo", nargs="?", type=float, const=1.0, metavar="DAYS", help="put back what was moved lately")
    ap.add_argument("--redo", action="store_true", help="judge again what hasn't been moved")
    args = ap.parse_args(argv)
    cfg = CONFIG["mail"]
    folder = ROOT_DIR / cfg["folder"]
    with closing(open_db(folder / "mail.db")) as db:
        if args.report is not None:
            print(report(db, args.report))
            return 0
        if args.redo:
            with db:
                print(f"[Mail] Forgot {db.execute('DELETE FROM decisions WHERE moved_at IS NULL').rowcount} decisions")
            return 0
        try:
            accounts = load_accounts(folder / "accounts.yaml")
        except (OSError, ValueError, yaml.YAMLError) as e:
            # (a YAML error can quote the line it is in, and that line can hold the password)
            print(f"[Mail] Can't use accounts.yaml: {type(e).__name__}" + ("" if isinstance(e, yaml.YAMLError) else f": {e}"))
            return 1
        if args.check:
            return 0 if check(accounts, folder) else 1
        if args.undo is not None:
            try:
                undo(accounts, db, args.undo)
            except (OSError, imaplib.IMAP4.error) as e:
                print(f"[Mail] Undo stopped: {type(e).__name__}: {e}")
                return 1
            return 0
        if gpu_busy():
            print("[Mail] Research or a conversation has the model - next time")
            return 0
        with db:
            db.execute("DELETE FROM decisions WHERE decided_at < ?", ((datetime.now(timezone.utc) - timedelta(
                days=max(cfg["keep_days"], cfg["lookback_days"] + 1))).isoformat(timespec="seconds"),))
        chat = CONFIG["llm"]
        llm = OllamaChat(chat["base_url"], chat["model"], temperature=0.0, num_ctx=int(chat["num_ctx"]), think=False,
                         keep_alive=chat["keep_alive"], timeout=120.0, max_tokens=200)
        code = 0
        for a in accounts:
            try:
                r = sort_account(a, folder, db, llm, cfg)
            except (OSError, ValueError, imaplib.IMAP4.error) as e:
                print(f"[Mail] {a['address']}: skipped - {type(e).__name__}: {e}")
                code = 1
                continue
            print(f"[Mail] {a['address']}: judged: junk {r['junk']}, potential {r['potential']}, inbox {r['inbox']}; "
                  + (f"moved {r['moved']}" if cfg.get("move") else "report only, nothing moved")
                  + (f", failed {r['failed']}" if r["failed"] else "") + (" - stopped, the model is needed" if r["waited"] else ""))
        return code


if __name__ == "__main__":
    sys.exit(main())
