"""
Piper's mail sorter, REPORT ONLY: it reads unread inbox mail, decides where each message would go, and writes that
down. It can't move, delete or mark anything (piper_mail/mailbox.py opens the inbox read-only).

    python3 src/piper_mail/service.py                   one pass over every account (the systemd timer runs this)
    python3 src/piper_mail/service.py --check           sign in, read the whitelists, judge nothing
    python3 src/piper_mail/service.py --report [DAYS]   what it decided in the last DAYS (default 1)
    python3 src/piper_mail/service.py --redo            forget the decisions, so the next pass judges them again

Runs on piper-mind; the model is Piper's chat model on QUANTUM, so no mail leaves the house. A pass waits while research
is working or held for a conversation, and looks again before every message. If anything goes wrong - the
whitelist can't be read, Ollama is away - the message is left alone and tried again on the next pass.

Accounts: data/mail/accounts.yaml (git-ignored, like all of data/; keep it readable by you only):
    - address: someone@gmail.com
      app_password: "abcd efgh ijkl mnop"
      whitelist: whitelist-someone.csv          # beside this file (piper_mail/rules.py)
Decisions: data/mail/mail.db - sender, subject and reason, never the text; kept mail.keep_days.

Version 1.0.0 - created 2026-12-16, last modified 2026-12-16
History:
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
from piper_mail.mailbox import Mailbox                         # noqa: E402
from piper_mail.rules import Whitelist                         # noqa: E402
from piper_research.llm import LLMError, OllamaChat            # noqa: E402

FOLDERS = {"junk": "[AI] Junk", "potential": "[AI] Potential Junk", "inbox": "Stays in the inbox"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS decisions (account TEXT, gmail_id TEXT, decided_at TEXT, sender TEXT,"
               " subject TEXT, folder TEXT, kind TEXT, reason TEXT, PRIMARY KEY (account, gmail_id))")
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
    out = {"junk": 0, "potential": 0, "inbox": 0, "failed": 0, "waited": False}
    if not len(whitelist):
        raise ValueError(f"the whitelist {acc['whitelist']} has no address or domain in it")
    me = acc["address"].lower()
    known = {r[0] for r in db.execute("SELECT gmail_id FROM decisions WHERE account = ?", (me,))}
    with mailbox(acc["address"], acc["app_password"]) as box:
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
                db.execute("INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (me, msg["id"], now(), msg["from"], msg["subject"], d["folder"], d["kind"], d["reason"]))
            out[d["folder"]] += 1
    return out


def report(db, days: float = 1) -> str:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.execute("SELECT * FROM decisions WHERE decided_at >= ? ORDER BY account, decided_at DESC", (since,)).fetchall()
    if not rows:
        return "Nothing decided in that time."
    lines = ["REPORT ONLY - nothing was moved."]
    for account in sorted({r["account"] for r in rows}):
        mine = [r for r in rows if r["account"] == account]
        lines.append(f"\n=== {account}: {len(mine)} messages ===")
        for key, title in FOLDERS.items():
            group = [r for r in mine if r["folder"] == key]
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
    ap = argparse.ArgumentParser(description="Piper's mail sorter (report only)")
    ap.add_argument("--check", action="store_true", help="sign in and read the whitelists, judge nothing")
    ap.add_argument("--report", nargs="?", type=float, const=1.0, metavar="DAYS", help="what was decided lately")
    ap.add_argument("--redo", action="store_true", help="forget the decisions, so messages are judged again")
    args = ap.parse_args(argv)
    cfg = CONFIG["mail"]
    folder = ROOT_DIR / cfg["folder"]
    with closing(open_db(folder / "mail.db")) as db:
        if args.report is not None:
            print(report(db, args.report))
            return 0
        if args.redo:
            with db:
                print(f"[Mail] Forgot {db.execute('DELETE FROM decisions').rowcount} decisions")
            return 0
        try:
            accounts = load_accounts(folder / "accounts.yaml")
        except (OSError, ValueError, yaml.YAMLError) as e:
            # (a YAML error can quote the line it is in, and that line can hold the password)
            print(f"[Mail] Can't use accounts.yaml: {type(e).__name__}" + ("" if isinstance(e, yaml.YAMLError) else f": {e}"))
            return 1
        if args.check:
            return 0 if check(accounts, folder) else 1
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
            print(f"[Mail] {a['address']}: would be junk {r['junk']}, potential {r['potential']}, inbox {r['inbox']}"
                  + (f", failed {r['failed']}" if r["failed"] else "") + (" - stopped, the model is needed" if r["waited"] else ""))
        return code


if __name__ == "__main__":
    sys.exit(main())
