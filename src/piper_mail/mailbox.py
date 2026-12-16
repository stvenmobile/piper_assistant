"""
A Gmail inbox over IMAP. Opened read-only unless write=True; messages are fetched with BODY.PEEK, so they stay unread.

    with Mailbox(address, app_password) as box:
        for msg in box.unread(days=3, skip=known_ids, limit=50): ...
    with Mailbox(address, app_password, write=True) as box:
        box.file(ids, "junk")           inbox -> [AI] Junk (the label is made if it isn't there)
        box.put_back(ids, "junk")       [AI] Junk -> inbox

Those two moves are all it can do to mail: FOLDERS is the complete list of places, and there is no delete here.

A message is {"id", "from", "subject", "date", "auth", "bulk", "text"}: `id` is Gmail's own permanent number for it.

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.1.0  2026-12-16  Mailbox(write=True): file() into the two [AI] folders, put_back() to the inbox; nothing else.
    1.0.0  2026-12-16  First version (test case).
"""
from __future__ import annotations

import email
import email.policy
import html
import imaplib
import re

HOST = "imap.gmail.com"
MAX_BYTES = 200_000             # of each message: enough for its text, not its attachments
FOLDERS = {"junk": "[AI] Junk", "potential": "[AI] Potential Junk"}         # Gmail labels
MAX_TEXT = 3000                 # characters the model sees


def plain(markup: str) -> str:
    """HTML to readable text."""
    t = re.sub(r"(?is)<!--.*?-->|<(script|style|head)\b.*?</\1\s*>", " ", markup)
    t = re.sub(r"(?i)<(br|/p|/div|/tr|/h\d|/li)\b[^>]*>", "\n", t)
    return html.unescape(re.sub(r"(?s)<[^>]*>", " ", t))


def _header(m, name: str) -> str:
    try:
        return " ".join(str(m.get(name, "")).split())
    except Exception:                                   # a header too broken to decode
        return ""


def _text(m) -> str:
    found = {}
    for part in m.walk():
        kind = part.get_content_type()
        if kind not in ("text/plain", "text/html") or kind in found or part.get_content_disposition() == "attachment":
            continue
        try:
            found[kind] = (part.get_payload(decode=True) or b"").decode(part.get_content_charset() or "utf-8", "replace")
        except LookupError:                             # an unknown character set
            found[kind] = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
    text = found.get("text/plain", "")
    if len(text.strip()) < 40 and "text/html" in found:
        text = plain(found["text/html"])
    text = re.sub(r"https?://\S+", "[link]", text)
    text = re.sub(r"[\u00ad\u034f\u200b-\u200f\u2060\ufeff]", "", text)         # padding that hides in previews
    return re.sub(r"\s*\n\s*", "\n", re.sub(r"[^\S\n]+", " ", text)).strip()[:MAX_TEXT]


def parse(gmail_id: str, raw: bytes) -> dict:
    m = email.message_from_bytes(raw, policy=email.policy.default)
    try:
        auth = [str(h) for h in m.get_all("Authentication-Results", [])]
    except Exception:
        auth = []
    return {"id": gmail_id, "from": _header(m, "From")[:300], "subject": _header(m, "Subject")[:300],
            "date": _header(m, "Date")[:60], "auth": auth, "text": _text(m),
            "bulk": bool(_header(m, "List-Unsubscribe") or _header(m, "Precedence").lower() in ("bulk", "list"))}


class Mailbox:
    def __init__(self, address: str, password: str, connect=imaplib.IMAP4_SSL, write: bool = False):
        self.write = write
        self.address, self.password, self.connect = address, password.replace(" ", ""), connect

    def __enter__(self):
        self.imap = self.connect(HOST, timeout=60)
        try:
            self.imap.login(self.address, self.password)
            self._ok(self.imap.select("INBOX", readonly=not self.write))
        except BaseException:
            self.imap.shutdown()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.imap.logout()
        except (imaplib.IMAP4.error, OSError):
            pass

    @staticmethod
    def _ok(reply):
        status, data = reply
        if status != "OK":
            raise imaplib.IMAP4.error(f"Gmail said {status}: {data!r}"[:200])
        return data

    def unread(self, days: int = 3, skip=(), limit: int = 50):
        """Unread inbox messages of the last `days`, newest first, without those in `skip`."""
        for uid, gid in [x for x in self.unread_ids(days) if x[1] not in skip][:limit]:
            data = self._ok(self.imap.uid("FETCH", str(uid), f"(BODY.PEEK[]<0.{MAX_BYTES}>)"))
            raw = next((x[1] for x in data if isinstance(x, tuple)), None)
            if raw:                                     # (None: deleted a moment ago)
                yield parse(gid, raw)

    def unread_ids(self, days: int) -> list[tuple[int, str]]:
        """(uid, Gmail id) of the unread inbox messages of the last `days`, newest first."""
        data = self._ok(self.imap.uid("SEARCH", "X-GM-RAW", f'"is:unread newer_than:{int(days)}d"'))
        uids = (data[0] or b"").split()
        if not uids:
            return []
        ids = []
        for i in range(0, len(uids), 200):
            for item in self._ok(self.imap.uid("FETCH", b",".join(uids[i:i + 200]).decode(), "(X-GM-MSGID)")):
                line = item if isinstance(item, bytes) else item[0] if isinstance(item, tuple) else b""
                uid, gid = re.search(rb"UID (\d+)", line), re.search(rb"X-GM-MSGID (\d+)", line)
                if uid and gid:
                    ids.append((int(uid.group(1)), gid.group(1).decode()))
        return sorted(ids, reverse=True)

    # ---- the two moves (write=True) ----------------------------------------------------------------
    def file(self, ids, folder: str, days: int = 3) -> list[str]:
        """Move these unread inbox messages to FOLDERS[folder]; returns the ids that are no longer in the inbox.
        One that has been read or taken away meanwhile is left as it is."""
        label, wanted = FOLDERS[folder], set(ids)
        here = {g: u for u, g in self.unread_ids(days) if g in wanted}
        if not here:
            return []
        if not any(self._ok(self.imap.list('""', f'"{label}"'))):
            self._ok(self.imap.create(f'"{label}"'))
        self._move(here.values(), label)
        # ask the mailbox itself, not Gmail's search, which can lag behind a move
        left = (self._ok(self.imap.uid("SEARCH", "UID", ",".join(map(str, here.values()))))[0] or b"").split()
        return [g for g, u in here.items() if str(u).encode() not in left]

    def put_back(self, ids, folder: str) -> list[str]:
        """Move these from FOLDERS[folder] to the inbox; returns the ids that were still there."""
        label = FOLDERS[folder]
        if not any(self._ok(self.imap.list('""', f'"{label}"'))):
            return []
        self._ok(self.imap.select(f'"{label}"', readonly=not self.write))
        try:
            here = {}
            for g in ids:
                found = (self._ok(self.imap.uid("SEARCH", "X-GM-MSGID", str(int(g))))[0] or b"").split()
                if found:
                    here[g] = int(found[0])
            if here:
                self._move(here.values(), "INBOX")
            return list(here)
        finally:
            self._ok(self.imap.select("INBOX", readonly=not self.write))

    def _move(self, uids, target: str):
        if not self.write or target not in (*FOLDERS.values(), "INBOX"):
            raise PermissionError(f"not allowed to move mail to {target}")
        uids = sorted(uids)
        for i in range(0, len(uids), 100):
            self._ok(self.imap.uid("MOVE", ",".join(map(str, uids[i:i + 100])), f'"{target}"'))
