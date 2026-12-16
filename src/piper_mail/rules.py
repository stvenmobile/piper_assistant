"""
Who a message is really from, and whether that sender is on the whitelist.

A whitelist is a CSV: the old AI_Triage_Rules sheet exported as it is (RuleType, RuleValue, Reason, TargetFolder), or
one address or domain per line. An entry is an exact address (anna@example.com) or a domain (example.com, which
covers mail.example.com too, but not example.com.evil.net). Anything else - the old sheet also matched words in
the subject - can't prove who sent a message, so it is skipped and listed in `ignored`.

A whitelisted sender counts only if Gmail confirmed it: `genuine()` reads the Authentication-Results header Gmail adds.

Version 1.0.0 - created 2026-12-16, last modified 2026-12-16
History:
    1.0.0  2026-12-16  First version (test case).
"""
from __future__ import annotations

import csv
import re
from email.utils import parseaddr
from pathlib import Path

_DOMAIN = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$")
_ADDRESS = re.compile(r"^[^@\s,;<>\"]+@(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$")


def sender(from_header: str) -> tuple[str, str]:
    """(address, domain), lower case; ("", "") if the header has no usable address."""
    addr = parseaddr(str(from_header or ""))[1].strip().lower()
    return (addr, addr.rsplit("@", 1)[1]) if _ADDRESS.match(addr) else ("", "")


def in_domain(domain: str, parent: str) -> bool:
    return bool(domain) and (domain == parent or domain.endswith("." + parent))


class Whitelist:
    def __init__(self, values=()):
        self.addresses, self.domains, self.ignored = set(), set(), []
        for v in values:
            v = str(v or "").strip().lower()
            bare = v[1:] if v.startswith("@") else v
            if _ADDRESS.match(v):
                self.addresses.add(v)
            elif _DOMAIN.match(bare):
                self.domains.add(bare)
            elif v:
                self.ignored.append(v)

    @classmethod
    def load(cls, path: str | Path) -> "Whitelist":
        """Raises OSError if the file can't be read: the caller must not go on as if nobody were on it."""
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = [[c.strip() for c in r] for r in csv.reader(f) if any(c.strip() for c in r)]
        if rows and "rulevalue" in [c.lower() for c in rows[0]]:
            head = [c.lower() for c in rows[0]]
            kind, value = (head.index("ruletype") if "ruletype" in head else None), head.index("rulevalue")
            return cls(r[value] for r in rows[1:] if len(r) > value and
                       (kind is None or r[kind].lower().startswith("allowlist")))
        if rows and len(rows[0]) > 1 and any(r[0].lower().startswith("allowlist") for r in rows):     # no heading row
            return cls(r[1] for r in rows if len(r) > 1 and r[0].lower().startswith("allowlist"))
        return cls(r[0] for r in rows if not r[0].startswith("#"))

    def __len__(self):
        return len(self.addresses) + len(self.domains)

    def match(self, addr: str, domain: str) -> str | None:
        """The entry that covers this sender, or None."""
        if addr in self.addresses:
            return addr
        return next((d for d in sorted(self.domains) if in_domain(domain, d)), None)


def genuine(auth_results, domain: str) -> bool:
    """Did Gmail confirm that the message comes from `domain`? `auth_results`: the message's Authentication-Results
    headers, top first. Only the first one by mx.google.com counts - a sender can put others below it."""
    for h in auth_results or []:
        h = " ".join(str(h).split()).lower()
        if not h.startswith("mx.google.com"):
            continue
        if re.search(r"\bdmarc=pass\b", h):
            return True
        return any(in_domain(domain, d) or in_domain(d, domain)
                   for d in re.findall(r"\bdkim=pass\b[^;]*?\bheader\.[id]=@?([a-z0-9.-]+)", h))
    return False
