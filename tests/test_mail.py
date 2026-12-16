"""
The mail sorter (piper_mail): the whitelist, the folders, read-only IMAP, and leaving mail alone when things fail.

Version 1.0.0 - created 2026-12-16, last modified 2026-12-16
"""
import imaplib
import io
import json

import pytest

from piper_mail import service
from piper_mail.classify import classify, decide
from piper_mail.mailbox import Mailbox, parse
from piper_mail.rules import Whitelist, genuine, sender
from piper_research.llm import LLMError

PASS = "mx.google.com; dkim=pass header.i=@bank.com header.s=x; spf=pass; dmarc=pass (p=REJECT) header.from=bank.com"
CFG = {"lookback_days": 3, "max_per_run": 50, "mixed_senders": ["amazon.com"]}


def raw(frm="Shop <deals@shop.com>", subject="50% off", body="Buy now", auth="", extra=""):
    return (f"{'Authentication-Results: ' + auth + chr(13) + chr(10) if auth else ''}From: {frm}\r\nSubject: {subject}\r\n"
            f"{extra}Content-Type: text/plain; charset=utf-8\r\n\r\n{body}\r\n").encode()


class LLM:
    def __init__(self, kind="advertisement", certain=True):
        self.reply, self.asked = {"kind": kind, "certain": certain, "reason": "a sale"}, []

    def json(self, system, user, schema, **kw):
        self.asked.append(user)
        if self.reply["kind"] is None:
            raise LLMError("away")
        return self.reply


# ---- the whitelist -------------------------------------------------------------------------------------
def test_the_old_sheet_and_a_plain_list_both_load(tmp_path):
    f = tmp_path / "w.csv"
    f.write_text("\ufeffRuleType,RuleValue,Reason,TargetFolder\nAllowlist-AI,Bank.com,money,\nAllowlist-AI,anna@x.org,,Friends\n"
                 "Junk-AI,spam.com,,\nAllowlist-AI,your invoice,,\n", encoding="utf-8")
    w = Whitelist.load(f)
    assert w.domains == {"bank.com"} and w.addresses == {"anna@x.org"} and w.ignored == ["your invoice"]
    f.write_text("Allowlist-AI,bank.com,x,y\n")                                # exported without its heading
    assert Whitelist.load(f).domains == {"bank.com"}
    f.write_text("# mine\n@bank.com\nanna@x.org\n")
    assert len(Whitelist.load(f)) == 2
    with pytest.raises(OSError):
        Whitelist.load(tmp_path / "none.csv")


@pytest.mark.parametrize("frm, hit", [
    ("Bank <alerts@bank.com>", True), ("a@mail.bank.com", True), ("a@bank.com.evil.net", False), ("a@notbank.com", False),
    ('"alerts@bank.com" <x@evil.net>', False), ("Anna <ANNA@x.org>", True), ("bob@x.org", False), ("", False)])
def test_matching_is_exact(frm, hit):
    assert bool(Whitelist(["bank.com", "anna@x.org"]).match(*sender(frm))) is hit


@pytest.mark.parametrize("headers, ok", [
    ([PASS], True), ([], False), (["evil.net; dmarc=pass"], False),
    (["mx.google.com; dkim=pass header.i=@bank.com; spf=none"], True),
    (["mx.google.com; dkim=pass header.i=@sendgrid.net; spf=pass"], False),
    (["mx.google.com; dkim=fail header.i=@bank.com; dmarc=fail", PASS], False)])              # a forged one below Gmail's
def test_genuine(headers, ok):
    assert genuine(headers, "bank.com") is ok


# ---- the decision --------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind, certain, bulk, mixed, folder", [
    ("advertisement", True, True, False, "junk"), ("political_fundraising", True, True, False, "junk"),
    ("advertisement", False, True, False, "potential"), ("advertisement", True, True, True, "potential"),
    ("transaction", False, True, True, "inbox"), ("personal", False, False, False, "inbox"),
    ("newsletter", True, True, False, "potential"), ("other", True, True, False, "potential"),
    ("other", False, False, False, "inbox")])
def test_folders(kind, certain, bulk, mixed, folder):
    assert decide(kind, certain, bulk, mixed) == folder


def test_whitelisted_mail_skips_the_model_unless_it_is_forged():
    w, llm = Whitelist(["bank.com"]), LLM()
    assert classify(parse("1", raw("Bank <a@bank.com>", auth=PASS)), w, llm)["folder"] == "inbox" and not llm.asked
    d = classify(parse("2", raw("Bank <a@bank.com>", auth="mx.google.com; dmarc=fail")), w, llm)
    assert d["folder"] == "junk" and "not confirmed" in d["reason"]


def test_amazon_is_never_junk():
    m = parse("1", raw("Amazon <store-news@amazon.com>"))
    assert classify(m, Whitelist(["x.org"]), LLM(), ["amazon.com"])["folder"] == "potential"
    assert classify(m, Whitelist(["x.org"]), LLM("transaction"), ["amazon.com"])["folder"] == "inbox"


# ---- reading -------------------------------------------------------------------------------------------
def test_parse_html_links_encodings_and_bulk():
    m = parse("9", b"From: =?utf-8?q?Caf=C3=A9?= <a@b.com>\r\nSubject: =?utf-8?b?SGk=?=\r\nList-Unsubscribe: <x>\r\n"
                   b"Content-Type: text/html; charset=nonsense\r\n\r\n<style>p{}</style><p>Big &amp; bold</p>"
                   b"<a href='https://t.co/x'>https://t.co/x</a>")
    assert m["subject"] == "Hi" and "Caf\u00e9" in m["from"] and m["bulk"]
    assert m["text"] == "Big & bold\n[link]"
    assert parse("0", b"\xff\xfe garbage")["text"] is not None


class FakeIMAP:
    """Refuses anything that could change the mailbox."""
    box = {}

    def __init__(self, host, timeout=None):
        self.log = []

    def login(self, user, password):
        assert " " not in password
        if password == "wrong":
            raise imaplib.IMAP4.error("bad credentials")

    def select(self, name, readonly=False):
        assert readonly
        return "OK", [b"1"]

    def shutdown(self):
        pass

    logout = shutdown

    def uid(self, command, *args):
        assert command in ("SEARCH", "FETCH")
        if command == "SEARCH":
            return "OK", [b" ".join(str(u).encode() for u in self.box)]
        if "MSGID" in args[1]:
            return "OK", [f"{u} (X-GM-MSGID {u}000 UID {u})".encode() for u in self.box]
        assert "PEEK" in args[1]
        return "OK", [(b"x", self.box[int(args[0])]), b")"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "w.csv").write_text("bank.com\n")
    monkeypatch.setattr(FakeIMAP, "box", {1: raw(), 2: raw("Bank <a@bank.com>", "Statement", auth=PASS), 3: raw(subject="More")})
    acc = {"address": "Me@gmail.com", "app_password": "ab cd", "whitelist": "w.csv"}
    db = service.open_db(tmp_path / "mail.db")
    yield tmp_path, acc, db, lambda a, p: Mailbox(a, p, FakeIMAP)
    db.close()


def test_a_pass_reports_and_doesnt_repeat_itself(setup):
    folder, acc, db, box = setup
    llm = LLM()
    r = service.sort_account(acc, folder, db, llm, CFG, box, lambda: False)
    assert (r["junk"], r["inbox"]) == (2, 1)
    text = service.report(db)
    assert "[AI] Junk (2)" in text and "Statement" in text and "nothing was moved" in text and "Buy now" not in text
    assert service.sort_account(acc, folder, db, llm, CFG, box, lambda: False)["junk"] == 0 and len(llm.asked) == 2


def test_failures_leave_mail_for_the_next_pass(setup):
    folder, acc, db, box = setup
    count = lambda: db.execute("SELECT COUNT(*) FROM decisions WHERE kind != 'whitelist'").fetchone()[0]
    assert service.sort_account(acc, folder, db, LLM(None), CFG, box, lambda: False)["failed"] == 2 and count() == 0
    assert service.sort_account(acc, folder, db, LLM(), CFG, box, lambda: True)["waited"] and count() == 0
    (folder / "w.csv").write_text("")
    with pytest.raises(ValueError):                                            # never: "nobody is on the whitelist"
        service.sort_account(acc, folder, db, LLM(), CFG, box, lambda: False)
    (folder / "w.csv").unlink()
    with pytest.raises(OSError):
        service.sort_account(acc, folder, db, LLM(), CFG, box, lambda: False)


def test_check_and_accounts(setup, capsys):
    folder, acc, db, box = setup
    assert service.check([acc], folder, box)
    assert not service.check([{**acc, "app_password": "wrong"}], folder, box)
    assert "wrong" not in capsys.readouterr().out
    f = folder / "accounts.yaml"
    f.write_text("- address: a@gmail.com\n  whitelist: w.csv\n")
    with pytest.raises(ValueError, match="app_password"):
        service.load_accounts(f)


@pytest.mark.parametrize("state, busy", [
    ({"held": True, "researching": False}, True), ({"held": False, "researching": True, "phase": "explore"}, True),
    ({"held": False, "researching": True, "phase": "pause"}, False), ({"held": False, "researching": False, "phase": None}, False)])
def test_gpu_busy(state, busy):
    assert service.gpu_busy(lambda url, timeout: io.BytesIO(json.dumps(state).encode())) is busy


def test_no_dashboard_is_not_busy():
    def away(url, timeout):
        raise OSError
    assert service.gpu_busy(away) is False
