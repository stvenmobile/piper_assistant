"""
The mail sorter (piper_mail): the whitelist, the folders, read-only IMAP, and leaving mail alone when things fail.

Version 1.1.0 - created 2026-12-16, last modified 2026-12-16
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
    """Gmail's side: folders of {uid: raw}. Refuses anything but reading and the moves we allow."""
    folders, seen, log = {}, set(), []

    def __init__(self, host, timeout=None):
        self.cur, self.readonly = None, True

    def login(self, user, password):
        assert " " not in password
        if password == "wrong":
            raise imaplib.IMAP4.error("bad credentials")

    def select(self, name, readonly=False):
        self.cur, self.readonly = name.strip('"'), readonly
        return ("OK", [b"1"]) if self.cur in self.folders else ("NO", [b"no such folder"])

    def list(self, ref, name):
        return "OK", [b"x" if name.strip('"') in self.folders else None]

    def create(self, name):
        assert not self.readonly
        self.folders[name.strip('"')] = {}
        return "OK", [b""]

    def shutdown(self):
        pass

    logout = shutdown

    def uid(self, command, *args):
        box = self.folders[self.cur]
        if command == "SEARCH" and args[0] == "X-GM-MSGID":
            return "OK", [b" ".join(str(u).encode() for u in box if f"{u}000" == args[1])]
        if command == "SEARCH" and args[0] == "UID":
            return "OK", [b" ".join(str(u).encode() for u in box if str(u) in args[1].split(","))]
        if command == "SEARCH":
            assert "is:unread" in args[1]
            return "OK", [b" ".join(str(u).encode() for u in box if u not in self.seen)]
        if command == "MOVE":
            assert not self.readonly
            target = args[1].strip('"')
            assert target in ("INBOX", "[AI] Junk", "[AI] Potential Junk")
            for u in map(int, args[0].split(",")):
                self.folders[target][u] = box.pop(u)
            self.log.append(target)
            return "OK", [b""]
        assert command == "FETCH"
        if "MSGID" in args[1]:
            return "OK", [f"{u} (X-GM-MSGID {u}000 UID {u})".encode() for u in box if str(u) in args[0].split(",")]
        assert "PEEK" in args[1]
        return "OK", [(b"x", box[int(args[0])]), b")"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "w.csv").write_text("bank.com\n")
    monkeypatch.setattr(FakeIMAP, "folders", {"INBOX": {
        1: raw(), 2: raw("Bank <a@bank.com>", "Statement", auth=PASS), 3: raw(subject="More")}})
    monkeypatch.setattr(FakeIMAP, "seen", set())
    monkeypatch.setattr(FakeIMAP, "log", [])
    acc = {"address": "Me@gmail.com", "app_password": "ab cd", "whitelist": "w.csv"}
    db = service.open_db(tmp_path / "mail.db")
    yield tmp_path, acc, db, lambda a, p, write=False: Mailbox(a, p, FakeIMAP, write)
    db.close()


def test_a_pass_reports_and_doesnt_repeat_itself(setup):
    folder, acc, db, box = setup
    llm = LLM()
    r = service.sort_account(acc, folder, db, llm, CFG, box, lambda: False)
    assert (r["junk"], r["inbox"]) == (2, 1)
    text = service.report(db)
    assert "Would go to [AI] Junk - NOT moved (2)" in text and "Statement" in text and FakeIMAP.log == [] and "Buy now" not in text
    assert service.sort_account(acc, folder, db, llm, CFG, box, lambda: False)["junk"] == 0 and len(llm.asked) == 2


MOVE = {**CFG, "move": True}


def where(name):
    return sorted(FakeIMAP.folders.get(name, {}))


def test_junk_is_filed_once_and_undone(setup):
    folder, acc, db, box = setup
    run = lambda cfg=MOVE, llm=None: service.sort_account(acc, folder, db, llm or LLM(), cfg, box, lambda: False)
    assert run(CFG)["junk"] == 2 and where("INBOX") == [1, 2, 3]                  # first a report ...
    FakeIMAP.seen.add(3)                                                        # ... then 3 is read: it is left alone
    assert run()["moved"] == 1 and where("[AI] Junk") == [1] and where("INBOX") == [2, 3]
    assert "Moved to [AI] Junk (1)" in service.report(db)
    FakeIMAP.folders["INBOX"][1] = FakeIMAP.folders["[AI] Junk"].pop(1)          # the person puts it back: it stays
    assert run()["moved"] == 0 and where("INBOX") == [1, 2, 3]
    FakeIMAP.seen.clear()
    assert run()["moved"] == 1 and where("[AI] Junk") == [3]
    assert service.undo([acc], db, 1, box) == 1 and where("INBOX") == [1, 2, 3]
    assert run()["moved"] == 0 and "put back (--undo)" in service.report(db)
    assert set(FakeIMAP.log) <= {"INBOX", "[AI] Junk"}


def test_potential_junk_has_its_own_folder_and_a_late_whitelist_entry_saves_mail(setup):
    folder, acc, db, box = setup
    service.sort_account(acc, folder, db, LLM("newsletter"), CFG, box, lambda: False)
    (folder / "w.csv").write_text("bank.com\nshop.com\n")                        # whitelisted before it was moved
    FakeIMAP.folders["INBOX"] = {1: raw(auth="mx.google.com; dkim=pass header.i=@shop.com"), 4: raw("News <n@x.org>")}
    r = service.sort_account(acc, folder, db, LLM("newsletter"), MOVE, box, lambda: False)
    assert r["moved"] == 1 and where("INBOX") == [1] and where("[AI] Potential Junk") == [4]


def test_the_mailbox_moves_nowhere_else(setup):
    _, acc, _, box = setup
    with box(acc["address"], "x", write=True) as b:
        with pytest.raises(PermissionError):
            b._move([1], "[Gmail]/Trash")
        with pytest.raises(KeyError):
            b.file(["1000"], "trash")
    with box(acc["address"], "x") as b, pytest.raises((PermissionError, AssertionError)):
        b._move([1], "[AI] Junk")


def test_a_database_from_the_report_only_version_is_upgraded(tmp_path):
    import sqlite3
    con = sqlite3.connect(tmp_path / "m.db")
    con.execute("CREATE TABLE decisions (account TEXT, gmail_id TEXT, decided_at TEXT, sender TEXT, subject TEXT,"
                " folder TEXT, kind TEXT, reason TEXT, PRIMARY KEY (account, gmail_id))")
    con.close()
    db = service.open_db(tmp_path / "m.db")
    assert db.execute("SELECT moved_at, undone_at FROM decisions").fetchall() == []
    db.close()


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
