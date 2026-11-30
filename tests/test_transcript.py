"""The preview page's running dialog: the ring buffer, the hub routing TRANSCRIPT lines into it,
and the /transcript endpoint.

Version 1.1.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.1.0  2026-11-29  The dialog file: written, read back, trimmed, failures.
    1.0.0  2026-11-29  First version.
"""
import json
import socket
import time
import urllib.request

from piper_head import protocol
from piper_vision.hub import Hub
from piper_vision.preview import Preview
from piper_vision.transcript import Transcript


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ring_buffer_drops_the_oldest():
    t = Transcript(max_lines=3)
    for i in range(5):
        t.add("Steve", f"line {i}")
    got = t.since(0)
    assert [l["text"] for l in got["lines"]] == ["line 2", "line 3", "line 4"]
    assert got["first"] == 3 and got["next"] == 5 and got["max"] == 3
    assert [l["text"] for l in t.since(4)["lines"]] == ["line 4"]


def test_lines_are_cleaned_and_roles_checked():
    t = Transcript()
    assert t.add("Piper", "   ") is None
    line = t.add("Piper", " Hello\n  there ", role="piper")
    assert line["text"] == "Hello there" and line["role"] == "piper"
    assert t.add("", "hi", role="whatever")["who"] == "Someone"
    assert t.since(0)["lines"][-1]["role"] == "person"


def test_hub_puts_transcript_lines_in_the_buffer_not_the_command_queue():
    hub = Hub(free_port())
    hub.start()
    with socket.create_connection(hub.addr) as c:
        c.sendall(protocol.encode({"t": "TRANSCRIPT", "who": "Steve", "role": "person", "text": "Hi Piper"}))
        c.sendall(protocol.encode({"t": "FORGET", "name": "x"}))
        end = time.time() + 2
        while time.time() < end and (not hub.transcript.since(0)["lines"] or hub.commands.empty()):
            time.sleep(0.02)
    assert hub.transcript.since(0)["lines"][0]["text"] == "Hi Piper"
    assert hub.commands.get_nowait()["t"] == "FORGET" and hub.commands.empty()


def test_preview_serves_the_transcript_and_the_page():
    t = Transcript()
    t.add("Steve", "What's on my calendar?")
    t.add("Piper", "Dentist at 3 PM.", role="piper")
    port = free_port()
    srv = Preview(port, t).start()
    try:
        data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/transcript?since=1", timeout=3).read())
        assert [l["text"] for l in data["lines"]] == ["Dentist at 3 PM."]
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3).read()
        assert b"/transcript?since=" in page and b"Dialog" in page
    finally:
        srv.shutdown()


# ---- persistence (1.1.0) ----------------------------------------------------------------------
def test_dialog_is_written_and_read_back(tmp_path):
    path = tmp_path / "log" / "dialog.txt"
    t = Transcript(max_lines=10, path=path)
    t.add("Steve", "Hi Piper", at=1796009000.0)
    t.add("Piper", "Hello | there\nSteve", role="piper", at=1796009005.0)
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith(" | Steve | Hi Piper") and rows[1].endswith(" | Piper | Hello | there Steve")
    again = Transcript(max_lines=10, path=path)
    got = again.since(0)
    assert [(l["who"], l["role"], l["text"]) for l in got["lines"]] == [
        ("Steve", "person", "Hi Piper"), ("Piper", "piper", "Hello | there Steve")]
    assert got["restored_upto"] == 2 and got["lines"][0]["t"] == 1796009000.0
    again.add("Steve", "new one")
    assert again.since(2)["lines"][0]["n"] == 3


def test_file_is_trimmed_and_only_the_last_lines_come_back(tmp_path):
    path = tmp_path / "dialog.txt"
    t = Transcript(max_lines=3, path=path)
    for i in range(10):
        t.add("Steve", f"line {i}")
    assert len(path.read_text().splitlines()) <= 6                    # trimmed at twice max_lines
    again = Transcript(max_lines=3, path=path)
    assert [l["text"] for l in again.since(0)["lines"]] == ["line 7", "line 8", "line 9"]


def test_bad_rows_are_skipped_and_an_unwritable_file_is_not_fatal(tmp_path, capsys):
    path = tmp_path / "dialog.txt"
    path.write_text("garbage\n2026-11-29 22:41:05 | Steve | ok\nnot | a | date\n", encoding="utf-8")
    t = Transcript(max_lines=5, path=path)
    assert [l["text"] for l in t.since(0)["lines"]] == ["ok"]
    blocked = Transcript(max_lines=5, path=tmp_path)                  # a directory: can't be written
    blocked.add("Steve", "still works")
    blocked.add("Steve", "twice")
    assert [l["text"] for l in blocked.since(0)["lines"]] == ["still works", "twice"]
    assert capsys.readouterr().out.count("Can't write") == 1
