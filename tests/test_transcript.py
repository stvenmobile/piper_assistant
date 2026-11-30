"""The preview page's running dialog: the ring buffer, the hub routing TRANSCRIPT lines into it,
and the /transcript endpoint.

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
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
