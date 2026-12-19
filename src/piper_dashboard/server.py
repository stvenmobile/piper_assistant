"""
Piper's dashboard: a small read-only web service over her memory (piper_memory). Standard library
only. It opens the database READ-ONLY, so it runs happily beside a research session.

    python3 src/piper_dashboard/server.py                 (start_piper.sh starts it)
    python3 src/piper_dashboard/server.py --db path/to/piper_memory.db --port 8080

Then open http://<jetson>:8080/ on the home network. It binds to dashboard.host (0.0.0.0 = every
interface): keep it on the LAN - never forward the port to the internet (the topics are private).

The Health tab (health.py) shows what piper_health's monitor sends in - live snapshots and finished
reports - and the reports saved on this machine. It works without the memory database.

The People tab and the Orin use the people endpoints: GET /api/people, /api/people/<name>,
/api/people/<name>/context, /api/people/<name>/next_question; POST /api/conversations (a finished visit),
/api/conversations/<id>/summary (what to remember of it),
/api/people/<name>/question (what happened to the one question), /api/people/<name>/forget,
/api/people/facts/<id>/delete, /api/people/questions/<id>/retire. These write to the people tables with
short-lived connections of their own.

Piper herself: GET /api/self (dashboard), /api/self/context (the Orin); POST /api/self/facts/<id>/delete,
/api/self/questions/<id>/retire, /api/self/free_time/pause | resume.

Version 1.6.0 - created before 2026-11 (date not recorded), last modified 2026-12-18
History:
    1.6.0  2026-12-18  POST /api/self/free_time/pause, /resume; the People tab shows her free time.
    1.5.0  2026-12-16  /api/people/<name>/notes, /memories, /memory; the People tab lists the notes.
    1.4.0  2026-12-15  POST /api/conversations/<id>/summary; the People tab shows each visit's summary.
    1.3.0  2026-12-01  Self endpoints (piper_memory/self_store.py).
    1.2.0  2026-12-01  People endpoints (piper_memory/people.py).
    1.1.0  2026-11-25  Health endpoints: GET /api/health, /api/health/report; POST /api/health/live,
                       /api/health/report. POST bodies over 8 MB are refused. First version block.
"""
import argparse
import json
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from piper_brain.config import CONFIG, ROOT_DIR      # noqa: E402
from piper_dashboard import api, health               # noqa: E402
from piper_memory import MemoryStore                  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_POST = 8 * 1024 * 1024


class Dashboard:
    def __init__(self, db_path: Path):
        self.path = db_path
        self.mem = None
        self.lock = threading.Lock()

    def store(self):
        if self.mem is None:
            if not self.path.exists():
                raise FileNotFoundError(f"no memory database at {self.path} yet")
            self.mem = MemoryStore(self.path, None, readonly=True)
        return self.mem

    def handle(self, route: str, qs: dict):
        one = lambda k, d="": qs.get(k, [d])[0]
        if route == "/api/health":                                       # health needs no memory database
            return health.overview()
        if route == "/api/health/report":
            return health.report(one("name"))
        if route == "/api/people":                                       # the people tables: their own connections
            return api.people_list(self.path)
        if route == "/api/self":
            return api.self_detail(self.path)
        if route == "/api/self/context":
            return api.self_context(self.path)
        m = re.fullmatch(r"/api/people/([^/]+)(/context|/next_question|/notes|/memories)?", route)
        if m:
            name = unquote(m.group(1))
            if m.group(2) == "/context":
                return api.person_context(self.path, name, int(CONFIG["people"]["context_facts"]))
            if m.group(2) == "/next_question":
                return api.next_question(self.path, name)
            if m.group(2) == "/notes":
                return api.person_notes(self.path, name, one("q"), one("all") == "1")
            if m.group(2) == "/memories":
                return api.memories(self.path, name, one("q"))
            return api.person_detail(self.path, name) or {"error": "unknown person"}
        with self.lock:
            mem = self.store()
            if route == "/api/status":
                return api.status(mem)
            if route == "/api/research/hold":
                return api.research_hold(mem)
            if route == "/api/events":
                return api.events(mem, since=int(one("since", "0") or 0))
            if route == "/api/topics":
                return api.topics(mem)
            if route == "/api/sessions":
                return api.sessions(mem)
            if route == "/api/notable":
                return api.notable(mem, kind=one("kind"), show=one("show", "open"))
            if route == "/api/graph":
                return api.graph(mem, topic=int(one("topic", "0") or 0) or None, limit=min(300, int(one("limit", "120"))),
                                 vague=one("vague") == "1")
            if route == "/api/concept":
                return api.concept(mem, int(one("id", "0")))
            if route == "/api/slots":
                return api.slots(mem)
            if route == "/api/proposals":
                return api.proposals(mem)
            if route == "/api/topic_impact":
                return api.topic_impact(mem, int(one("id", "0")))
            if route == "/api/insights":
                return api.insights(mem, status=one("status", "live"), topic=int(one("topic", "0") or 0) or None)
            if route == "/api/insight":
                return api.insight(mem, int(one("id", "0")))
            if route == "/api/reports":
                return api.reports(mem, kind=one("kind"))
            if route == "/api/report":
                return api.report(mem, int(one("id", "0")))
            if route == "/api/findings":
                return api.findings(mem, topic=int(one("topic", "0") or 0) or None, stance=one("stance"),
                                    relevance=one("relevance"), source=one("source"), q=one("q").strip(),
                                    kind=one("kind", "claims"), judged=one("judged"),
                                    limit=min(200, int(one("limit", "50"))), offset=int(one("offset", "0")))
        return None

    def post(self, route: str, body: dict | None = None):
        body = body or {}
        if route == "/api/health/live":                                  # from a running health monitor
            return health.receive_live(body)
        if route == "/api/health/report":
            return health.receive_report(body)
        if route == "/api/research/hold":                                # body: {"seconds": 300} - from the Orin
            return api.research_hold_request(self.path, float(body.get("seconds", 300)))
        if route == "/api/research/release":
            return api.research_hold_request(self.path, release=True)
        if route == "/api/conversations":                                # a finished visit, from the Orin
            return api.add_conversation(self.path, body)
        m = re.fullmatch(r"/api/conversations/(\d+)/summary", route)
        if m:
            return api.add_visit_summary(self.path, int(m.group(1)), body)
        if route in ("/api/self/free_time/pause", "/api/self/free_time/resume"):
            return {"ok": api.pause_free_time(self.path, route.endswith("/pause"))}
        m = re.fullmatch(r"/api/self/facts/(\d+)/delete", route)
        if m:
            return {"ok": api.delete_self_fact(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/self/questions/(\d+)/retire", route)
        if m:
            return {"ok": api.retire_self_question(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/people/facts/(\d+)/delete", route)
        if m:
            return {"ok": api.delete_person_fact(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/people/questions/(\d+)/retire", route)
        if m:
            return {"ok": api.retire_person_question(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/people/([^/]+)/(question|forget|notes|memory)", route)
        if m:
            name = unquote(m.group(1))
            if m.group(2) == "question":                                 # body: {"id", "outcome", "answer", "at"}
                return {"ok": api.record_question(self.path, name, body)}
            if m.group(2) == "notes":                                    # body: {"text", "said", "at"}
                return api.add_note(self.path, name, body)
            if m.group(2) == "memory":                                   # body: {"key": "n12" | "f3", "text" ("" = delete)}
                return api.change_memory(self.path, name, body)
            return api.forget_person(self.path, name)
        m = re.fullmatch(r"/api/notable/(\d+)/reviewed", route)
        if m:
            return {"ok": api.mark_reviewed(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/topics/(\d+)/mastery", route)          # body: {"confirm": bool, "guidance": "..."}
        if m:
            tid = int(m.group(1))
            if body.get("confirm"):
                return {"ok": api.request(self.path, "mastery_confirm", topic_id=tid)}
            return {"ok": api.request(self.path, "mastery_decline", topic_id=tid, guidance=str(body.get("guidance", ""))[:1000])}
        m = re.fullmatch(r"/api/topics/(\d+)/reopen", route)
        if m:
            return {"ok": api.request(self.path, "topic_reopen", topic_id=int(m.group(1)))}
        if route == "/api/topics/add":                                   # body: {"name", "thesis", "questions": [...]}
            name = " ".join(str(body.get("name", "")).split())[:120]
            if not name:
                return {"ok": False}
            qs = [str(q)[:300] for q in body.get("questions") or [] if str(q).strip()][:10]
            return {"ok": api.request(self.path, "topic_add", name=name, thesis=str(body.get("thesis", ""))[:600],
                                      questions=qs)}
        m = re.fullmatch(r"/api/proposals/(\d+)/(accept|dismiss)", route)
        if m:
            if m.group(2) == "accept":
                return {"ok": api.request(self.path, "proposal_accept", proposal=int(m.group(1)))}
            return {"ok": api.mark_reviewed(self.path, int(m.group(1)))}
        m = re.fullmatch(r"/api/topics/(\d+)/(delete|cancel_delete)", route)
        if m:
            return {"ok": api.request_delete(self.path, int(m.group(1)), cancel=m.group(2) == "cancel_delete")}
        return None


def make_handler(dash: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                   # quiet: no line per request
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/api/"):
                try:
                    data = dash.handle(u.path, parse_qs(u.query))
                except FileNotFoundError as e:
                    return self._send(503, json.dumps({"error": str(e)}).encode(), "application/json")
                except Exception as e:
                    traceback.print_exc()
                    return self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
                if data is None:
                    return self._send(404, b'{"error": "unknown endpoint"}', "application/json")
                return self._send(200, json.dumps(data, default=str).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_POST:
                    return self._send(413, b'{"error": "too large"}', "application/json")
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                data = dash.post(urlparse(self.path).path, body if isinstance(body, dict) else {})
            except Exception as e:
                traceback.print_exc()
                return self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
            if data is None:
                return self._send(404, b'{"error": "unknown endpoint"}', "application/json")
            return self._send(200, json.dumps(data).encode(), "application/json")

    return Handler


def main():
    cfg = CONFIG["dashboard"]
    ap = argparse.ArgumentParser(description="Piper's dashboard")
    ap.add_argument("--db", help="memory database (default: memory.path)")
    ap.add_argument("--host", default=cfg["host"])
    ap.add_argument("--port", type=int, default=cfg["port"])
    args = ap.parse_args()
    db = Path(args.db) if args.db else ROOT_DIR / CONFIG["memory"]["path"]
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Dashboard(db)))
    print(f"[Dashboard] http://{args.host}:{args.port}/  (memory {db}, read-only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
