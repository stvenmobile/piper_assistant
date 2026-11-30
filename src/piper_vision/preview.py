"""
A live preview of what Piper sees: http://<jetson>:<port>/ shows the camera with the detected
faces, the attended target and the frame rate, and beside it the running dialog - what Piper
heard and what she said (piper_vision.transcript, sent by the assistant through the hub).
For tuning and debugging - it serves whatever JPEG the vision loop last handed it.

    /                     the page (camera + dialog; stacked on a narrow screen)
    /stream               the camera, MJPEG
    /transcript?since=N   dialog lines numbered above N, as JSON

Version 1.2.0 - created before 2026-11-24 (see git history), last modified 2026-11-29
History:
    1.2.0  2026-11-29  A divider after the lines remembered from before the last restart.
    1.1.0  2026-11-29  Dialog panel and /transcript.
    1.0.0  -           earlier work, unversioned (git history)
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PAGE = b"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Piper vision</title>
<style>
  body{margin:0;background:#111;color:#ccc;font-family:system-ui,sans-serif}
  #wrap{display:flex;gap:12px;padding:12px;height:100vh;box-sizing:border-box}
  #cam{flex:3;min-width:0;display:flex;flex-direction:column;justify-content:center}
  #cam img{width:100%;display:block;border-radius:6px}
  #side{flex:2;min-width:260px;display:flex;flex-direction:column;background:#1a1a1a;border-radius:6px;min-height:0}
  #side h2{font-size:14px;font-weight:600;margin:0;padding:10px 12px;border-bottom:1px solid #2a2a2a;color:#999}
  #log{flex:1;overflow-y:auto;padding:8px 12px;font-size:15px;line-height:1.4}
  .l{margin:0 0 8px}
  .m{font-size:11px;color:#777}
  .who{font-weight:600}
  .piper .who{color:#5fd3c6} .person .who{color:#e8e8e8}
  .piper .x{color:#bfeee9}
  .gap{color:#777;font-size:12px;text-align:center;margin:6px 0 10px}
  .restart{color:#777;font-size:12px;text-align:center;margin:10px 0;border-top:1px solid #2a2a2a;padding-top:6px}
  .empty{color:#666;font-style:italic}
  @media (max-width:800px){#wrap{flex-direction:column;height:auto}#side{height:60vh}}
</style>
<div id=wrap>
  <div id=cam><img src="/stream" alt="camera"><p style="text-align:center;margin:6px 0 0">Piper vision - live</p></div>
  <div id=side><h2>Dialog <span id=cap></span></h2><div id=log><p class=empty id=none>Nothing said yet.</p></div></div>
</div>
<script>
let next=0, max=500;
const log=document.getElementById('log');
function hm(t){return new Date(t*1000).toLocaleTimeString([], {hour:'numeric',minute:'2-digit'});}
function add(l){
  const p=document.createElement('p'); p.className='l '+l.role;
  const m=document.createElement('div'); m.className='m';
  const w=document.createElement('span'); w.className='who'; w.textContent=l.who;
  m.appendChild(w); m.appendChild(document.createTextNode('  '+hm(l.t)));
  const x=document.createElement('div'); x.className='x'; x.textContent=l.text;
  p.appendChild(m); p.appendChild(x); log.appendChild(p);
}
async function poll(){
  try{
    const j=await (await fetch('/transcript?since='+next)).json();
    max=j.max; document.getElementById('cap').textContent='(last '+max+' lines)';
    if(j.next<next){ log.innerHTML=''; next=0; setTimeout(poll,0); return; }   // vision restarted
    if(j.lines.length){
      const none=document.getElementById('none'); if(none) none.remove();
      const atEnd=log.scrollHeight-log.scrollTop-log.clientHeight<40;
      if(next>0 && j.first>next+1){ const g=document.createElement('p'); g.className='gap'; g.textContent='(older lines dropped)'; log.appendChild(g); }
      j.lines.forEach(l=>{ add(l); if(l.n===j.restored_upto){ const d=document.createElement('p'); d.className='restart'; d.textContent='Piper restarted - the lines above are from before'; log.appendChild(d);} });
      while(log.querySelectorAll('.l').length>max) log.removeChild(log.firstChild);
      next=j.next; if(atEnd) log.scrollTop=log.scrollHeight;
    }
  }catch(e){}
  setTimeout(poll,1000);
}
poll();
</script>"""


class Preview:
    def __init__(self, port: int, transcript=None):
        self.port = port
        self.transcript = transcript       # piper_vision.transcript.Transcript (None: no dialog)
        self.jpeg = None
        self.viewers = 0                   # open /stream connections - no point encoding without one
        self.cond = threading.Condition()

    def publish(self, jpeg: bytes):
        with self.cond:
            self.jpeg = jpeg
            self.cond.notify_all()

    def start(self):
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    preview.viewers += 1
                    try:
                        while True:
                            with preview.cond:
                                preview.cond.wait(timeout=2)
                                jpeg = preview.jpeg
                            if jpeg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                            time.sleep(0.05)               # ~20 fps is plenty for a preview
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    finally:
                        preview.viewers -= 1
                elif url.path == "/transcript":
                    try:
                        since = int(parse_qs(url.query).get("since", ["0"])[0])
                    except ValueError:
                        since = 0
                    data = (preview.transcript.since(since) if preview.transcript is not None
                            else {"lines": [], "next": 0, "first": 1, "max": 0, "restored_upto": 0})
                    body = json.dumps(data).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(PAGE)

        srv = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
