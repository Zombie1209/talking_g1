"""Tiny live dashboard (stdlib only): http://127.0.0.1:8000 shows state, transcripts, streamed LLM tokens, timings."""
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 Voice</title><style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2128;--mut:#6a737d;--line:#e1e4e8;--you:#e8f0fe;--bot:#e9f7ef;--acc:#2f6fed}
@media(prefers-color-scheme:dark){:root{--bg:#0f1317;--card:#171c22;--fg:#e6edf3;--mut:#8b949e;--line:#2a313a;--you:#1b2a44;--bot:#17301f;--acc:#6ea0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:16px}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
h1{font-size:18px;margin:0;flex:1}
.pill{padding:5px 14px;border-radius:99px;font-weight:600;font-size:13px;background:var(--line);color:var(--fg)}
.pill.listening{background:#d0d7de;color:#24292f}.pill.hearing{background:#f5a623;color:#222}.pill.transcribing{background:#8e6ae8;color:#fff}
.pill.thinking{background:var(--acc);color:#fff}.pill.speaking{background:#2da44e;color:#fff}.pill.off{background:#cf222e;color:#fff}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.chip{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:13px}
.chip b{font-variant-numeric:tabular-nums}.chip span{color:var(--mut)}
#chat{display:flex;flex-direction:column;gap:8px;min-height:240px;margin-bottom:12px}
.msg{padding:10px 12px;border-radius:12px;max-width:85%;white-space:pre-wrap}
.you{background:var(--you);align-self:flex-start}.bot{background:var(--bot);align-self:flex-end}
.tag{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em;display:block;margin-bottom:2px}
.cur::after{content:"▍";animation:b 1s steps(2) infinite}@keyframes b{50%{opacity:0}}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px}
summary{cursor:pointer;color:var(--mut)}#log{font:12px/1.5 ui-monospace,monospace;max-height:260px;overflow:auto;margin-top:8px;white-space:pre-wrap}
</style></head><body><div class="wrap">
<header><h1>G1 Voice Assistant</h1><span id="st" class="pill off">connecting…</span></header>
<div class="chips"><div class="chip"><span>heard </span><b id="l_lang">–</b></div><div class="chip"><span>STT </span><b id="l_stt">–</b></div>
<div class="chip"><span>LLM first token </span><b id="l_ttft">–</b></div><div class="chip"><span>first audio after speech end </span><b id="l_audio">–</b></div>
<div class="chip"><span>LLM speed </span><b id="l_tps">–</b></div></div>
<div id="chat"></div><details><summary>Raw log</summary><div id="log"></div></details></div>
<script>
const $=id=>document.getElementById(id);let cur=null;
function msg(cls,tag,text,live){const d=document.createElement('div');d.className='msg '+cls+(live?' cur':'');d.innerHTML='<span class="tag"></span><span class="t"></span>';
 d.children[0].textContent=tag;d.children[1].textContent=text;$('chat').appendChild(d);d.scrollIntoView({block:'end'});return d}
function log(s){const l=$('log');l.textContent+=new Date().toLocaleTimeString()+'  '+s+'\n';l.scrollTop=l.scrollHeight}
function state(s){const e=$('st');e.className='pill '+s;e.textContent=s}
const es=new EventSource('/events');
es.onopen=()=>state('listening');es.onerror=()=>state('off');
es.onmessage=m=>{const e=JSON.parse(m.data);
 if(e.type==='state'){state(e.state)}
 else if(e.type==='user'){msg('you','you · '+e.lang,e.text);$('l_lang').textContent=e.lang;$('l_stt').textContent=e.stt.toFixed(2)+' s';log('you/'+e.lang+': '+e.text)}
 else if(e.type==='bot_start'){cur=msg('bot','robot','',true)}
 else if(e.type==='token'){if(cur){cur.children[1].textContent+=e.t}}
 else if(e.type==='sentence'){log('speak/'+e.lang+': '+e.text)}
 else if(e.type==='bot_end'){if(cur){cur.classList.remove('cur');cur=null}if(e.ttft!=null)$('l_ttft').textContent=e.ttft.toFixed(2)+' s';if(e.tps)$('l_tps').textContent=e.tps.toFixed(1)+' tok/s'}
 else if(e.type==='latency'){$('l_audio').textContent=e.s.toFixed(2)+' s'}
 else if(e.type==='log'){log(e.text)}};
</script></body></html>"""


class Bus:
    def __init__(self):
        self.subs, self.lock = [], threading.Lock()
        self.last_state = {"type": "state", "state": "listening"}

    def emit(self, type_, **kw):
        ev = {"type": type_, **kw}
        if type_ == "state":
            self.last_state = ev
        with self.lock:
            for q in self.subs:
                q.put(ev)

    def serve(self, host="127.0.0.1", port=8000):
        bus = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    q = queue.Queue()
                    q.put(bus.last_state)
                    with bus.lock:
                        bus.subs.append(q)
                    try:
                        while True:
                            try:
                                ev = q.get(timeout=15)
                                self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with bus.lock:
                            bus.subs.remove(q)
                else:
                    body = PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        srv = ThreadingHTTPServer((host, port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


bus = Bus()
