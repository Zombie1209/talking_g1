"""Tiny live dashboard (stdlib only): http://127.0.0.1:8000 shows state, transcripts, streamed LLM tokens,
timings, and picks the audio devices. It can also be the microphone and speaker itself ("This browser")."""
import base64
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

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
.audio{display:flex;gap:10px;flex-wrap:wrap;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:12px;font-size:13px}
.audio label{display:flex;gap:6px;align-items:center;color:var(--mut)}select,button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:5px 8px;max-width:260px}
button{cursor:pointer;background:var(--acc);color:#fff;border-color:var(--acc)}
#meter{width:90px;height:8px;background:var(--line);border-radius:9px;overflow:hidden}#bar{height:100%;width:0;background:#2da44e}
#hint{flex-basis:100%;color:var(--mut)}#hint:empty{display:none}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px}
summary{cursor:pointer;color:var(--mut)}#log{font:12px/1.5 ui-monospace,monospace;max-height:260px;overflow:auto;margin-top:8px;white-space:pre-wrap}
</style></head><body><div class="wrap">
<header><h1>G1 Voice Assistant</h1><span id="st" class="pill off">connecting…</span></header>
<div class="chips"><div class="chip"><span>heard </span><b id="l_lang">–</b></div><div class="chip"><span>STT </span><b id="l_stt">–</b></div>
<div class="chip"><span>LLM first token </span><b id="l_ttft">–</b></div><div class="chip"><span>first audio after speech end </span><b id="l_audio">–</b></div>
<div class="chip"><span>LLM speed </span><b id="l_tps">–</b></div></div>
<div class="audio"><label>Microphone <select id="mic"></select></label><div id="meter" title="microphone level"><div id="bar"></div></div>
<label>Speaker <select id="spk"></select></label><button id="conn" hidden>Connect browser audio</button><span id="hint"></span></div>
<div id="chat"></div><details><summary>Raw log</summary><div id="log"></div></details></div>
<script>
const $=id=>document.getElementById(id);let cur=null;
function msg(cls,tag,text,live){const d=document.createElement('div');d.className='msg '+cls+(live?' cur':'');d.innerHTML='<span class="tag"></span><span class="t"></span>';
 d.children[0].textContent=tag;d.children[1].textContent=text;$('chat').appendChild(d);d.scrollIntoView({block:'end'});return d}
function log(s){const l=$('log');l.textContent+=new Date().toLocaleTimeString()+'  '+s+'\n';l.scrollTop=l.scrollHeight}
function state(s){const e=$('st');e.className='pill '+s;e.textContent=s}
const me=Math.random().toString(36).slice(2);
const post=(url,body)=>fetch(url,{method:'POST',headers:{'X-G1':'1'},body});
let sel={input:null,output:null},ctx=null,capturing=false,playUntil=0,pending=[],sending=false;
async function loadDevices(){const d=await (await fetch('/devices')).json();
 for(const [id,list,cur] of [['mic',d.inputs,sel.input],['spk',d.outputs,sel.output]]){const s=$(id);
  s.replaceChildren(...list.map(x=>new Option(x.label,x.id)));
  if(cur&&!list.some(x=>x.id===cur))s.add(new Option(cur+' (unavailable)',cur));if(cur)s.value=cur}}
function hint(){const b=sel.input==='browser'||sel.output==='browser';$('conn').hidden=!b||capturing;
 $('hint').textContent=!b?'':capturing?'Browser audio connected. Use headphones so the robot does not hear itself.':'Press "Connect browser audio" and allow the microphone.'}
for(const [id,key] of [['mic','input'],['spk','output']]){$(id).onchange=e=>post('/device',JSON.stringify({[key]:e.target.value}));$(id).onfocus=()=>loadDevices()}
async function flush(){if(sending)return;sending=true;
 while(pending.length){const all=new Int16Array(pending.reduce((n,a)=>n+a.length,0));let o=0;for(const a of pending){all.set(a,o);o+=a.length}pending=[];
  try{const r=await post('/audio?client='+me,all.buffer);if(r.status===409){stopCapture('Browser audio disconnected (another tab, or the app restarted). Press Connect again.');break}}catch(e){break}}
 sending=false}
let stream=null,node=null;
function stopCapture(why){capturing=false;if(node)node.disconnect();if(stream)stream.getTracks().forEach(t=>t.stop());node=stream=null;pending=[];hint();if(why)$('hint').textContent=why}
$('conn').onclick=async()=>{try{
 ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();await ctx.resume();
 stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,autoGainControl:sel.mic_auto_gain!==false}});
 await post('/claim?client='+me);
 const src=ctx.createMediaStreamSource(stream);node=ctx.createScriptProcessor(4096,1,1);
 const step=ctx.sampleRate/16000;let sum=0,n=0,pos=0;
 node.onaudioprocess=e=>{const x=e.inputBuffer.getChannelData(0),out=[];
  for(let i=0;i<x.length;i++){sum+=x[i];n++;pos++;if(pos>=step){pos-=step;out.push(Math.max(-1,Math.min(1,sum/n))*32767);sum=0;n=0}}
  if(sel.input!=='browser'||ctx.currentTime<playUntil+0.2)return;   /* do not send our own playback */
  pending.push(Int16Array.from(out));if(pending.length>50)pending.shift();flush()};
 src.connect(node);node.connect(ctx.destination);capturing=true;hint();
}catch(err){stopCapture('Microphone not available: '+err.message)}};
function play(e){if(!ctx)return;const raw=atob(e.pcm),b=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)b[i]=raw.charCodeAt(i);
 const pcm=new Int16Array(b.buffer),buf=ctx.createBuffer(1,pcm.length,e.sr),ch=buf.getChannelData(0);for(let i=0;i<pcm.length;i++)ch[i]=pcm[i]/32768;
 const s=ctx.createBufferSource();s.buffer=buf;s.connect(ctx.destination);const t=Math.max(ctx.currentTime+0.05,playUntil);s.start(t);playUntil=t+buf.duration}
const es=new EventSource('/events?client='+me);
es.onopen=()=>{state('listening');loadDevices()};es.onerror=()=>{state('off');if(capturing)stopCapture('Lost connection to the app. Press Connect again when it is back.')};
es.onmessage=m=>{const e=JSON.parse(m.data);
 if(e.type==='state'){state(e.state)}
 else if(e.type==='devices'){sel=e;loadDevices();hint()}
 else if(e.type==='level'){$('bar').style.width=Math.min(100,Math.sqrt(e.v)*140)+'%'}
 else if(e.type==='audio'){play(e)}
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
        self.subs, self.lock = {}, threading.Lock()      # queue -> client id of that dashboard tab
        self.last_state = {"type": "state", "state": "listening"}
        self.last_devices = None
        self.audio_client = None                         # the tab that is the browser mic/speaker
        self.requests = queue.Queue()                    # device choices, applied by the main loop
        self.list_devices = lambda: {"inputs": [], "outputs": []}
        self.on_audio = lambda pcm: None

    def emit(self, type_, **kw):
        ev = {"type": type_, **kw}
        if type_ == "state":
            self.last_state = ev
        elif type_ == "devices":
            self.last_devices = ev
        with self.lock:
            for q in self.subs:
                q.put(ev)

    def send_audio(self, pcm: bytes, sr: int):
        ev = {"type": "audio", "sr": sr, "pcm": base64.b64encode(pcm).decode()}
        with self.lock:
            for q, client in self.subs.items():
                if client == self.audio_client:
                    q.put(ev)

    def serve(self, host="127.0.0.1", port=8000):
        bus = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _local(self):
                """Refuse other host names, so a web page cannot reach us by DNS rebinding."""
                return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

            def _reply(self, code, body=b"", ctype="text/plain"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass                    # the page was closed while we were answering

            def do_POST(self):
                url = urlsplit(self.path)
                client = parse_qs(url.query).get("client", [""])[0]
                try:
                    size = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._reply(400)
                # the custom header cannot be sent cross-site without a CORS preflight we never grant
                if not self._local() or self.headers.get("X-G1") != "1" or not 0 <= size <= 1 << 20:
                    return self._reply(403)
                body = self.rfile.read(size)
                if url.path == "/audio":
                    if client != bus.audio_client:
                        return self._reply(409)
                    bus.on_audio(body[:len(body) // 2 * 2])
                elif url.path == "/claim":
                    bus.audio_client = client
                elif url.path == "/device":
                    try:
                        want = json.loads(body)
                        bus.requests.put({k: str(want[k]) for k in ("input", "output") if k in want})
                    except (ValueError, TypeError):
                        return self._reply(400)
                else:
                    return self._reply(404)
                self._reply(204)

            def do_GET(self):
                url = urlsplit(self.path)
                if not self._local():
                    return self._reply(403)
                if url.path == "/devices":
                    return self._reply(200, json.dumps(bus.list_devices()).encode(), "application/json")
                if url.path != "/events":
                    return self._reply(200, PAGE.encode(), "text/html; charset=utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q = queue.Queue()
                q.put(bus.last_state)
                if bus.last_devices:
                    q.put(bus.last_devices)
                with bus.lock:
                    bus.subs[q] = parse_qs(url.query).get("client", [""])[0]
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
                        del bus.subs[q]

        srv = ThreadingHTTPServer((host, port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


bus = Bus()
