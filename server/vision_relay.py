"""
vision_relay.py  -  the meeting point for Vision Suite Remote access.

The station PC and your PC are in different networks; neither can call the
other.  Both can call THIS program, which runs on a server with an internet
address.  It shows the web page and passes the data on.  It stores nothing
and never sees the remote password.

    RELAY_KEY=<long secret>  python3 vision_relay.py        (Python 3.9+)

Own local server, nothing to prepare (makes a key and a certificate once,
keeps them in relay_data/ and shows what to type at the station):

    python3 vision_relay.py --local

(Vision Suite does this by itself when "Server on this PC" is chosen.)

Settings (environment):
    RELAY_KEY   needed, 20 characters or more.  Stations must know it.
    PORT        default 8080
    TLS_CERT, TLS_KEY   certificate files, when there is no https proxy
    HOST        default 127.0.0.1 (only this machine: put an https proxy in
                front).  In a container: 0.0.0.0
The outside address must be https://  (from the cloud host, or a web server
such as Caddy / nginx in front of it).  No packages are needed.
"""
import asyncio
import base64
import hashlib
import hmac
import os
import re
import secrets
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_MSG = 8 * 1024 * 1024
MAX_WAIT = 16 * 1024 * 1024        # a viewer that cannot keep up is dropped
MAX_VIEWERS = 6                    # per station
OPEN, CLOSE, TEXT, BIN = 1, 2, 3, 4
ID_RE = re.compile(r"[A-Za-z0-9_-]{3,64}$")
stations = {}                      # id -> Station


class WS:
    """The server side of one WebSocket."""

    def __init__(self, reader, writer):
        self.r, self.w = reader, writer
        self.closed = False
        self.heard = time.monotonic()

    def send(self, op, data=b""):
        if self.closed:
            return
        n = len(data)
        head = bytes([0x80 | op]) + (
            bytes([n]) if n < 126 else b"\x7e" + struct.pack(">H", n)
            if n < 65536 else b"\x7f" + struct.pack(">Q", n))
        self.w.write(head + data)
        if self.w.transport.get_write_buffer_size() > MAX_WAIT:
            self.drop()

    def drop(self):
        self.closed = True
        self.w.transport.abort()

    def close(self, why="", code=1000):
        if not self.closed:
            self.send(8, struct.pack(">H", code) + why.encode()[:120])
            self.closed = True
            self.w.close()

    async def recv(self):
        """(1 text | 2 binary, data) or None when it is closed."""
        kind, parts, size = 0, [], 0
        while True:
            try:
                a, b = await asyncio.wait_for(self.r.readexactly(2), 75)
                self.heard = time.monotonic()
                n = b & 127
                if n == 126:
                    n = struct.unpack(">H", await self.r.readexactly(2))[0]
                elif n == 127:
                    n = struct.unpack(">Q", await self.r.readexactly(8))[0]
                size += n
                if size > MAX_MSG or not b & 128:
                    return None
                key = await self.r.readexactly(4)
                data = await asyncio.wait_for(self.r.readexactly(n), 120)
            except (asyncio.IncompleteReadError, asyncio.TimeoutError,
                    OSError):
                return None
            if n:
                k = (key * (n // 4 + 1))[:n]
                data = (int.from_bytes(data, "big")
                        ^ int.from_bytes(k, "big")).to_bytes(n, "big")
            op = a & 15
            if op == 8:
                return None
            if op == 9:
                self.send(10, data[:125])
                size -= n
                continue
            if op == 10:
                size -= n
                continue
            if op in (1, 2):
                kind, parts = op, []
            parts.append(data)
            if a & 128:
                return (kind, b"".join(parts)) if kind else None


class Station:
    def __init__(self, ws, who):
        self.ws, self.who = ws, who
        self.viewers = {}
        self.next = 1

    def tell(self, kind, vid, data=b""):
        self.ws.send(2, struct.pack(">BI", kind, vid) + data)


async def station_loop(ws, sid, who):
    old = stations.get(sid)
    if old:
        old.ws.drop()                         # the same station again
    st = stations[sid] = Station(ws, who)
    print(f"station '{sid}' connected", flush=True)
    try:
        while True:
            m = await ws.recv()
            if m is None:
                break
            if m[0] != 2 or len(m[1]) < 5:
                continue
            kind, vid = struct.unpack(">BI", m[1][:5])
            v = st.viewers.get(vid)
            if v is None:
                continue
            if kind == TEXT:
                v.send(1, m[1][5:])
            elif kind == BIN:
                v.send(2, m[1][5:])
            elif kind == CLOSE:
                v.close(m[1][5:].decode("utf-8", "ignore"))
    finally:
        if stations.get(sid) is st:
            del stations[sid]
        for v in list(st.viewers.values()):
            v.close("The station lost its connection.", 1013)
        print(f"station '{sid}' gone", flush=True)


def taken(sid, who):
    """Another running program uses this station name (two programs would
    throw each other out for ever)."""
    old = stations.get(sid)
    return bool(old and who and old.who and old.who != who and
                not old.ws.closed and
                time.monotonic() - old.ws.heard < 40)


async def viewer_loop(ws, sid, _who):
    st = stations.get(sid)
    if st is None:
        await asyncio.sleep(1)                # no fast guessing of names
        return ws.close("", 1013)             # may be tried again
    if len(st.viewers) >= MAX_VIEWERS:
        return ws.close("Too many connections to this station.")
    vid, st.next = st.next, st.next + 1
    st.viewers[vid] = ws
    st.tell(OPEN, vid)
    try:
        while True:
            m = await ws.recv()
            if m is None or st.ws.closed:
                break
            st.tell(TEXT if m[0] == 1 else BIN, vid, m[1])
            await st.ws.w.drain()
    finally:
        st.viewers.pop(vid, None)
        st.tell(CLOSE, vid)


async def pinger(ws):
    while not ws.closed:
        await asyncio.sleep(25)
        ws.send(9)


def answer(w, code, body=b"", kind="text/plain; charset=utf-8", extra=""):
    w.write((f"HTTP/1.1 {code}\r\nContent-Type: {kind}\r\nContent-Length: "
             f"{len(body)}\r\nConnection: close\r\nCache-Control: no-store\r\n"
             "X-Content-Type-Options: nosniff\r\nReferrer-Policy: "
             f"no-referrer\r\n{extra}\r\n").encode() + body)


async def handle(reader, writer):
    ws = None
    try:
        raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 15)
        lines = raw.decode("latin-1").split("\r\n")
        method, target, _v = lines[0].split(" ", 2)
        h = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                h[k.strip().lower()] = v.strip()
        u = urlsplit(target)
        if h.get("upgrade", "").lower() != "websocket":
            if method not in ("GET", "HEAD"):
                return answer(writer, "405 Method Not Allowed")
            if u.path == "/healthz":
                return answer(writer, "200 OK", b"ok")
            if u.path != "/":
                return answer(writer, "404 Not Found")
            return answer(
                writer, "200 OK", PAGE if method == "GET" else b"",
                "text/html; charset=utf-8",
                "Content-Security-Policy: default-src 'none'; script-src "
                "'unsafe-inline'; style-src 'unsafe-inline'; img-src blob:; "
                "connect-src 'self' ws: wss:; frame-ancestors 'none'; "
                "base-uri 'none'; form-action 'none'\r\n"
                + ("" if LOCAL else
                   "Strict-Transport-Security: max-age=31536000\r\n"))
        sid = parse_qs(u.query).get("id", [""])[0]
        who = ""
        if not ID_RE.match(sid) or "sec-websocket-key" not in h:
            return answer(writer, "400 Bad Request")
        if u.path == "/station":
            good = hmac.compare_digest(h.get("authorization", "").encode(),
                                       b"Bearer " + KEY)
            if not good:
                await asyncio.sleep(3)            # no fast guessing
                return answer(writer, "403 Forbidden")
            who = h.get("x-instance", "")[:64]
            if taken(sid, who):
                return answer(writer, "409 Conflict")
        elif u.path == "/view":
            # only our own page may open it
            if urlsplit(h.get("origin", "")).netloc != h.get("host"):
                return answer(writer, "403 Forbidden")
        else:
            return answer(writer, "404 Not Found")
        acc = base64.b64encode(hashlib.sha1(
            h["sec-websocket-key"].encode() + GUID).digest()).decode()
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: "
                      "websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {acc}\r\n\r\n").encode())
        ws = WS(reader, writer)
        ping = asyncio.ensure_future(pinger(ws))
        try:
            await (station_loop if u.path == "/station" else viewer_loop)(
                ws, sid, who)
        finally:
            ping.cancel()
    except (asyncio.IncompleteReadError, asyncio.TimeoutError, OSError,
            asyncio.LimitOverrunError, ValueError):
        pass
    finally:
        if ws is not None:
            ws.close()
        try:
            await asyncio.wait_for(writer.drain(), 5)
        except (OSError, asyncio.TimeoutError):
            pass
        writer.close()


def local_setup():
    """--local: key and certificate of this server, made once."""
    global KEY
    here = os.environ.get("RELAY_DATA") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "relay_data")
    os.makedirs(here, mode=0o700, exist_ok=True)
    os.umask(0o077)                          # only this user may read them
    kf, crt, pem = (os.path.join(here, n) for n in (
        "relay_key.txt", "cert.pem", "cert_key.pem"))
    if not KEY:
        if not os.path.isfile(kf):
            with open(kf, "w") as f:
                f.write(secrets.token_urlsafe(32))
        with open(kf) as f:
            KEY = f.read().strip().encode()
    if not (os.path.isfile(crt) and os.path.isfile(pem)):
        try:
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                 "-days", "3650", "-subj", "/CN=vision-relay", "-keyout",
                 pem, "-out", crt], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"The certificate could not be made with openssl: {e}")
    os.environ.setdefault("HOST", "0.0.0.0")
    os.environ.setdefault("PORT", "8443")
    os.environ["TLS_CERT"], os.environ["TLS_KEY"] = crt, pem
    with open(crt) as f:
        der = ssl.PEM_cert_to_DER_cert(f.read())
    pin = hashlib.sha256(der).hexdigest().upper()
    ip = "<address of this PC>"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))          # sends nothing
            ip = s.getsockname()[0]
    except OSError:
        pass
    print("Type this at the station (Master -> Remote access):\n"
          f"  Server address           https://{ip}:{os.environ['PORT']}\n"
          f"  Server key               {KEY.decode()}\n"
          "  Certificate fingerprint  "
          + ":".join(pin[i:i + 2] for i in range(0, 64, 2))
          + "\n\nIn your browser open the same address. It warns once about "
          "the certificate, because this server made it itself. Compare the "
          "SHA-256 fingerprint there before you go on.\n", flush=True)


def end_with_parent():
    """--child: started by Vision Suite; ends when that program ends."""
    def watch():
        try:
            while sys.stdin.buffer.read(1):
                pass
        finally:
            os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


async def main():
    host, port = os.environ.get("HOST", "127.0.0.1"), int(
        os.environ.get("PORT", "8080"))
    ctx = None
    if os.environ.get("TLS_CERT"):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(os.environ["TLS_CERT"],
                            os.environ.get("TLS_KEY"))
    srv = await asyncio.start_server(handle, host, port, limit=1 << 18,
                                     ssl=ctx)
    print(f"Vision relay on {host}:{port}" + (" (https)" if ctx else ""),
          flush=True)
    async with srv:
        await srv.serve_forever()


LOCAL = "--local" in sys.argv[1:]
KEY = os.environ.get("RELAY_KEY", "").strip().encode()

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover,interactive-widget=resizes-content"><title>Vision Suite Remote</title>
<style>
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:#0a0c1a;color:#eef0ff;font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
[hidden]{display:none!important}
button,input,select{font:inherit;border-radius:7px;border:1px solid #39407a;background:#121530;color:#eef0ff;padding:8px 14px}
button{cursor:pointer;font-weight:600}button:hover{border-color:#fff}button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:2px solid #8fa8ff;outline-offset:2px}
.go{background:#0b8159;border-color:#0b8159}.stop{background:#c42343;border-color:#c42343}
#login{margin:auto;width:min(400px,92vw);display:grid;gap:12px}
#login h1{font-size:26px;margin:0 0 4px}#login label{display:grid;gap:4px;color:#b9c0ea}
#login input{width:100%}#msg{min-height:1.5em;color:#ffb347}
#bar,#tools{display:flex;gap:8px;align-items:center;padding:7px 10px;background:#121530;border-bottom:1px solid #272c58;flex:none;overflow-x:auto;scrollbar-width:none}
#bar button,#tools button,#keys button,#bar select{flex:none;white-space:nowrap}
#st{flex:1 1 200px;font-weight:600;min-width:150px}#st.ctl{color:#ffb347}
#tools .sel{background:#3b55d9;border-color:#8fa8ff}#pc{flex:none;min-width:4.6ch;text-align:center;font-variant-numeric:tabular-nums}
.gap{flex:none;width:1px;align-self:stretch;background:#39407a;margin:2px 4px}
#view{flex:1;min-height:0;position:relative;overflow:hidden;background:#05060d}
#c{position:absolute;inset:0;width:100%;height:100%;touch-action:none;outline:none;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none}
#view.lost #c{opacity:.4}
#view.ctl{box-shadow:0 0 0 2px #f59e0b}
#keys{display:flex;gap:6px;padding:6px 8px;background:#121530;border-top:1px solid #272c58;flex:none;overflow-x:auto;scrollbar-width:none}
#keys button{padding:9px 13px}#keys .sel{background:#3b55d9}
#kb{position:absolute;left:0;bottom:0;width:2px;height:20px;opacity:0;border:0;padding:0;font-size:16px;resize:none;pointer-events:none}
@media (max-width:700px),(max-height:480px){#bar,#tools{padding:5px 8px;gap:6px}#bar button,#tools button,#bar select{padding:7px 10px;font-size:14px}#st{font-size:13px;line-height:1.25;min-width:130px}}
@media (max-width:700px) and (orientation:portrait){body:not(.typing) #bar,body:not(.typing) #tools{flex-wrap:wrap}body:not(.typing) #st{flex-basis:100%}body.typing #st{display:none}#tools .gap{display:none}}
</style></head><body>
<form id="login"><h1>Vision Suite Remote</h1>
<label>Station name<input id="sid" autocomplete="username" required></label>
<label>Your name<input id="who" autocomplete="name" required maxlength="40"></label>
<label>Remote password<input id="pw" type="password" autocomplete="current-password" required></label>
<button class="go" id="open">Connect</button><div id="msg" role="status"></div></form>
<div id="bar" hidden><span id="st" role="status"></span>
<button id="ctl" class="go">Take control</button><button id="file" disabled>Send file</button>
<input id="pick" type="file" multiple hidden>
<select id="q" aria-label="Picture quality"><option value="fast" selected>Save data</option><option value="normal">Normal</option><option value="sharp">Sharp</option></select>
<button id="full">Full screen</button><button id="bye" class="stop">Disconnect</button></div>
<div id="tools" hidden><button id="kbd">Keyboard</button><span class="gap"></span>
<button id="zo" aria-label="Zoom out">−</button><span id="pc">100%</span><button id="zi" aria-label="Zoom in">+</button><button id="fit">Fit</button><button id="wide" title="Fill the window, nothing black around">Fill</button>
<span class="gap"></span>
<button data-tool="mouse" title="Drag = drag with the mouse (draw areas, sliders)">Mouse</button><button data-tool="hand" title="Drag = move the zoomed view. Tap or click still clicks">Move view</button><button data-tool="scroll" title="Drag = scroll lists">Scroll</button>
</div>
<div id="view" hidden><canvas id="c" tabindex="0" aria-label="Screen of the station"></canvas>
<textarea id="kb" aria-label="Type to the station" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"></textarea></div>
<div id="keys" hidden><button data-key="Escape">Esc</button><button data-key="Tab">Tab</button><button id="ctrl" aria-pressed="false">Ctrl</button><button data-key="ArrowLeft" aria-label="Left">←</button><button data-key="ArrowRight" aria-label="Right">→</button><button data-key="ArrowUp" aria-label="Up">↑</button><button data-key="ArrowDown" aria-label="Down">↓</button><button data-key="Backspace" aria-label="Backspace">⌫</button><button data-key="Delete">Del</button><button data-key="Enter">Enter</button><button id="hide">Hide keyboard</button></div>
<script>
"use strict";
const $=i=>document.getElementById(i),enc=new TextEncoder(),cv=$("c"),cx=cv.getContext("2d");
let ws=null,ctl=false,ok=false,info="",up=null,queue=[];
const hex=b=>[...new Uint8Array(b)].map(x=>x.toString(16).padStart(2,"0")).join("");
const unhex=s=>new Uint8Array(s.match(/../g).map(x=>parseInt(x,16)));
const send=o=>{if(ws&&ws.readyState===1)ws.send(JSON.stringify(o))};
function end(t){ok=ctl=false;up=null;queue=[];$("bar").hidden=$("tools").hidden=$("view").hidden=true;keyboard(false);$("login").hidden=false;$("open").disabled=false;$("msg").textContent=t||"";me=null;answers=false;clearTimeout(tryTm);$("view").classList.remove("lost");if(ws){const w=ws;ws=null;w.close()}}
function state(){ $("st").textContent=info;$("st").className=ctl?"ctl":"";$("view").className=ctl?"ctl":"";$("kbd").disabled=!ctl;if(!ctl)keyboard(false);$("ctl").textContent=ctl?"Give back control":"Take control";$("ctl").className=ctl?"stop":"go";$("ctl").disabled=false;$("file").disabled=!ctl||!!up}
// me = who is logged in.  The password itself is not kept, only a key that
// cannot be read out; with it a lost connection comes back by itself.
let me=null,tryTm=0,tries=0,lostAt=0;
async function login(w,m){
 if(me.salt!==m.salt){if(!me.pw)return end("The remote password was changed. Log in again.");
  const k=await crypto.subtle.importKey("raw",enc.encode(me.pw),"PBKDF2",false,["deriveBits"]);
  const d=await crypto.subtle.deriveBits({name:"PBKDF2",hash:"SHA-256",salt:unhex(m.salt),iterations:m.iter},k,256);
  if(!me)return;me.key=await crypto.subtle.importKey("raw",d,{name:"HMAC",hash:"SHA-256"},false,["sign"]);me.salt=m.salt}
 const proof=hex(await crypto.subtle.sign("HMAC",me.key,enc.encode(m.nonce)));
 if(ws===w)send({t:"login",who:me.who,proof,back:me.back})}
$("login").onsubmit=e=>{e.preventDefault();
 if(!crypto.subtle){$("msg").textContent="This page must be opened with https://";return}
 me={pw:$("pw").value,who:$("who").value.trim(),sid:$("sid").value.trim(),back:"",salt:""};tries=0;lostAt=0;if(ws){const o=ws;ws=null;o.close()}
 $("open").disabled=true;$("msg").textContent="Connecting…";dial()};
function dial(){clearTimeout(tryTm);if(!me)return;
 const w=ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/view?id="+encodeURIComponent(me.sid));
 w.binaryType="arraybuffer";
 const slow=setTimeout(()=>{if(w.readyState===0)w.close()},75000);
 w.onclose=e=>{clearTimeout(slow);if(ws===w){ws=null;lost(e)}};
 w.onmessage=e=>{
  if(ws!==w)return;heard=Date.now();
  if(typeof e.data!=="string"){const d=e.data;line=line.then(()=>draw(d)).catch(()=>{});return}
  const m=JSON.parse(e.data);
  if(m.t==="hello")login(w,m).catch(x=>end(String(x)));
  else if(m.t==="in"){const again=ok;ok=true;tries=0;lostAt=0;me.pw="";me.back=m.back||"";$("pw").value="";$("msg").textContent="";$("login").hidden=true;$("bar").hidden=$("tools").hidden=$("view").hidden=false;$("view").classList.remove("lost");
   if(!again)fresh();else want="";info=m.text;ctl=wasCtl=false;state();send({t:"q",v:$("q").value});if(again)tell()}
  else if(m.t==="state"){ctl=!!m.control;info=m.text;const was=ctl===wasCtl;wasCtl=ctl;state();if(ctl&&!was&&!typing)cv.focus()}
  else if(m.t==="hi")answers=true;
  else if(m.t==="more"&&up)chunk();
  else if(m.t==="filed"){up=null;info=m.text;state();nextFile()}
 }}
// 1000 with a reason = the station ended it on purpose; else: try again
function lost(e){if(!me)return end("");
 if(e.code===1000&&e.reason)return end(e.reason);
 if(!ok){if(++tries>8)return end("No connection to this station. Is the name right, and is Remote access switched on there?");
  $("msg").textContent="The station does not answer yet. Trying again ("+tries+" of 8)…";$("open").disabled=false;tryTm=setTimeout(dial,3000);return}
 if(!lostAt)lostAt=Date.now();
 if(Date.now()-lostAt>600000)return end("The connection was lost for 10 minutes. Log in again.");
 drop();fingers.clear();ctl=false;up=null;queue=[];$("view").classList.add("lost");info="Connection lost. Connecting again by itself…";state();$("ctl").disabled=true;
 tryTm=setTimeout(dial,[300,1000,2000,3000][Math.min(3,tries++)])}
let heard=0,answers=false;
const again=()=>{if(me&&ok&&!ws)dial()};
addEventListener("online",again);
// a phone that slept: the old line may be dead without a word
document.addEventListener("visibilitychange",()=>{if(!document.hidden){if(ws&&ok)send({t:"hi"});again()}});
setInterval(()=>{if(ws&&ok){if(answers&&Date.now()-heard>25000){const w=ws;ws=null;w.onclose=null;w.close();lost({code:1006});return}send({t:"hi"})}},8000);
// ---------------------------------------------------------------- picture
// Places on the station screen are 0..1 in both directions.  "whole" is the
// last picture of the full screen, "part" the sharp picture of the zoomed piece.
let line=Promise.resolve(),wasCtl=false,typing=false;
const whole=document.createElement("canvas"),part=document.createElement("canvas");
let partR=null,asp=16/9,vw=1,vh=1,scale=0,ox=0,oy=0,fitted=true,want="",viewTm=0,last=[.5,.5];
function fresh(){whole.width=part.width=0;partR=null;scale=0;fitted=true;want="";line=Promise.resolve();size()}
async function draw(b){const v=new DataView(b),W=v.getUint16(0),H=v.getUint16(2),seq=v.getUint32(4);let n=v.getUint16(8),p=10,R=null;
 if(n&0x8000){n&=0x7fff;R=[0,1,2,3].map(i=>v.getFloat32(p+4*i));p+=16}
 const jobs=[];
 for(let i=0;i<n;i++){const x=v.getUint16(p),y=v.getUint16(p+2),l=v.getUint32(p+4);p+=8;jobs.push(createImageBitmap(new Blob([new Uint8Array(b,p,l)],{type:"image/jpeg"})).then(m=>[m,x,y]));p+=l}
 const all=await Promise.all(jobs),t=R?part:whole;
 if(t.width!==W||t.height!==H){t.width=W;t.height=H}
 const g=t.getContext("2d");for(const[m,x,y]of all){g.drawImage(m,x,y);m.close()}
 partR=R;if(!R){const a=W/H;if(Math.abs(a-asp)>.003||!scale){asp=a;limit()}}
 paint();send({t:"ack",seq})}
// scale = css pixels for the full width of the station screen; ox, oy = its corner
const fitS=()=>Math.min(vw,vh*asp);
function limit(){const f=fitS();if(fitted||scale<f)scale=f;scale=Math.min(scale,Math.max(f*10,4000));fitted=scale<=f*1.001;
 const w=scale,h=scale/asp;ox=w<=vw?(vw-w)/2:Math.min(0,Math.max(vw-w,ox));oy=h<=vh?(vh-h)/2:Math.min(0,Math.max(vh-h,oy))}
function paint(){const d=window.devicePixelRatio||1;cx.setTransform(1,0,0,1,0,0);cx.clearRect(0,0,cv.width,cv.height);if(!whole.width&&!partR)return;
 cx.setTransform(d,0,0,d,0,0);cx.imageSmoothingQuality="high";const w=scale,h=scale/asp;
 if(whole.width)cx.drawImage(whole,ox,oy,w,h);
 if(partR)cx.drawImage(part,ox+partR[0]*w,oy+partR[1]*h,partR[2]*w,partR[3]*h);
 $("pc").textContent=Math.round(100*scale/fitS())+"%";$("zo").disabled=$("fit").disabled=fitted}
function moved(){limit();paint();clearTimeout(viewTm);viewTm=setTimeout(tell,160)}
// ask the station for the visible piece only: sharp when zoomed, and less data
function tell(){const w=scale,h=scale/asp;let a=-ox/w,b=-oy/h,c=vw/w,d=vh/h;
 a-=c*.1;b-=d*.1;c*=1.2;d*=1.2;if(a<0){c+=a;a=0}if(b<0){d+=b;b=0}c=Math.min(c,1-a);d=Math.min(d,1-b);
 const r=c*d>.8?null:[a,b,c,d].map(x=>+x.toFixed(4)),k=JSON.stringify(r);if(k!==want){want=k;send({t:"v",r})}}
function size(){const r=$("view").getBoundingClientRect(),d=window.devicePixelRatio||1;if(!r.width||!r.height)return;
 const mid=toStation(vw/2,vh/2),had=scale;vw=r.width;vh=r.height;cv.width=Math.round(vw*d);cv.height=Math.round(vh*d);
 if(typing&&had){fitted=false;scale=had;centre(last)}else if(had&&!fitted)centre(mid);moved()}
new ResizeObserver(size).observe($("view"));
// iPhone: the keyboard covers the page instead of shrinking it
if(window.visualViewport)visualViewport.addEventListener("resize",()=>{document.body.style.height=typing?visualViewport.height+"px":"";window.scrollTo(0,0)});
const toStation=(x,y)=>[Math.min(1,Math.max(0,(x-ox)/scale)),Math.min(1,Math.max(0,(y-oy)/(scale/asp)))];
function toClient(x,y){const r=cv.getBoundingClientRect();return[r.left+ox+x*scale,r.top+oy+y*scale/asp]}
const local=e=>{const r=cv.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
const pos=e=>toStation(...local(e));
const inside=e=>{const[x,y]=local(e);return x>=ox&&y>=oy&&x<=ox+scale&&y<=oy+scale/asp};
function centre(p){ox=vw/2-p[0]*scale;oy=vh/2-p[1]*scale/asp}
function zoom(k,x=vw/2,y=vh/2){const f=fitS(),s=Math.min(Math.max(f*10,4000),Math.max(f,scale*k));ox=x-(x-ox)*s/scale;oy=y-(y-oy)*s/scale;scale=s;fitted=false;moved()}
$("zi").onclick=()=>zoom(1.35);$("zo").onclick=()=>zoom(1/1.35);
$("fit").onclick=()=>{fitted=true;moved()};
$("wide").onclick=()=>{const m=toStation(vw/2,vh/2);scale=Math.max(vw,vh*asp);fitted=false;centre(m);moved()};
let tool="";
function setTool(t){tool=t;for(const b of document.querySelectorAll("[data-tool]")){const s=b.dataset.tool===t;b.classList.toggle("sel",s);b.setAttribute("aria-pressed",s)}cv.style.cursor=t==="hand"?"grab":""}
for(const b of document.querySelectorAll("[data-tool]"))b.onclick=()=>setTool(b.dataset.tool);
setTool(matchMedia("(pointer: coarse)").matches?"hand":"mouse");
// ------------------------------------------------------- mouse and touch
const mods=e=>(e.shiftKey?1:0)|(e.ctrlKey||e.metaKey?2:0)|(e.altKey?4:0);
let lastMove=0,pend=null,g=null,tapAt=0,tapXY=[0,0],tapP=null;const fingers=new Map();
const mouse=(a,p,n,b,k)=>{last=p;send({t:"m",a,p,n,b,k})};
function mv(p,b,k){if(!ctl)return;pend=[p,b,k];const d=performance.now()-lastMove;if(d>33)flush();else if(!mv.tm)mv.tm=setTimeout(flush,33-d)}
function flush(){clearTimeout(mv.tm);mv.tm=0;if(pend&&ctl){send({t:"m",a:"move",p:pend[0],b:pend[1],k:pend[2]});lastMove=performance.now()}pend=null}
const two=()=>{const[a,b]=[...fingers.values()];return[(a[0]+b[0])/2,(a[1]+b[1])/2,Math.hypot(a[0]-b[0],a[1]-b[1])||1]};
function drop(){if(g&&g.sent){flush();mouse("up",g.p,g.n,0,0)}if(g)clearTimeout(g.long);g=null}
function press(){if(!g||g.sent)return;g.sent=true;clearTimeout(g.long);flush();mouse("move",g.p0,0,0,g.k);mouse("down",g.p0,g.n,1,g.k)}
cv.onpointerdown=e=>{e.preventDefault();if(!typing)cv.focus({preventScroll:true});cv.setPointerCapture(e.pointerId);const xy=local(e);
 if(e.pointerType==="touch"){fingers.set(e.pointerId,xy);if(fingers.size===2){drop();g={kind:"pinch",at:two()};return}if(fingers.size>2)return}
 if(g)return;
 const p=pos(e),touch=e.pointerType==="touch";
 g={id:e.pointerId,xy,at:xy,p0:p,p,n:e.button,k:mods(e),touch,sent:false,far:false,kind:e.button===0||touch?tool:"mouse"};
 if(!ctl){g.kind="hand";return}
 if(!inside(e)&&!touch){g.kind="hand";return}
 if(g.kind==="mouse"&&!touch)press();
 else if(touch)g.long=setTimeout(()=>{if(g&&!g.far&&!g.sent){mouse("move",g.p0,0,0,0);mouse("down",g.p0,2,2,0);mouse("up",g.p0,2,0,0);g.kind="done";if(navigator.vibrate)navigator.vibrate(25)}},600)};
cv.onpointermove=e=>{const xy=local(e);if(fingers.has(e.pointerId))fingers.set(e.pointerId,xy);
 if(g&&g.kind==="pinch"){if(fingers.size<2)return;const n=two(),o=g.at;ox+=n[0]-o[0];oy+=n[1]-o[1];g.at=n;zoom(n[2]/o[2],n[0],n[1]);return}
 if(!g){if(e.pointerType!=="touch")mv(pos(e),0,mods(e));return}
 if(e.pointerId!==g.id)return;
 if(!g.far&&Math.hypot(xy[0]-g.xy[0],xy[1]-g.xy[1])>(g.touch?9:4)){g.far=true;clearTimeout(g.long)}
 if(g.kind==="mouse"){if(g.far||g.sent){press();g.p=pos(e);last=g.p;mv(g.p,1,g.k)}}
 else if(g.far&&g.kind==="hand"){ox+=xy[0]-g.at[0];oy+=xy[1]-g.at[1];moved()}
 else if(g.far&&g.kind==="scroll"&&ctl)send({t:"w",p:g.p0,x:(xy[0]-g.at[0])*2,y:(xy[1]-g.at[1])*2,b:0,k:0});
 g.at=xy};
function lift(e){fingers.delete(e.pointerId);
 if(g&&g.kind==="pinch"){if(!fingers.size)g=null;return}
 if(!g||e.pointerId!==g.id)return;clearTimeout(g.long);
 if(e.type==="pointercancel"){drop();return}
 if(g.sent){g.p=pos(e);flush();mouse("up",g.p,g.n,0,g.k)}
 else if(!g.far&&ctl&&g.kind!=="done"&&inside(e)){
  // second tap of a double tap: fingers are not exact, take the same place
  const now=performance.now();if(g.touch&&now-tapAt<400&&Math.hypot(g.xy[0]-tapXY[0],g.xy[1]-tapXY[1])<30){g.p0=tapP;tapAt=0}else{tapAt=now;tapXY=g.xy;tapP=g.p0}
  press();mouse("up",g.p0,g.n,0,g.k)}
 g=null}
cv.onpointerup=cv.onpointercancel=lift;
cv.oncontextmenu=e=>e.preventDefault();
cv.addEventListener("wheel",e=>{e.preventDefault();const u=e.deltaMode===1?40:1,[x,y]=local(e);
 if(e.ctrlKey||e.metaKey||!ctl){zoom(Math.exp(-Math.max(-120,Math.min(120,e.deltaY*u))*.0025),x,y);return}
 send({t:"w",p:pos(e),x:-e.deltaX*u,y:-e.deltaY*u,b:e.buttons,k:mods(e)})},{passive:false});
// -------------------------------------------------------------- keyboard
// Phone keyboards send no real keys, only changed text: compare it.
const kb=$("kb"),PAD="        ";let kbText=PAD,sticky=false,composing=false;
function setCtrl(on){sticky=on;$("ctrl").classList.toggle("sel",on);$("ctrl").setAttribute("aria-pressed",on)}
function refill(){kb.value=kbText=PAD;kb.setSelectionRange(PAD.length,PAD.length)}
function keyboard(on){if(on===typing)return;typing=on;document.body.classList.toggle("typing",on);$("keys").hidden=!on;$("kbd").classList.toggle("sel",on);setCtrl(false);
 if(on){refill();kb.focus({preventScroll:true})}else{kb.blur();document.body.style.height=""}}
function typed(t){if(!t)return;if(sticky){send({t:"k",v:t[0].toLowerCase(),k:2});setCtrl(false);t=t.slice(1);if(!t)return}send({t:"text",v:t})}
function changed(){if(!ctl)return;const a=kbText,b=kb.value;let i=0;while(i<a.length&&i<b.length&&a[i]===b[i])i++;
 for(let n=a.length-i;n>0;n--)send({t:"k",v:"Backspace",k:0});kbText=b;typed(b.slice(i));if(!composing&&(b.length<3||b.length>200))refill()}
kb.addEventListener("input",changed);
kb.addEventListener("compositionstart",()=>composing=true);
kb.addEventListener("compositionend",()=>{composing=false;changed()});
kb.onkeydown=e=>{if(e.isComposing||e.keyCode===229||!ctl)return;const c=e.ctrlKey||e.metaKey;
 if(c&&e.key.toLowerCase()==="v")return;
 if(["Escape","Tab","Delete","ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Home","End","PageUp","PageDown"].includes(e.key)||/^F\d+$/.test(e.key)||(c&&e.key.length===1)){e.preventDefault();send({t:"k",v:e.key,k:mods(e)})}};
$("kbd").onclick=()=>keyboard(!typing);$("hide").onclick=()=>keyboard(false);
// the buttons must not close the phone keyboard
for(const b of document.querySelectorAll("#keys button,#tools button"))b.addEventListener("pointerdown",e=>{if(typing)e.preventDefault()});
$("ctrl").onclick=()=>setCtrl(!sticky);
for(const b of document.querySelectorAll("[data-key]"))b.onclick=()=>{if(ctl)send({t:"k",v:b.dataset.key,k:sticky?2:0});setCtrl(false)};
cv.onkeydown=e=>{if(!ctl)return;const c=e.ctrlKey||e.metaKey;if(c&&e.key.toLowerCase()==="v")return;if(["Control","Shift","Alt","Meta"].includes(e.key))return;e.preventDefault();
 if(e.key.length===1&&!(c&&!e.altKey)&&!(e.altKey&&!e.ctrlKey))send({t:"text",v:e.key});else send({t:"k",v:e.key,k:mods(e)})};
document.addEventListener("paste",e=>{if(ctl&&(document.activeElement===cv||document.activeElement===kb)){e.preventDefault();send({t:"text",v:e.clipboardData.getData("text").slice(0,5000)})}});
$("ctl").onclick=()=>{send({t:ctl?"release":"control"});$("ctl").disabled=true;if(!ctl)$("st").textContent="Asking for control…"};
$("q").onchange=()=>send({t:"q",v:$("q").value});
$("bye").onclick=()=>end("Disconnected.");
$("full").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
$("file").onclick=()=>$("pick").click();
$("pick").onchange=()=>{queue.push(...$("pick").files);$("pick").value="";nextFile()};
function nextFile(){if(up||!queue.length||!ctl)return;const f=queue.shift();up={f,at:0};state();send({t:"file",name:f.name,size:f.size})}
async function chunk(){const u=up,b=await u.f.slice(u.at,u.at+262144).arrayBuffer();if(up!==u||!ws)return;u.at+=b.byteLength;ws.send(b);$("st").textContent="Sending "+u.f.name+" … "+Math.round(100*u.at/Math.max(1,u.f.size))+" %"}
</script></body></html>
""".encode()

if __name__ == "__main__":
    if "--child" in sys.argv[1:]:
        end_with_parent()
    if LOCAL:
        local_setup()
    if len(KEY) < 20:
        sys.exit("Set RELAY_KEY to a secret of 20 characters or more, for "
                 "example:\n    RELAY_KEY=" + secrets.token_urlsafe(32))
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
