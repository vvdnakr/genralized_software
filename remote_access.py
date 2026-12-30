"""
remote_access.py  -  use Vision Suite from another place, over the internet.
                     (link to the meeting-point server, login; no Qt)

The station calls the server (vision_relay.py) from inside, over https, so
no port has to be opened and nothing else has to be installed here.  Only
what Python and Vision Suite already have is used.

Settings:  models/remote_access.json   (readable only by this user)
Log:       models/comm_logs/remote_<date>.log
"""
import base64
import collections
import hashlib
import hmac
import ipaddress
import json
import os
import queue
import re
import secrets
import selectors
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlsplit, quote

import numpy as np

OPEN, CLOSE, TEXT, BIN = 1, 2, 3, 4
ITER = 310_000
MIN_PASSWORD = 10
LOGIN_S = 40                 # a viewer that does not log in is dropped
TRIES, PAUSE_S = 5, 900      # wrong passwords, then nobody gets in for 15 min
INSTANCE = secrets.token_hex(8)      # this running program
BACK_S = 180                         # so long a lost user may come back
GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# --------------------------------------------------------------- settings
class Settings:
    def __init__(self, base="models"):
        self.path = os.path.join(base, "remote_access.json")
        self.d = {"enabled": False, "url": "", "relay_key": "",
                  "station_id": "station-" + secrets.token_hex(4),
                  "salt": "", "key": "", "ask_here": True, "pin": "",
                  "server": "", "servers": [],
                  "mode": "cloud",        # "local" = server on this PC
                  "local_port": 0,
                  "span": [1, "days"], "until": 0.0,   # 0 = no end
                  "asked": False}
        try:
            with open(self.path) as f:
                old = json.load(f)
            if "span" not in old:            # first version: no time limit
                old["span"] = [1, "always"]
            self.d.update(old)
        except (OSError, ValueError):
            pass
        # the empty entry of the first version: the server on this PC is a
        # choice of its own now
        if len(self.d["servers"]) > 1:
            self.d["servers"] = [
                s for s in self.d["servers"] if s["name"] != "Local server"
                or s["url"] or s["name"] == self.d["server"]]
        if not self.d["servers"]:
            self.d["servers"] = [
                {"name": "Cloud server", "url": self.d["url"],
                 "relay_key": self.d["relay_key"], "pin": self.d["pin"]}]
            self.d["server"] = "Cloud server"

    def use_server(self, servers, name):
        """Keep the list and make one of them the server in use."""
        s = next(x for x in servers if x["name"] == name)
        self.d.update(servers=[dict(x) for x in servers], server=name,
                      url=s["url"], relay_key=s["relay_key"], pin=s["pin"])

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.d, f, indent=2)
        os.replace(tmp, self.path)

    # -- how long it stays open
    def open_for(self, n, unit):
        """Open from now on for n hours / days, or without end."""
        n = max(1, int(n))
        self.d["span"] = [n, unit]
        self.d["until"] = 0.0 if unit == "always" else \
            time.time() + n * (3600 if unit == "hours" else 86400)

    def over(self):
        return bool(self.d["until"]) and time.time() >= self.d["until"]

    def is_open(self):
        return bool(self.d["enabled"]) and not self.over()

    def until_text(self):
        if not self.d["until"]:
            return "without a time limit"
        return time.strftime("until %d.%m.%Y %H:%M",
                             time.localtime(self.d["until"]))

    def set_password(self, pw):
        salt = secrets.token_bytes(16)
        self.d["salt"] = salt.hex()
        self.d["key"] = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt,
                                            ITER).hex()

    def problems(self):
        """Why it cannot be switched on: [plain text]."""
        out = []
        local = self.d["mode"] == "local"
        u = urlsplit(self.d["url"])
        if local:
            if relay_script() is None:
                out.append("The file server/vision_relay.py is missing next "
                           "to the program.")
            if not shutil.which("openssl"):
                out.append("The program 'openssl' is missing on this PC.")
        elif not u.hostname:
            out.append("Type the address of the server (https://...).")
        elif u.scheme != "https" and u.hostname not in ("localhost",
                                                        "127.0.0.1"):
            out.append("The address must begin with https:// - without it "
                       "others could read along.")
        if not local and self.d["pin"] and len(clean_pin(self.d["pin"])) != 64:
            out.append("The certificate fingerprint is not complete (64 "
                       "letters and digits, as the server shows it).")
        if not local and len(self.d["relay_key"]) < 20:
            out.append("Type the server key (RELAY_KEY of the server).")
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,64}", self.d["station_id"]):
            out.append("Station name: 3 to 64 letters, digits, - or _.")
        if not self.d["key"]:
            out.append("Set a remote password.")
        return out


def clean_pin(t):
    """SHA-256 fingerprint without colons and spaces."""
    return re.sub(r"[^0-9a-f]", "", t.lower())


def password_problem(pw):
    if len(pw) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if len(set(pw)) < 5 or pw.isdigit():
        return "Too easy to guess: mix words, letters and digits."
    return ""


# ------------------------------------------------------- WebSocket client
class LinkError(Exception):
    pass


def _is_local(host):
    """Own network: never through the company proxy."""
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


class WSClient:
    """One connection to the server.  Only ONE thread touches the socket
    (run); send() just puts the message in a queue.  A secure connection must
    not be used by two threads at once, and nobody ever waits for a slow
    line - above all not the screen of the program."""
    PING_S, SILENT_S = 15, 50

    def __init__(self, url, sid, key, pin="", timeout=90):
        # 90 s: a sleeping free cloud server needs about a minute to wake up
        u = urlsplit(url)
        host, tls = u.hostname, u.scheme == "https"
        port = u.port or (443 if tls else 80)
        self.s = self._dial(host, port, u.scheme, 20)
        try:
            self._begin(u, host, tls, sid, key, pin, timeout)
        except BaseException:
            self.s.close()
            raise

    def _begin(self, u, host, tls, sid, key, pin, timeout):
        self.s.settimeout(timeout)
        if tls:
            ctx = ssl.create_default_context()
            if pin:
                # own server with its own certificate: exactly this one
                # certificate is accepted (checked before the key is sent)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            try:
                self.s = ctx.wrap_socket(self.s, server_hostname=host)
            except ssl.SSLCertVerificationError as e:
                raise LinkError(
                    "the certificate of the server is not official ("
                    f"{e.verify_message}). For your own local server, type "
                    "its certificate fingerprint.") from None
            if pin:
                got = hashlib.sha256(self.s.getpeercert(True)).hexdigest()
                if not hmac.compare_digest(got, clean_pin(pin)):
                    raise LinkError("the certificate fingerprint is "
                                    "different - wrong server?")
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        nonce = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((
            f"GET {u.path.rstrip('/')}/station?id={quote(sid)} HTTP/1.1\r\n"
            f"Host: {u.netloc}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {nonce}\r\n"
            f"Sec-WebSocket-Version: 13\r\nAuthorization: Bearer {key}\r\n"
            f"X-Instance: {INSTANCE}\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            d = self.s.recv(4096)
            if not d or len(buf) > 65536:
                raise LinkError("the server closed the connection")
            buf += d
        head, buf = buf.split(b"\r\n\r\n", 1)
        first = head.split(b"\r\n")[0].decode("latin-1")
        if " 403" in first:
            raise LinkError("the server refused the server key")
        if " 409" in first:
            raise LinkError("another Vision Suite is connected with the same "
                            "station name - close the second program, or give "
                            "this station another name")
        if " 50" in first:
            raise LinkError("the server is starting or restarting")
        want = base64.b64encode(hashlib.sha1(nonce.encode() + GUID).digest())
        if " 101" not in first or want not in head:
            raise LinkError(f"this address is not a Vision relay ({first})")
        self.s.setblocking(False)
        self.buf, self.parts = bytearray(buf), []
        self.out = collections.deque()
        self.quit = False
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)

    @staticmethod
    def _dial(host, port, scheme, timeout):
        """Direct, or through the company proxy set on this PC."""
        px = urllib.request.getproxies().get(scheme)
        if not px or urllib.request.proxy_bypass(host) or \
                _is_local(host):
            return socket.create_connection((host, port), timeout)
        p = urlsplit(px if "//" in px else "http://" + px)
        s = socket.create_connection((p.hostname, p.port or 8080), timeout)
        auth = ""
        if p.username:
            cred = f"{p.username}:{p.password or ''}".encode()
            auth = ("Proxy-Authorization: Basic "
                    + base64.b64encode(cred).decode() + "\r\n")
        s.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}"
                  f"\r\n{auth}\r\n".encode())
        got = b""
        while b"\r\n\r\n" not in got:
            d = s.recv(1024)
            if not d:
                raise LinkError("the company proxy closed the connection")
            got += d
        if b" 200" not in got.split(b"\r\n")[0]:
            raise LinkError("the company proxy refused the connection: "
                            + got.split(b"\r\n")[0].decode("latin-1"))
        return s

    # -- any thread
    def send(self, op, data=b""):
        if self.quit:
            raise OSError("closed")
        n = len(data)
        head = bytes([0x80 | op]) + (
            bytes([0x80 | n]) if n < 126 else
            b"\xfe" + struct.pack(">H", n) if n < 65536 else
            b"\xff" + struct.pack(">Q", n))
        key = os.urandom(4)
        if n:
            k = np.resize(np.frombuffer(key, np.uint8), n)
            data = (np.frombuffer(data, np.uint8) ^ k).tobytes()
        self.out.append(head + key + data)
        self._wake()

    def _wake(self):
        try:
            self._wake_w.send(b"x")
        except OSError:                      # full = it wakes up anyway
            pass

    def close(self):
        """Ask the connection thread to end (what is queued goes out)."""
        self.quit = True
        self._wake()

    # -- the connection thread
    def run(self, on_message):
        """Until the connection ends; raises the reason."""
        sel = selectors.DefaultSelector()
        sel.register(self._wake_r, selectors.EVENT_READ)
        sel.register(self.s, selectors.EVENT_READ)
        rest = b""
        heard = pinged = time.monotonic()
        want = selectors.EVENT_READ
        try:
            while True:
                w_read = False
                # send, a piece at a time so reading is never late
                try:
                    for _ in range(4):
                        if not rest and self.out:
                            rest = self.out.popleft()
                        if not rest:
                            break
                        # the same bytes again after "would block"
                        n = self.s.send(rest[:65536])
                        rest = rest[n:]
                except (BlockingIOError, ssl.SSLWantWriteError):
                    pass
                except ssl.SSLWantReadError:
                    w_read = True
                r_write = more = False
                try:
                    for _ in range(8):
                        d = self.s.recv(65536)
                        if not d:
                            raise LinkError("the connection was closed")
                        heard = time.monotonic()
                        self.buf += d
                        self._parse(on_message)
                    more = True
                except (BlockingIOError, ssl.SSLWantReadError):
                    pass
                except ssl.SSLWantWriteError:
                    r_write = True
                waiting = bool(rest or self.out)
                if self.quit and not waiting:
                    return
                now = time.monotonic()
                if now - heard > (5 if self.quit else self.SILENT_S):
                    raise LinkError("the line is dead (nothing heard)")
                if now - pinged > self.PING_S and not self.quit:
                    pinged = now
                    self.send(9)
                    # free cloud servers sleep when no message arrives; the
                    # server ignores this one
                    self.send(2, b"up")
                    continue
                ev = selectors.EVENT_READ
                if (waiting and not w_read) or r_write:
                    ev |= selectors.EVENT_WRITE
                if ev != want:
                    sel.modify(self.s, ev)
                    want = ev
                for k, _e in sel.select(0 if more else 1.0):
                    if k.fileobj is self._wake_r:
                        try:
                            self._wake_r.recv(4096)
                        except OSError:
                            pass
        finally:
            self.quit = True
            sel.close()
            for s in (self.s, self._wake_r, self._wake_w):
                try:
                    s.close()
                except OSError:
                    pass

    def _parse(self, on_message):
        b = self.buf
        while len(b) >= 2:
            n, p = b[1] & 127, 2
            if n == 126:
                if len(b) < 4:
                    return
                n, p = struct.unpack(">H", b[2:4])[0], 4
            elif n == 127:
                if len(b) < 10:
                    return
                n, p = struct.unpack(">Q", b[2:10])[0], 10
            if n > 9_000_000:
                raise LinkError("message too big")
            if len(b) < p + n:
                return
            a, data = b[0], bytes(b[p:p + n])
            del b[:p + n]
            op = a & 15
            if op == 8:
                raise LinkError("the server closed the connection")
            if op == 9:
                if not self.quit:
                    self.send(10, data)
            elif op in (0, 1, 2):
                self.parts.append(data)
                if a & 128:
                    m, self.parts = b"".join(self.parts), []
                    on_message(m)


# ------------------------------------------------------ server on this PC
def relay_script():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "server", "vision_relay.py"),
              os.path.join(here, "vision_relay.py")):
        if os.path.isfile(p):
            return p
    return None


class LocalServer:
    """Runs vision_relay.py by itself while Vision Suite is open.  It ends
    together with the program, also after a crash (it notices that its input
    is closed)."""

    def __init__(self, base):
        self.dir = os.path.abspath(os.path.join(base, "remote_server"))
        self.p = None
        self.lock = threading.Lock()

    @staticmethod
    def _free(port):
        with socket.socket() as s:
            if os.name == "posix":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", port))
                return True
            except OSError:
                return False

    def ensure(self, settings):
        """Start it when it does not run.  -> (url, key, fingerprint)"""
        with self.lock:
            d = settings.d
            if self.p is None or self.p.poll() is not None:
                self._start(settings)
            with open(os.path.join(self.dir, "relay_key.txt")) as f:
                key = f.read().strip()
            with open(os.path.join(self.dir, "cert.pem")) as f:
                der = ssl.PEM_cert_to_DER_cert(f.read())
            return (f"https://127.0.0.1:{d['local_port']}", key,
                    hashlib.sha256(der).hexdigest())

    def _start(self, settings):
        script = relay_script()
        if script is None:
            raise LinkError("server/vision_relay.py is missing")
        port = settings.d["local_port"]
        if not port:                       # first time: a free one, kept
            port = next((p for p in range(8443, 8473) if self._free(p)), 0)
            if not port:
                raise LinkError("no free port found for the local server")
            settings.d["local_port"] = port
            settings.save()
        elif not self._free(port):
            raise LinkError(f"port {port} is used by another program (is a "
                            "second Vision Suite open?)")
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if k not in ("RELAY_KEY", "TLS_CERT", "TLS_KEY")}
        env.update(HOST="0.0.0.0", PORT=str(port), RELAY_DATA=self.dir,
                   PYTHONUNBUFFERED="1")
        log = os.path.join(self.dir, "server.log")
        with open(log, "w") as f:
            self.p = subprocess.Popen(
                [sys.executable, script, "--local", "--child"], env=env,
                stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        end = time.time() + 20
        while time.time() < end:
            if self.p.poll() is not None:
                with open(log) as f:
                    last = (f.read().strip().splitlines() or ["?"])[-1]
                raise LinkError(f"the local server did not start: {last}")
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                return
            except OSError:
                time.sleep(0.15)
        self.stop()
        raise LinkError("the local server did not answer")

    def stop(self):
        p, self.p = self.p, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()


# ----------------------------------------------------------------- link
class RemoteLink:
    """Keeps the station connected to the server and checks logins.

    One logged-in viewer at a time.  Callbacks (from the link thread):
        on_status(text)
        on_open(vid, name, back) logged in; back = the same user returned
                                 after a lost connection
        on_text(vid, dict)       a message of the logged-in viewer
        on_data(vid, bytes)
        on_close(vid)
    """

    def __init__(self, settings, log, on_status, on_open, on_text, on_data,
                 on_close):
        self.set, self.log = settings, log
        self.on_status, self.on_open = on_status, on_open
        self.on_text, self.on_data, self.on_close = on_text, on_data, on_close
        self.status = "off"
        self.active = None
        self._wait = {}                # vid -> {"nonce", "t"}
        self._bad, self._until = 0, 0.0
        self._gen = 0
        self._ws = None
        self._pass = None              # {"token", "t"} of the last user
        self.local = LocalServer(os.path.dirname(settings.path) or ".")

    def _say(self, t):
        if t != self.status:
            self.status = t
            self.on_status(t)

    def start(self):
        self.stop()
        gen = self._gen
        self._say("connecting…")
        threading.Thread(target=self._run, args=(gen,), daemon=True).start()

    def stop(self):
        self._gen += 1
        ws, self._ws = self._ws, None
        self._pass = None
        if ws:
            ws.close()
        self._drop_viewer()
        self._say("off")

    def end(self):
        """The program ends."""
        self.stop()
        self.local.stop()

    def _drop_viewer(self):
        vid, self.active = self.active, None
        self._wait.clear()
        if self._pass:
            self._pass["t"] = time.time()
        if vid is not None:
            self.on_close(vid)

    def _run(self, gen):
        wait = 1
        while gen == self._gen:
            ws, t0 = None, 0.0
            try:
                d = self.set.d
                if d["mode"] == "local":
                    where = "server on this PC"
                    url, key, pin = self.local.ensure(self.set)
                else:
                    self.local.stop()
                    where = d["server"]
                    url, key, pin = d["url"], d["relay_key"], d["pin"]
                ws = WSClient(url, d["station_id"], key, pin)
                if gen != self._gen:
                    ws.close()
                    ws.run(lambda m: None)
                    return
                self._ws, t0 = ws, time.monotonic()
                self.log(f"connected to the server ({where})")
                self._say("ready - waiting for a user"
                          + (f" ({where})" if where else ""))
                ws.run(lambda m: self._message(ws, m))
                if gen != self._gen:
                    return
            except Exception as e:                       # noqa: BLE001
                if gen != self._gen:
                    return
                why = ("no answer" if isinstance(e, (socket.timeout,
                                                     TimeoutError))
                       else str(e))
                self._ws = None
                self._drop_viewer()
                if t0:
                    self.log(f"connection lost: {why}")
                self._say(f"connecting again… ({why})")
            # a line that worked is tried again at once, then slower
            if t0 and time.monotonic() - t0 > 20:
                wait = 1
            end = time.monotonic() + wait
            while time.monotonic() < end and gen == self._gen:
                time.sleep(0.1)
            wait = min(10, wait * 2)

    def _message(self, ws, m):
        if len(m) < 5:
            return
        kind, vid = struct.unpack(">BI", m[:5])
        body = m[5:]
        now = time.time()
        for v in [v for v, w in self._wait.items() if now - w["t"] > LOGIN_S]:
            self.kick(v, "No login.")
        if kind == OPEN:
            if now < self._until:
                self.kick(vid, "Too many wrong passwords. Try again in "
                          f"{int((self._until - now) / 60) + 1} min.")
                return
            nonce = secrets.token_hex(32)
            self._wait[vid] = {"nonce": nonce, "t": now}
            self.text(vid, {"t": "hello", "salt": self.set.d["salt"],
                            "iter": ITER, "nonce": nonce})
        elif kind == CLOSE:
            self._wait.pop(vid, None)
            if vid == self.active:
                self.active = None
                if self._pass:
                    self._pass["t"] = now
                self.on_close(vid)
        elif vid == self.active:
            if kind == TEXT:
                try:
                    d = json.loads(body)
                except ValueError:
                    return
                if isinstance(d, dict):
                    self.on_text(vid, d)
            elif kind == BIN:
                self.on_data(vid, body)
        elif vid in self._wait and kind == TEXT:
            self._login(vid, body, now)

    def _login(self, vid, body, now):
        w = self._wait.pop(vid)
        try:
            d = json.loads(body)
            proof, who = str(d["proof"]), str(d.get("who") or "?")
            token = str(d.get("back") or "")
        except (ValueError, KeyError, TypeError):
            return self.kick(vid, "Login not understood.")
        who = re.sub(r"[^\w .@-]", "", who)[:40] or "?"
        want = hmac.new(bytes.fromhex(self.set.d["key"]),
                        w["nonce"].encode(), "sha256").hexdigest()
        if now < self._until or not hmac.compare_digest(want.encode(),
                                                        proof.encode()):
            self._bad += 1
            self.log(f"WRONG remote password ('{who}', try {self._bad})")
            if self._bad >= TRIES:
                self._bad, self._until = 0, now + PAUSE_S
            return self.kick(vid, "Wrong password.")
        self._bad = 0
        # the user whose line was cut comes back: takes the old place, even
        # when the old connection has not been noticed as dead yet
        pas = self._pass
        back = bool(token and pas and hmac.compare_digest(
            token.encode(), pas["token"].encode()) and (
            self.active is not None or now - pas["t"] < BACK_S))
        if back and self.active is not None:
            self.kick(self.active, "Opened again in another window.", True)
        if self.active is not None:
            return self.kick(vid, "Another user is connected to this "
                             "station.")
        self.active = vid
        self._pass = {"token": secrets.token_urlsafe(24), "t": now}
        self.on_open(vid, who, back)

    def token(self):
        return self._pass["token"] if self._pass else ""

    # -- to the viewer (any thread)
    def _send(self, kind, vid, data):
        ws = self._ws
        if ws is None:
            return False
        try:
            ws.send(2, struct.pack(">BI", kind, vid) + data)
            return True
        except OSError:
            return False

    def text(self, vid, d):
        return self._send(TEXT, vid, json.dumps(d).encode())

    def data(self, vid, b):
        return self._send(BIN, vid, b)

    def kick(self, vid, why, may_return=False):
        self._wait.pop(vid, None)
        if vid == self.active and not may_return:
            self._pass = None
        self._send(CLOSE, vid, why.encode())
        if vid == self.active:
            self.active = None
            self.on_close(vid)


# ---------------------------------------------------------- picture coder
class Coder:
    """Only the parts of the screen that changed are sent, as JPEG."""
    TILE = 96
    QUALITY = {"fast": (1200, 50), "normal": (1400, 72), "sharp": (2600, 90)}

    def __init__(self):
        self.last = None
        self.seq = 0

    def reset(self):
        self.last = None

    def encode(self, img, mode="normal"):
        """BGR picture -> message for the page, or None (nothing changed)."""
        import cv2
        maxw, q = self.QUALITY.get(mode, self.QUALITY["normal"])
        if img.shape[1] > maxw:
            k = maxw / img.shape[1]
            img = cv2.resize(img, (maxw, max(1, int(img.shape[0] * k))),
                             interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        T = self.TILE
        boxes = []
        if self.last is None or self.last.shape != img.shape:
            boxes = [(0, 0, W, H)]
        else:
            diff = cv2.absdiff(img, self.last).max(axis=2) > 6
            changed = 0
            for y in range(0, H, T):
                run = None
                for x in range(0, W + T, T):
                    c = x < W and diff[y:y + T, x:x + T].any()
                    if c:
                        changed += 1
                        run = x if run is None else run
                    elif run is not None:
                        boxes.append((run, y, min(W, x) - run,
                                      min(T, H - y)))
                        run = None
            if not boxes:
                return None
            if changed * T * T > 0.6 * W * H:
                boxes = [(0, 0, W, H)]
        self.seq = (self.seq + 1) & 0xffffffff
        out = [struct.pack(">HHIH", W, H, self.seq, len(boxes))]
        for x, y, w, h in boxes:
            ok, j = cv2.imencode(".jpg", img[y:y + h, x:x + w],
                                 [cv2.IMWRITE_JPEG_QUALITY, q])
            out.append(struct.pack(">HHI", x, y, len(j)) + j.tobytes())
        self.last = img
        return b"".join(out)


# ------------------------------------------------------------- files
class Inbox:
    """Files sent by the remote user: only into remote_files/."""
    MAX = 2 * 1024 ** 3

    def __init__(self, folder="remote_files"):
        self.folder = folder
        self.f = None

    def begin(self, name, size):
        self.cancel()
        name = os.path.basename(str(name).replace("\\", "/"))
        name = re.sub(r"[^\w .()+-]", "_", name).lstrip(". ")[-120:] or "file"
        size = int(size)
        import shutil
        os.makedirs(self.folder, exist_ok=True)
        if not 0 <= size <= self.MAX or \
                size > shutil.disk_usage(self.folder).free - 1e9:
            raise ValueError("file too big, or not enough disk space")
        root, ext = os.path.splitext(name)
        path, k = os.path.join(self.folder, name), 1
        while os.path.exists(path):
            k += 1
            path = os.path.join(self.folder, f"{root}_{k}{ext}")
        self.path, self.left = path, size
        self.f = open(path + ".part", "wb")
        return size == 0 and self._end()

    def add(self, b):
        """True when the file is complete."""
        if self.f is None:
            raise ValueError("no file was announced")
        if len(b) > self.left:
            self.cancel()
            raise ValueError("more data than announced")
        self.f.write(b)
        self.left -= len(b)
        return self.left == 0 and self._end()

    def _end(self):
        self.f.close()
        self.f = None
        os.replace(self.path + ".part", self.path)
        return True

    def cancel(self):
        if self.f is not None:
            self.f.close()
            self.f = None
            try:
                os.remove(self.path + ".part")
            except OSError:
                pass


def write_log(base, text):
    d = os.path.join(base, "comm_logs")
    try:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, time.strftime("remote_%Y-%m-%d.log")),
                  "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S  ") + text + "\n")
    except OSError:
        pass


class Sender:
    """One thread that packs and sends the newest picture only."""

    def __init__(self, link):
        self.link = link
        self.q = queue.Queue(maxsize=1)
        self.coder = Coder()
        self.unacked = 0
        self.sent_at = 0.0
        self.region = None
        threading.Thread(target=self._run, daemon=True).start()

    def free(self):
        """May a new picture be taken?  Waits for the viewer, so a slow
        line gets fewer pictures and never old ones."""
        if self.unacked >= 2 and time.time() - self.sent_at > 15:
            self.unacked = 0
        ws = self.link._ws             # nothing older still in the queue
        return (self.unacked < 2 and self.q.empty()
                and ws is not None and len(ws.out) < 3)

    def fresh(self):
        self.coder.reset()
        self.unacked = 0

    def ack(self):
        self.unacked = max(0, self.unacked - 1)

    def put(self, vid, img, mode, region=None):
        """region: (x, y, w, h) 0..1 when img is only a piece of the
        screen (the user zoomed in)."""
        try:
            self.q.put_nowait((vid, img, mode, region))
        except queue.Full:
            pass

    def _run(self):
        while True:
            vid, img, mode, region = self.q.get()
            try:
                if region != self.region:
                    self.region = region
                    self.coder.reset()
                m = self.coder.encode(img, mode)
                if m and region:           # tell which piece it is
                    n, = struct.unpack(">H", m[8:10])
                    m = (m[:8] + struct.pack(">H4f", n | 0x8000, *region)
                         + m[10:])
                if m and vid == self.link.active:
                    self.unacked += 1
                    self.sent_at = time.time()
                    self.link.data(vid, m)
            except Exception as e:                       # noqa: BLE001
                self.coder.reset()
                print("Remote access picture:", e)
