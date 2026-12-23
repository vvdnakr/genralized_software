"""
worker_link.py  -  talk to an own Python process over its pipes (no Qt).

Program:      link = Link([script, args...], {"ENV": "1"})
              answer = link.ask(question, limit_s)
Own process:  serve(function)      question -> answer, until the program ends

Only plain values and numpy arrays should be sent: a class made in the
script that is started ("__main__" there) cannot be read by the program.
"""
import atexit
import os
import pickle
import struct
import subprocess
import sys
import threading

HELLO = b"\x00vision-suite-worker\x00"


def _send(f, obj):
    b = pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def _recv(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError("the process stopped")
    n = struct.unpack("<Q", head)[0]
    b = f.read(n)
    if len(b) < n:
        raise EOFError("the process stopped")
    return pickle.loads(b)


class Link:
    """Not thread-safe: the caller asks one question at a time."""

    def __init__(self, args, env=None):
        self.cmd = [sys.executable] + list(args)
        self.env = env or {}
        self.p = None
        atexit.register(self.stop)

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def start(self):
        """OSError / EOFError when it does not start."""
        if self.alive():
            return
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        p = None
        try:
            p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE,
                                 env=dict(os.environ, **self.env), **kw)
            for f in (p.stdin, p.stdout):         # big pictures in one go
                try:
                    import fcntl
                    fcntl.fcntl(f.fileno(), 1031, 1 << 20)  # F_SETPIPE_SZ
                except (ImportError, OSError):
                    pass
            seen = b""                   # anything printed before is skipped
            while not seen.endswith(HELLO):
                c = p.stdout.read(1)
                if not c:
                    raise EOFError("it ended at once")
                seen = (seen + c)[-len(HELLO):]
            self.p = p                   # ready: only now it can be asked
        except (OSError, EOFError):
            self.p = p
            self.stop()
            raise

    def ask(self, msg, limit=None):
        """RuntimeError = the question failed there (its text);
        OSError / EOFError = the process stopped (or took > limit s)."""
        self.start()
        timer = None
        if limit:
            timer = threading.Timer(limit, self.p.kill)
            timer.daemon = True
            timer.start()
        try:
            _send(self.p.stdin, msg)
            ok, res = _recv(self.p.stdout)
        except (OSError, EOFError):
            self.stop()
            raise
        finally:
            if timer:
                timer.cancel()
        if not ok:
            raise RuntimeError(res)
        return res

    def stop(self):
        p, self.p = self.p, None
        if p is None:
            return
        try:
            p.kill()
            p.wait(5)
        except (OSError, subprocess.SubprocessError):
            pass
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass


def serve(answer):
    """Runs in the own process until the program closes the pipe."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    out = os.fdopen(os.dup(1), "wb")      # libraries may print: not in here
    os.dup2(2, 1)
    inp = sys.stdin.buffer
    out.write(HELLO)
    out.flush()
    while True:
        try:
            msg = _recv(inp)
        except EOFError:
            return
        try:
            ans = (True, answer(msg))
        except Exception as e:                       # noqa: BLE001
            ans = (False, str(e) or type(e).__name__)
        try:
            _send(out, ans)
        except OSError:
            return
