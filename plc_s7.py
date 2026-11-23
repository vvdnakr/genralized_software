# coding=utf-8
"""
SIEMENS S7 LINK  -  S7comm (ISO-on-TCP, port 102) through python-snap7.

Used by the "Siemens S7 PLC" protocol of the communication engine
(ui_pyqt6_improved.py).  This file has no Qt in it, so it can be tested
alone:   python plc_s7.py 192.168.0.1 DB1.DBW4

SIGNAL TEXT  (what is typed in the communication screens)
---------------------------------------------------------
  address          PLC type        example
  DB1.DBX0.3       BOOL            DB1.DBX0.3=1
  DB1.DBB20        BYTE  0..255    DB1.DBB20=5
  DB1.DBW4         INT   16 bit    DB1.DBW4=1
  DB1.DBD8         DINT  32 bit    DB1.DBD8=100000
  DB1.DBR12        REAL  32 bit    DB1.DBR12=1.5         (also DB1.REAL12)
  DB1.S46.254      STRING[254]     DB1.S46.254=hello     (also DB1.STRING46.254)

  IN  (we watch)   DB1.DBW4=1                fires ONCE when DBW4 becomes 1
                   DB1.DBX0.0                a BOOL: fires when it becomes TRUE
                   DB1.DBW4=1 > DB1.DBW10=1  fires, and writes the ACK at once
  OUT (we write)   DB1.DBW6=1
                   DB1.DBW6=2; DB1.DBW30=1   several writes, in this order
                   DB1.S46.254=              + text: the text goes into the
                                             STRING (a string write is always
                                             the LAST one of a signal - the
                                             rest of the text is its value)

PLC side (TIA Portal, S7-1200 / S7-1500):
  * CPU properties -> Protection & Security -> "Permit access with PUT/GET"
  * every data block used: "Optimized block access" OFF (absolute offsets)
"""
import re
import struct
import threading
from dataclasses import dataclass, field

KINDS = ("X", "B", "W", "D", "R", "S")       # bool byte int dint real string
KIND_NAME = {"X": "BOOL", "B": "BYTE", "W": "INT", "D": "DINT", "R": "REAL",
             "S": "STRING"}
_RE_BOOL = re.compile(r"^DB(\d+)\.DBX(\d+)\.([0-7])$")
_RE_NUM = re.compile(r"^DB(\d+)\.DB([BWD])(\d+)$")
_RE_REAL = re.compile(r"^DB(\d+)\.(?:DBR|REAL)(\d+)$")
_RE_STR = re.compile(r"^DB(\d+)\.(?:S|STRING)(\d+)\.(\d+)$")
_TRUE = {"1", "true", "on", "yes", "high"}
_FALSE = {"0", "false", "off", "no", "low"}

GAP = 32          # read two addresses in one telegram if they are this close
CHUNK = 440       # ... and the block stays below this many bytes


@dataclass(frozen=True)
class Addr:
    db: int
    kind: str                 # one of KINDS
    start: int
    bit: int = 0
    maxlen: int = 0           # STRING only

    @property
    def size(self):
        return {"X": 1, "B": 1, "W": 2, "D": 4, "R": 4}.get(
            self.kind, self.maxlen + 2)

    @property
    def key(self):
        return (self.db, self.kind, self.start, self.bit, self.maxlen)

    @property
    def text(self):
        if self.kind == "X":
            return f"DB{self.db}.DBX{self.start}.{self.bit}"
        if self.kind == "R":
            return f"DB{self.db}.DBR{self.start}"
        if self.kind == "S":
            return f"DB{self.db}.S{self.start}.{self.maxlen}"
        return f"DB{self.db}.DB{self.kind}{self.start}"

    def __str__(self):
        return self.text

    # -- values --------------------------------------------------------------
    def value_from_text(self, txt):
        """Typed value from what the user wrote after '='."""
        if self.kind == "S":
            return txt
        t = str(txt).strip()
        if self.kind == "X":
            low = t.lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            raise ValueError(f"'{t}' is not a BOOL value (use 1 or 0)")
        if self.kind == "R":
            return float(t)
        v = int(t, 0)
        lo, hi = {"B": (0, 255), "W": (-32768, 65535),
                  "D": (-2 ** 31, 2 ** 32 - 1)}[self.kind]
        if not lo <= v <= hi:
            raise ValueError(f"{v} does not fit a {KIND_NAME[self.kind]}")
        return v

    def decode(self, buf, off=0):
        k = self.kind
        if k == "X":
            return bool((buf[off] >> self.bit) & 1)
        if k == "B":
            return int(buf[off])
        if k == "W":
            return struct.unpack(">h", bytes(buf[off:off + 2]))[0]
        if k == "D":
            return struct.unpack(">i", bytes(buf[off:off + 4]))[0]
        if k == "R":
            return struct.unpack(">f", bytes(buf[off:off + 4]))[0]
        n = min(int(buf[off + 1]), self.maxlen)
        return bytes(buf[off + 2:off + 2 + n]).decode("latin-1")

    def encode(self, value):
        """Bytes to write (BOOL is written by S7Link with read-modify-write)."""
        k = self.kind
        if k == "B":
            return bytearray(struct.pack(">B", int(value) & 0xFF))
        if k == "W":
            return bytearray(struct.pack(">H", int(value) & 0xFFFF))
        if k == "D":
            return bytearray(struct.pack(">I", int(value) & 0xFFFFFFFF))
        if k == "R":
            return bytearray(struct.pack(">f", float(value)))
        if k == "S":
            data = str(value).encode("latin-1", "replace")[:self.maxlen]
            return bytearray([self.maxlen, len(data)]) + bytearray(data)
        raise ValueError("BOOL has no byte encoding")

    def same(self, a, b):
        if a is None or b is None:
            return False
        if self.kind == "R":
            return abs(float(a) - float(b)) < 1e-4
        if self.kind == "X":
            return bool(a) == bool(b)
        if self.kind == "S":
            return str(a) == str(b)
        return int(a) == int(b)


def parse_addr(text):
    """'DB1.DBW4' -> Addr.  Raises ValueError for anything else."""
    t = re.sub(r"\s+", "", str(text or "")).upper()
    m = _RE_BOOL.match(t)
    if m:
        return Addr(int(m.group(1)), "X", int(m.group(2)), int(m.group(3)))
    m = _RE_NUM.match(t)
    if m:
        return Addr(int(m.group(1)), m.group(2), int(m.group(3)))
    m = _RE_REAL.match(t)
    if m:
        return Addr(int(m.group(1)), "R", int(m.group(2)))
    m = _RE_STR.match(t)
    if m:
        n = int(m.group(3))
        if not 1 <= n <= 254:
            raise ValueError("a STRING is 1 .. 254 characters long")
        return Addr(int(m.group(1)), "S", int(m.group(2)), maxlen=n)
    raise ValueError(f"'{text}' is not a PLC address (example: DB1.DBW4)")


def parse_writes(text):
    """'DB1.DBW6=2; DB1.DBW30=1' -> [(Addr, value), ...] in order.
    A STRING write takes the whole rest of the text as its value."""
    out = []
    rest = str(text or "").strip()
    while rest:
        i = rest.find("=")
        if i < 0:
            raise ValueError(f"'{rest}' has no '=' (example: DB1.DBW6=1)")
        a = parse_addr(rest[:i])
        rest = rest[i + 1:]
        if a.kind == "S":
            out.append((a, rest))
            break
        j = rest.find(";")
        val, rest = (rest, "") if j < 0 else (rest[:j], rest[j + 1:])
        out.append((a, a.value_from_text(val)))
        rest = rest.strip()
    if not out:
        raise ValueError("nothing to write")
    return out


@dataclass
class Condition:
    """An IN signal: watch `addr`, fire when it becomes `value`."""
    addr: Addr
    value: object
    ack: list = field(default_factory=list)     # [(Addr, value)] written at once

    def matches(self, v):
        return self.addr.same(v, self.value)


def parse_condition(text):
    """'DB1.DBW4=1 > DB1.DBW10=1' -> Condition."""
    t = str(text or "").strip()
    left, _, right = t.partition(">")
    left = left.strip()
    if "=" in left:
        a_txt, v_txt = left.split("=", 1)
        a = parse_addr(a_txt)
        if a.kind == "S":
            value = v_txt
        else:
            value = a.value_from_text(v_txt)
    else:
        a = parse_addr(left)
        if a.kind == "S":
            raise ValueError("a STRING input needs a value: DB1.S0.10=text")
        value = True if a.kind == "X" else 1
    ack = parse_writes(right) if right.strip() else []
    return Condition(a, value, ack)


def plan_reads(addrs):
    """Group addresses into as few block reads as possible.
    Returns [(db, start, size, [Addr, ...])]."""
    by_db = {}
    for a in {a.key: a for a in addrs}.values():
        by_db.setdefault(a.db, []).append(a)
    blocks = []
    for db, lst in sorted(by_db.items()):
        lst.sort(key=lambda a: a.start)
        cur = None
        for a in lst:
            end = a.start + a.size
            if cur is not None and a.start <= cur[1] + GAP \
                    and max(cur[1], end) - cur[0] <= CHUNK:
                cur[1] = max(cur[1], end)
                cur[2].append(a)
            else:
                if cur is not None:
                    blocks.append(cur)
                cur = [a.start, end, [a]]
        if cur is not None:
            blocks.append(cur)
    out = []
    for b in blocks:
        db = b[2][0].db
        out.append((db, b[0], b[1] - b[0], b[2]))
    return out


class S7Link:
    """One snap7 client, shared by the poll thread and the writer thread
    (snap7 itself is not thread safe, so every call holds the lock)."""

    def __init__(self, client_factory=None):
        self._factory = client_factory
        self._cli = None
        self._lock = threading.RLock()
        self.target = ""

    # -- connection ----------------------------------------------------------
    def _new_client(self):
        if self._factory is not None:
            return self._factory()
        try:
            import snap7
        except ImportError:
            raise RuntimeError("python-snap7 is not installed "
                               "(pip install python-snap7)")
        return snap7.client.Client()

    def connect(self, ip, rack=0, slot=1, port=102):
        with self._lock:
            self._drop()
            cli = self._new_client()
            try:
                cli.connect(str(ip), int(rack), int(slot), int(port))
            except TypeError:                      # very old python-snap7
                cli.connect(str(ip), int(rack), int(slot))
            if not cli.get_connected():
                raise ConnectionError(f"no answer from {ip}")
            self._cli = cli
            self.target = f"{ip} rack {rack} slot {slot}"

    def connected(self):
        with self._lock:
            if self._cli is None:
                return False
            try:
                return bool(self._cli.get_connected())
            except Exception:
                return False

    def disconnect(self):
        with self._lock:
            self._drop()

    def _drop(self):
        cli, self._cli = self._cli, None
        if cli is not None:
            try:
                cli.disconnect()
            except Exception:
                pass
            try:
                cli.destroy()
            except Exception:
                pass

    def _client(self):
        if self._cli is None:
            raise ConnectionError("PLC not connected")
        return self._cli

    # -- read / write ----------------------------------------------------------
    def read_many(self, addrs):
        """{addr.key: value} for all addresses, in few telegrams."""
        out = {}
        with self._lock:
            cli = self._client()
            try:
                for db, start, size, members in plan_reads(addrs):
                    buf = cli.db_read(db, start, size)
                    for a in members:
                        out[a.key] = a.decode(buf, a.start - start)
            except Exception:
                self._drop()
                raise
        return out

    def read(self, addr):
        if isinstance(addr, str):
            addr = parse_addr(addr)
        return self.read_many([addr])[addr.key]

    def write(self, addr, value):
        if isinstance(addr, str):
            addr = parse_addr(addr)
        with self._lock:
            cli = self._client()
            try:
                if addr.kind == "X":
                    # read-modify-write of the whole byte: keep the other
                    # bits of that byte in DIFFERENT bytes from bits the PLC
                    # writes, or a PLC change can be overwritten
                    b = bytearray(cli.db_read(addr.db, addr.start, 1))
                    if value:
                        b[0] |= (1 << addr.bit)
                    else:
                        b[0] &= ~(1 << addr.bit) & 0xFF
                    cli.db_write(addr.db, addr.start, b)
                else:
                    cli.db_write(addr.db, addr.start, addr.encode(value))
            except Exception:
                self._drop()
                raise


if __name__ == "__main__":                          # quick test from a shell
    import sys
    if len(sys.argv) < 3:
        print("usage: python plc_s7.py <plc-ip> <address> [value] "
              "[rack] [slot]")
        sys.exit(1)
    ip, a = sys.argv[1], parse_addr(sys.argv[2])
    rack = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    slot = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    link = S7Link()
    link.connect(ip, rack, slot)
    if len(sys.argv) > 3:
        link.write(a, a.value_from_text(sys.argv[3]))
        print("written")
    print(a.text, "=", link.read(a))
    link.disconnect()