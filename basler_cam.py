# coding=utf-8
"""
BASLER CAMERAS  (pypylon)  -  for Camera Setup and the inspection program.

A Basler camera is the same kind of object as the MindVision camera in
camera_calibration.py (a BaseCam):
  * the pylon SDK grabs in its OWN thread and calls us for every picture
    (GrabLoop_ProvidedByInstantCamera); only the newest picture is kept
  * the settings use the SAME names as MindVision (exposure_us, analog_gain,
    rgb_gain, gamma, trigger_mode, ...), so settings sets, scenes, auto
    calibration (Quick) and the inspection hub work unchanged
  * GigE "ace classic" names (ExposureTimeAbs, GainRaw, BalanceRatioAbs ...)
    and USB3 / ace 2 names (ExposureTime, Gain, BalanceRatio ...) are both
    handled: each setting uses the node the camera has, and a setting the
    camera does not have is simply not shown

Install:   pip install pypylon        (the pylon runtime is inside the wheel)
GigE:      give the PC network card a fixed IP in the camera's subnet.  For
           big sensors use jumbo frames: MTU 9000 on the card and
           "Packet size" 8192 in Camera Setup -> Network.
"""
import contextlib
import time

import numpy as np

try:
    from pypylon import pylon, genicam
    HAS_PYLON = True
except Exception:                      # no pylon: Basler cameras are skipped
    pylon = genicam = None
    HAS_PYLON = False

from camera_calibration import BaseCam, CamInfo

# 8-bit formats only (10/12 bit would only cost bandwidth here); Bayer first:
# 1 byte per pixel on the cable, the colour is made on the PC
PIXEL_PREF = ("BayerRG8", "BayerBG8", "BayerGB8", "BayerGR8", "Mono8",
              "BGR8", "RGB8", "BGR8Packed", "RGB8Packed", "YCbCr422_8",
              "YUV422_8", "YUV422Packed")
TRIG_ACT = ["RisingEdge", "FallingEdge", "LevelHigh", "LevelLow", "AnyEdge"]
PORT_NAME = {"BaslerGigE": "GigE", "BaslerUsb": "USB3",
             "BaslerCamEmu": "emulated", "BaslerGTC/Basler/CXP": "CXP"}

# a saved settings set is applied in this order (size first, trigger last)
APPLY_ORDER = ["packet_size", "packet_delay", "roi", "frame_rate",
               "mirror_h", "mirror_v", "ae", "exposure_us", "analog_gain",
               "gamma", "wb_auto", "rgb_gain", "strobe_line", "strobe_source",
               "strobe_invert", "trigger_line", "ext_signal", "ext_jitter_us",
               "trigger_delay_us", "trigger_mode"]


def discover():
    """CamInfo for every Basler camera pylon can see."""
    if not HAS_PYLON:
        return []
    out = []
    try:
        devs = pylon.TlFactory.GetInstance().EnumerateDevices()
    except Exception as e:
        print(f"[camera setup] Basler scan failed: {e}")
        return []
    for i, d in enumerate(devs):
        try:
            cls = d.GetDeviceClass()
            sn = d.GetSerialNumber()
            ip = ""
            if cls == "BaslerGigE":
                try:
                    ip = f"  IP {d.GetIpAddress()}"
                except Exception:
                    pass
            out.append(CamInfo(
                f"basler:{sn}", "basler",
                d.GetFriendlyName() or d.GetModelName(),
                f"Basler  {PORT_NAME.get(cls, cls)}  SN {sn}{ip}", d, i))
        except Exception as e:
            print(f"[camera setup] Basler device skipped: {e}")
    return out


if HAS_PYLON:
    class _Frames(pylon.ImageEventHandler):
        """pylon calls this from its grab thread for every picture."""

        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def OnImageGrabbed(self, camera, grab_result):
            self.owner._on_frame(grab_result)

    class _Removal(pylon.ConfigurationEventHandler):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def OnCameraDeviceRemoved(self, camera):
            self.owner.error = "camera disconnected - check the cable"


class BaslerCam(BaseCam):
    kind = "basler"

    # -- life cycle -----------------------------------------------------------
    def open(self):
        if not HAS_PYLON:
            raise RuntimeError("pypylon is not installed (pip install pypylon)")
        tl = pylon.TlFactory.GetInstance()
        self.cam, last = None, None
        for _ in range(5):                       # a GigE camera just released
            try:                                 # may need a moment
                cam = pylon.InstantCamera(tl.CreateDevice(self.info.dev))
                cam.Open()
                self.cam = cam
                break
            except Exception as e:
                last = e
                time.sleep(0.5)
        if self.cam is None:
            raise last
        try:
            self.nm = self.cam.GetNodeMap()
            self.gige = self.info.dev.GetDeviceClass() == "BaslerGigE"
            self._set("AcquisitionMode", "Continuous")
            self._pick_pixel_format()
            for n in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
                self._set(n, "Off")              # same picture every time
            self._build_caps()
            self._trigger(0)
            self._removal = _Removal(self)
            self.cam.RegisterConfiguration(self._removal,
                                           pylon.RegistrationMode_Append,
                                           pylon.Cleanup_None)
            self._frames = _Frames(self)
            self.cam.RegisterImageEventHandler(self._frames,
                                               pylon.RegistrationMode_ReplaceAll,
                                               pylon.Cleanup_None)
            self.opened = True
            self.params = self._read()
        except Exception:
            self._close_device()                 # never leave it half open
            raise

    def _grab(self):
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly,
                               pylon.GrabLoop_ProvidedByInstantCamera)

    def _start_stream(self):
        self._grab()

    def _stop_stream(self):
        try:
            self.cam.StopGrabbing()
        except Exception:
            pass

    def _close_device(self):
        cam, self.cam = getattr(self, "cam", None), None
        if cam is None:
            return
        for fn in ("StopGrabbing", "Close", "DestroyDevice"):
            try:
                getattr(cam, fn)()
            except Exception:
                pass

    @contextlib.contextmanager
    def _paused(self):
        """Some settings (size, pixel format, user sets) can only change
        while the camera is not grabbing."""
        was = False
        try:
            was = bool(self.cam.IsGrabbing())
        except Exception:
            pass
        if was:
            self.cam.StopGrabbing()
        try:
            yield
        finally:
            if was and self.running:
                self._grab()

    def _on_frame(self, res):
        if not self.running or self.idle:
            return
        try:
            if not res.GrabSucceeded():
                self.error = f"camera error: {res.GetErrorDescription()}"
                return
            self._push(self.conv.Convert(res).GetArray())
        except Exception as e:
            self.error = f"camera error: {e}"

    # -- GenICam nodes ------------------------------------------------------------
    def _node(self, *names):
        """First of `names` the camera has (and offers now), else None."""
        for n in names:
            try:
                node = self.nm.GetNode(n)
            except Exception:
                node = None
            if node is None:
                continue
            try:
                if genicam.IsAvailable(node):
                    return node
            except Exception:
                pass
        return None

    def _has(self, *names):
        return self._node(*names) is not None

    @staticmethod
    def _is_enum(node):
        return hasattr(node, "GetSymbolics")

    def _get(self, *names, default=None):
        node = self._node(*names)
        if node is None:
            return default
        try:
            if not genicam.IsReadable(node):
                return default
            return node.ToString() if self._is_enum(node) else node.GetValue()
        except Exception:
            return default

    def _syms(self, name):
        node = self._node(name)
        try:
            return list(node.GetSymbolics()) if node is not None else []
        except Exception:
            return []

    def _range(self, *names):
        node = self._node(*names)
        try:
            return node.GetMin(), node.GetMax()
        except Exception:
            return None

    def _set(self, names, value):
        """Write a node, clamped to its range.  Returns (ok, message)."""
        if isinstance(names, str):
            names = (names,)
        node = self._node(*names)
        if node is None:
            return False, "not supported by this camera"
        try:
            if not genicam.IsWritable(node):
                return False, "cannot be changed now"
            if self._is_enum(node):
                if str(value) not in node.GetSymbolics():
                    return False, f"'{value}' is not offered by this camera"
                node.FromString(str(value))
            elif hasattr(node, "GetMin"):
                lo, hi = node.GetMin(), node.GetMax()
                if isinstance(lo, int) and not isinstance(lo, bool):
                    v = int(round(min(max(float(value), lo), hi)))
                    try:
                        inc = max(1, int(node.GetInc()))
                    except Exception:
                        inc = 1
                    v = min(hi, lo + (v - lo) // inc * inc)
                else:
                    v = float(min(max(float(value), lo), hi))
                node.SetValue(v)
            else:
                node.SetValue(value)
        except Exception as e:
            return False, str(e)
        return True, "ok"

    def _exec(self, name):
        node = self._node(name)
        if node is None:
            return False, "not supported by this camera"
        try:
            node.Execute()
        except Exception as e:
            return False, str(e)
        return True, "done"

    # -- picture format -----------------------------------------------------------
    def _pick_pixel_format(self):
        node = self._node("PixelFormat")
        cur = self._get("PixelFormat", default="")
        if node is not None and cur not in PIXEL_PREF:
            syms = self._syms("PixelFormat")
            for p in PIXEL_PREF:
                if p in syms:
                    self._set("PixelFormat", p)
                    break
            cur = self._get("PixelFormat", default="")
        self.mono = str(cur).startswith("Mono")
        self.conv = pylon.ImageFormatConverter()
        self.conv.OutputPixelFormat = (pylon.PixelType_Mono8 if self.mono
                                       else pylon.PixelType_BGR8packed)
        self.conv.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    # -- trigger --------------------------------------------------------------------
    def _trig_target(self, others_off=False):
        """Select the frame trigger (others_off: switch the other triggers
        off, so one trigger signal = one picture)."""
        syms = self._syms("TriggerSelector")
        if not syms:
            return None
        target = ("FrameStart" if "FrameStart" in syms else
                  "AcquisitionStart" if "AcquisitionStart" in syms else None)
        for s in ("AcquisitionStart", "FrameBurstStart", "FrameStart"):
            if others_off and s in syms and s != target:
                self._set("TriggerSelector", s)
                self._set("TriggerMode", "Off")
        if target:
            self._set("TriggerSelector", target)
        return target

    def _trigger(self, mode):
        self._trig_target(others_off=True)
        mode = int(mode)
        if mode == 0:
            return self._set("TriggerMode", "Off")
        if mode == 1:
            src = "Software"
        else:
            src = self.params.get("trigger_line") or \
                (self.caps.get("trig_lines") or ["Line1"])[0]
        ok, msg = self._set("TriggerSource", src)
        if not ok:
            return ok, msg
        return self._set("TriggerMode", "On")

    # -- capabilities --------------------------------------------------------------
    def _build_caps(self):
        c = {}
        r = self._range("ExposureTime", "ExposureTimeAbs")
        c["exposure"] = (float(r[0]), float(r[1]), 1.0) if r else \
            (20.0, 1000000.0, 1.0)
        r = self._range("Gain", "GainRaw")
        c["analog_gain"] = (r[0], r[1], 0.1 if isinstance(r[0], float)
                            else 1.0) if r else (0, 0, 1.0)
        self.gain_float = isinstance(c["analog_gain"][0], float)
        r = self._range("BalanceRatio", "BalanceRatioAbs")
        rr = (int(r[0] * 100), int(r[1] * 100)) if r else (0, 400)
        c["rgb"] = (rr, rr, rr)
        r = self._range("Gamma")
        c["gamma"] = (int(r[0] * 100), int(r[1] * 100)) if r else None
        r = self._range("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
        c["frame_rate"] = (0.0, float(r[1])) if r else None
        wmax = self._get("WidthMax", "SensorWidth") or self._get("Width", default=0)
        hmax = self._get("HeightMax", "SensorHeight") or self._get("Height", default=0)
        wmin = (self._range("Width") or (16, 0))[0]
        hmin = (self._range("Height") or (16, 0))[0]
        c["max_size"] = (int(wmax), int(hmax))
        c["min_size"] = (int(wmin), int(hmin))
        c["mono"] = self.mono
        c["trig_lines"] = [s for s in self._syms("TriggerSource")
                           if s.startswith("Line")]
        c["trig_act"] = [a for a in TRIG_ACT
                         if a in self._syms("TriggerActivation")]
        lines, outs = self._syms("LineSelector"), []
        for ln in lines:
            if self._set("LineSelector", ln)[0] and \
                    self._get("LineMode") == "Output":
                outs.append(ln)
        c["lines"], c["out_lines"] = lines, outs
        c["out_sources"] = []
        if outs:
            self._set("LineSelector", outs[0])
            c["out_sources"] = self._syms("LineSource")
        r = self._range("GevSCPSPacketSize")
        c["packet_size"] = (int(r[0]), int(r[1])) if r else None
        r = self._range("GevSCPD")
        c["packet_delay"] = (int(r[0]), int(r[1])) if r else None
        c["user_sets"] = [s for s in self._syms("UserSetSelector")
                          if s.startswith("UserSet")]
        self.caps = c

    # -- settings ----------------------------------------------------------------------
    def _apply(self, name, v):
        S = self._set
        if name == "ae":
            return S("ExposureAuto", "Continuous" if v else "Off")
        if name == "exposure_us":
            return S(("ExposureTime", "ExposureTimeAbs"), float(v))
        if name == "analog_gain":
            S("GainAuto", "Off")
            return S(("Gain", "GainRaw"), v)
        if name == "gamma":
            S("GammaEnable", True)
            S("GammaSelector", "User")
            return S("Gamma", float(v) / 100.0)
        if name == "wb_auto":
            return S("BalanceWhiteAuto", "Continuous" if v else "Off")
        if name == "rgb_gain":
            S("BalanceWhiteAuto", "Off")
            for ch, val in zip(("Red", "Green", "Blue"), v):
                if not S("BalanceRatioSelector", ch)[0]:
                    return False, "colour gains not supported"
                ok, msg = S(("BalanceRatio", "BalanceRatioAbs"),
                            float(val) / 100.0)
                if not ok:
                    return ok, msg
            return True, "ok"
        if name == "mirror_h":
            return S("ReverseX", bool(v))
        if name == "mirror_v":
            return S("ReverseY", bool(v))
        if name == "trigger_mode":
            return self._trigger(v)
        if name == "trigger_line":
            self.params["trigger_line"] = v
            if int(self.params.get("trigger_mode", 0)) == 2:
                self._trig_target()
                return S("TriggerSource", v)
            return True, "ok"
        if name == "ext_signal":
            if not 0 <= int(v) < len(TRIG_ACT):
                return False, "value not valid"
            self._trig_target()
            return S("TriggerActivation", TRIG_ACT[int(v)])
        if name == "trigger_delay_us":
            self._trig_target()
            return S(("TriggerDelay", "TriggerDelayAbs"), float(v))
        if name == "ext_jitter_us":
            line = self.params.get("trigger_line") or \
                (self.caps.get("trig_lines") or ["Line1"])[0]
            S("LineSelector", line)
            return S(("LineDebouncerTime", "LineDebouncerTimeAbs"), float(v))
        if name == "strobe_line":
            self.params["strobe_line"] = v
            return S("LineSelector", v)
        if name in ("strobe_source", "strobe_invert"):
            line = self.params.get("strobe_line") or \
                (self.caps.get("out_lines") or [None])[0]
            if not line:
                return False, "this camera has no output line"
            S("LineSelector", line)
            if name == "strobe_source":
                return S("LineSource", v)
            return S("LineInverter", bool(v))
        if name == "frame_rate":
            if not float(v):
                return S("AcquisitionFrameRateEnable", False)
            S("AcquisitionFrameRateEnable", True)
            return S(("AcquisitionFrameRate", "AcquisitionFrameRateAbs"),
                     float(v))
        if name == "roi":
            x, y, w, h = [int(t) for t in v]
            with self._paused():
                S("OffsetX", 0)
                S("OffsetY", 0)
                ok1, m1 = S("Width", w)
                ok2, m2 = S("Height", h)
                S("OffsetX", x)
                S("OffsetY", y)
            return (ok1 and ok2), (m1 if not ok1 else m2)
        if name == "packet_size":
            with self._paused():
                return S("GevSCPSPacketSize", int(v))
        if name == "packet_delay":
            return S("GevSCPD", int(v))
        return False, f"unknown setting '{name}'"

    def apply_params(self, params):
        bad = []
        rank = {k: i for i, k in enumerate(APPLY_ORDER)}
        for k, v in sorted(params.items(),
                           key=lambda kv: rank.get(kv[0], len(rank))):
            if k == "wb_once":
                continue
            ok, msg = self.set(k, v)
            if not ok and msg != "not supported by this camera":
                bad.append(f"{k}: {msg}")
        return bad

    def _read(self):
        p = {}
        G = self._get

        def put(name, fn):
            try:
                val = fn()
                if val is not None:
                    p[name] = val
            except Exception:
                pass
        put("ae", lambda: G("ExposureAuto") == "Continuous"
            if self._has("ExposureAuto") else None)
        put("exposure_us", lambda: float(G("ExposureTime", "ExposureTimeAbs")))
        put("analog_gain", lambda: (round(float(G("Gain")), 2)
                                    if self.gain_float else int(G("GainRaw"))))
        if self.caps.get("gamma"):
            put("gamma", lambda: int(round(float(G("Gamma")) * 100)))
        put("wb_auto", lambda: G("BalanceWhiteAuto") == "Continuous"
            if self._has("BalanceWhiteAuto") else None)
        if not self.mono and self._has("BalanceRatioSelector"):
            def rgb():
                out = []
                for ch in ("Red", "Green", "Blue"):
                    self._set("BalanceRatioSelector", ch)
                    out.append(int(round(float(G("BalanceRatio",
                                                  "BalanceRatioAbs")) * 100)))
                return out
            put("rgb_gain", rgb)
        put("mirror_h", lambda: bool(G("ReverseX"))
            if self._has("ReverseX") else None)
        put("mirror_v", lambda: bool(G("ReverseY"))
            if self._has("ReverseY") else None)
        if self._trig_target() is not None or self._has("TriggerMode"):
            src = G("TriggerSource", default="")
            on = G("TriggerMode") == "On"
            p["trigger_mode"] = 0 if not on else (1 if str(src).startswith(
                "Software") else 2)
            if str(src).startswith("Line"):
                p["trigger_line"] = src
            put("trigger_delay_us", lambda: float(G("TriggerDelay",
                                                    "TriggerDelayAbs")))
            act = G("TriggerActivation")
            if act in TRIG_ACT:
                p["ext_signal"] = TRIG_ACT.index(act)
        else:
            p["trigger_mode"] = 0
        p.setdefault("trigger_line", self.params.get("trigger_line") or
                     (self.caps.get("trig_lines") or [""])[0])
        if p["trigger_line"] and self._has("LineDebouncerTime",
                                           "LineDebouncerTimeAbs"):
            self._set("LineSelector", p["trigger_line"])
            put("ext_jitter_us", lambda: float(G("LineDebouncerTime",
                                                 "LineDebouncerTimeAbs")))
        if self.caps.get("frame_rate"):
            put("frame_rate", lambda: float(G(
                "AcquisitionFrameRate", "AcquisitionFrameRateAbs"))
                if G("AcquisitionFrameRateEnable") else 0.0)
        put("roi", lambda: [int(G("OffsetX", default=0)),
                            int(G("OffsetY", default=0)),
                            int(G("Width")), int(G("Height"))])
        if self.caps.get("packet_size"):
            put("packet_size", lambda: int(G("GevSCPSPacketSize")))
        if self.caps.get("packet_delay"):
            put("packet_delay", lambda: int(G("GevSCPD")))
        outs = self.caps.get("out_lines") or []
        if outs:
            line = self.params.get("strobe_line") or outs[0]
            p["strobe_line"] = line
            self._set("LineSelector", line)
            put("strobe_source", lambda: G("LineSource"))
            put("strobe_invert", lambda: bool(G("LineInverter"))
                if self._has("LineInverter") else None)
        return p

    def read_params(self):
        with self._sdk:
            self.params.update(self._read())
        return dict(self.params)

    # -- buttons ------------------------------------------------------------------------
    def action(self, name):
        try:
            with self._sdk:
                if name == "wb_once":
                    if self.mono:
                        return False, "black and white camera"
                    return self._set("BalanceWhiteAuto", "Once")
                if name == "soft_trigger":
                    return self._exec("TriggerSoftware")
                if name == "read_inputs":
                    out = []
                    for ln in self.caps.get("lines", []):
                        if self._set("LineSelector", ln)[0]:
                            out.append(f"{ln}={int(bool(self._get('LineStatus')))}")
                    return True, "  ".join(out) or "no lines"
                m = name.rsplit("_", 1)
                if m[0] in ("save_group", "load_group", "boot_group"):
                    us = f"UserSet{int(m[1]) + 1}"
                    ok, msg = self._set("UserSetSelector", us)
                    if not ok:
                        return ok, msg
                    if m[0] == "save_group":
                        return self._exec("UserSetSave")
                    if m[0] == "boot_group":
                        return self._set(("UserSetDefault",
                                          "UserSetDefaultSelector"), us)
                    with self._paused():
                        ok, msg = self._exec("UserSetLoad")
                        self._pick_pixel_format()
                    self.params = self._read()
                    return ok, msg
                return False, "unknown action"
        except Exception as e:
            return False, str(e)

    def factory_reset(self):
        try:
            with self._sdk:
                with self._paused():
                    ok, msg = self._set("UserSetSelector", "Default")
                    if ok:
                        ok, msg = self._exec("UserSetLoad")
                    self._pick_pixel_format()
                    for n in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
                        self._set(n, "Off")
                    self._trigger(0)
                self.params = self._read()
        except Exception as e:
            return False, str(e)
        return ok, ("camera is back to its factory settings" if ok else msg)

    # -- auto calibration (Quick: exposure x gain) -----------------------------------
    def autocal_plan(self):
        lo, hi = self.caps["exposure"][:2]
        lo, hi = max(lo, 100.0), min(hi, 80000.0)
        if hi <= lo:
            return {}, [], ()
        exps = [float(round(x)) for x in np.geomspace(lo, hi, 9)]
        g0, g1 = self.caps["analog_gain"][:2]
        rnd = (lambda g: round(g, 1)) if self.gain_float else int
        gains = sorted({rnd(g0), rnd(g0 + (g1 - g0) * 0.2),
                        rnd(g0 + (g1 - g0) * 0.45)})
        cands = [{"exposure_us": e, "analog_gain": g}
                 for g in gains for e in exps]
        return {"ae": False, "trigger_mode": 0}, cands, \
            ("exposure_us", "analog_gain")

    def adv_caps(self):
        return None            # Advanced needs contrast / sharpness controls

    # -- what Camera Setup shows ---------------------------------------------------------
    def specs(self):
        c, H = self.caps, self._has
        T = {}
        ex = c["exposure"]
        img = []
        if H("ExposureAuto"):
            img.append(dict(kind="check", name="ae", label="Auto exposure",
                            tip="The camera chooses the exposure time."))
        img.append(dict(kind="slider", name="exposure_us",
                        label="Exposure time", range=(ex[0], ex[1]), step=1.0,
                        unit="us", log=True,
                        tip="How long the sensor collects light."))
        g = c["analog_gain"]
        if g[1] > g[0]:
            img.append(dict(kind="slider", name="analog_gain",
                            label="Gain" + (" (dB)" if self.gain_float else ""),
                            range=(g[0], g[1]), step=g[2],
                            tip="More gain = brighter but noisier."))
        if c.get("gamma"):
            img.append(dict(kind="slider", name="gamma",
                            label="Gamma (100 = 1.0)", range=c["gamma"],
                            step=1))
        T["Image"] = img
        if not self.mono and H("BalanceWhiteAuto", "BalanceRatioSelector"):
            col = []
            if H("BalanceWhiteAuto"):
                col += [dict(kind="check", name="wb_auto",
                             label="Automatic white balance"),
                        dict(kind="button", name="wb_once",
                             label="White balance once (point at a white / "
                                   "grey part)")]
            if H("BalanceRatioSelector"):
                col.append(dict(kind="slider3", name="rgb_gain",
                                label="Colour gain (100 = 1.0)",
                                range=c["rgb"],
                                labels=("Red", "Green", "Blue")))
            T["Colour"] = col
        trg = [dict(kind="combo", name="trigger_mode", label="Trigger mode",
                    options=[(0, "Free running (live)"),
                             (1, "Software trigger"),
                             (2, "Hardware trigger (signal on an input line)")],
                    tip="Free running = always live.  Hardware = one picture "
                        "for every signal on the trigger input."),
               dict(kind="button", name="soft_trigger",
                    label="Take one picture now (software trigger)")]
        if c["trig_lines"]:
            trg.append(dict(kind="combo", name="trigger_line",
                            label="Trigger input line",
                            options=[(s, s) for s in c["trig_lines"]]))
        if c["trig_act"]:
            trg.append(dict(kind="combo", name="ext_signal",
                            label="Trigger signal",
                            options=[(TRIG_ACT.index(a), {
                                "RisingEdge": "Rising edge",
                                "FallingEdge": "Falling edge",
                                "LevelHigh": "High level",
                                "LevelLow": "Low level",
                                "AnyEdge": "Both edges"}[a])
                                for a in c["trig_act"]]))
        if H("TriggerDelay", "TriggerDelayAbs"):
            trg.append(dict(kind="spin", name="trigger_delay_us",
                            label="Delay after trigger", range=(0, 1000000),
                            step=100, unit="us"))
        if H("LineDebouncerTime", "LineDebouncerTimeAbs"):
            trg.append(dict(kind="spin", name="ext_jitter_us",
                            label="Signal jitter filter", range=(0, 20000),
                            step=10, unit="us",
                            tip="Ignores very short bounces on the input."))
        T["Trigger"] = trg
        io = []
        if c["out_lines"]:
            io.append(dict(kind="combo", name="strobe_line",
                           label="Output line",
                           options=[(s, s) for s in c["out_lines"]]))
            if c["out_sources"]:
                io.append(dict(kind="combo", name="strobe_source",
                               label="Output signal (ExposureActive = flash "
                                     "with the exposure)",
                               options=[(s, s) for s in c["out_sources"]]))
            if H("LineInverter"):
                io.append(dict(kind="check", name="strobe_invert",
                               label="Invert the output"))
        if c["lines"]:
            io.append(dict(kind="button", name="read_inputs",
                           label="Read the lines now", show_result=True))
        if io:
            T["Strobe / IO"] = io
        pic = [dict(kind="roi", name="roi", label="Picture area (ROI)",
                    range=c["max_size"], minsize=c["min_size"])]
        if c.get("frame_rate"):
            pic.append(dict(kind="spin", name="frame_rate",
                            label="Frame rate limit (0 = as fast as possible)",
                            range=c["frame_rate"], step=1.0, unit="fps"))
        if H("ReverseX"):
            pic.append(dict(kind="check", name="mirror_h",
                            label="Mirror left-right"))
        if H("ReverseY"):
            pic.append(dict(kind="check", name="mirror_v",
                            label="Mirror up-down"))
        T["Picture"] = pic
        if c.get("packet_size") or c.get("packet_delay"):
            net = []
            if c.get("packet_size"):
                net.append(dict(
                    kind="spin", name="packet_size", label="Packet size",
                    range=c["packet_size"], step=4, unit="bytes",
                    tip="1500 = normal network card.  8192 needs jumbo "
                        "frames (MTU 9000) on the PC network card."))
            if c.get("packet_delay"):
                net.append(dict(
                    kind="spin", name="packet_delay",
                    label="Inter-packet delay", range=c["packet_delay"],
                    step=100, unit="ticks",
                    tip="Raise it only when pictures arrive broken (several "
                        "cameras on one card).  Large values make every "
                        "picture slower."))
            T["Network"] = net
        us = c.get("user_sets") or []
        if us:
            T["Save"] = (
                [dict(kind="button", name=f"save_group_{i}",
                      label=f"Store in camera - {s}") for i, s in enumerate(us)]
                + [dict(kind="button", name=f"load_group_{i}",
                        label=f"Load from camera - {s}")
                   for i, s in enumerate(us)]
                + ([dict(kind="button", name=f"boot_group_{i}",
                         label=f"Use {s} at power on")
                    for i, s in enumerate(us)]
                   if self._has("UserSetDefault", "UserSetDefaultSelector")
                   else []))
        return T


# ============================================================================
# GigE IP SETUP  -  find Basler GigE cameras by their MAC address (also the
# ones whose IP does not fit the PC network port, which a normal scan cannot
# open) and give them an IP address:
#   * temporary IP  (Force IP)      until the camera loses power
#   * fixed IP      (persistent)    stored in the camera
#   * DHCP / Auto IP
# Works alone too:   python basler_cam.py
# ============================================================================
import ipaddress


def _gige_tl():
    """pylon's GigE transport layer (or None)."""
    if not HAS_PYLON:
        return None
    f = pylon.TlFactory.GetInstance()
    try:
        for info in f.EnumerateTls():
            if info.GetDeviceClass() == "BaslerGigE":
                return f.CreateTl(info)
    except Exception:
        pass
    try:
        return f.CreateTl("BaslerGigE")
    except Exception:
        return None


def mac_text(mac):
    m = "".join(c for c in str(mac) if c.isalnum()).upper()
    return ":".join(m[i:i + 2] for i in range(0, len(m), 2)) if len(m) == 12 \
        else str(mac)


def _subnet_ok(ip, mask, port_ip):
    """Is `ip` in the same network as the PC port `port_ip`?"""
    try:
        net = ipaddress.IPv4Network(f"{port_ip}/{mask}", strict=False)
        return ipaddress.IPv4Address(ip) in net and ip != port_ip
    except ValueError:
        return None


def gige_scan():
    """Every Basler GigE camera on every network port, reachable or not.
    Returns a list of dicts (mac, ip, mask, gw, port, name, model, sn, ok,
    mode)."""
    tl = _gige_tl()
    if tl is None:
        raise RuntimeError("pypylon is not installed or has no GigE support "
                           "(pip install pypylon)")
    try:
        devs = tl.EnumerateAllDevices()
        if isinstance(devs, int):                 # C++ style signature
            lst = pylon.DeviceInfoList_t()
            tl.EnumerateAllDevices(lst)
            devs = lst
    except TypeError:
        lst = pylon.DeviceInfoList_t()
        tl.EnumerateAllDevices(lst)
        devs = lst

    def g(d, fn, default=""):
        try:
            return str(getattr(d, fn)())
        except Exception:
            return default
    out = []
    for d in devs:
        c = {"mac": g(d, "GetMacAddress"), "ip": g(d, "GetIpAddress"),
             "mask": g(d, "GetSubnetMask", "255.255.255.0"),
             "gw": g(d, "GetDefaultGateway", "0.0.0.0"),
             "port": g(d, "GetInterface"),
             "name": g(d, "GetUserDefinedName"),
             "model": g(d, "GetModelName"), "sn": g(d, "GetSerialNumber")}
        c["ok"] = _subnet_ok(c["ip"], c["mask"], c["port"]) \
            if c["port"] not in ("", "0.0.0.0") else None
        mode = "?"
        for fn, txt in (("IsPersistentIpActive", "fixed"),
                        ("IsDhcpActive", "DHCP"),
                        ("IsAutoIpActive", "Auto IP")):
            try:
                if getattr(d, fn)():
                    mode = txt
                    break
            except Exception:
                pass
        c["mode"] = mode
        out.append(c)
    return out


def suggest_ip(cam, all_cams=()):
    """A free address in the PC port's network: x.x.x.100, .101, ..."""
    port = cam.get("port", "")
    try:
        net = ipaddress.IPv4Network(f"{port}/24", strict=False)
    except ValueError:
        return ""
    used = {c.get("ip") for c in all_cams} | {port}
    for host in range(100, 250):
        ip = str(net.network_address + host)
        if ip not in used:
            return ip
    return ""


def force_ip(mac, ip, mask="255.255.255.0", gw="0.0.0.0"):
    """Temporary IP (until the camera loses power).  Works even when the
    camera's IP does not fit the PC: the command goes by MAC address."""
    _check_ip(ip, mask, gw)
    tl = _gige_tl()
    if tl is None:
        raise RuntimeError("pylon GigE support not available")
    tl.ForceIp(str(mac), ip, mask, gw)


def set_fixed_ip(mac, ip, mask="255.255.255.0", gw="0.0.0.0", name=""):
    """Store a fixed (persistent) IP in the camera and use it now."""
    _check_ip(ip, mask, gw)
    tl = _gige_tl()
    if tl is None:
        raise RuntimeError("pylon GigE support not available")
    ok = tl.BroadcastIpConfiguration(str(mac), True, False, ip, mask, gw,
                                     str(name))
    if ok is False:
        raise RuntimeError("the camera did not accept the new IP setting")
    tl.ForceIp(str(mac), ip, mask, gw)             # ... and use it right now


def set_dhcp(mac, name=""):
    """Camera takes its IP from a DHCP server, else Auto IP (169.254.x.x)."""
    tl = _gige_tl()
    if tl is None:
        raise RuntimeError("pylon GigE support not available")
    tl.BroadcastIpConfiguration(str(mac), False, True, "0.0.0.0", "0.0.0.0",
                                "0.0.0.0", str(name))
    try:
        tl.RestartIpConfiguration(str(mac))
    except Exception:
        pass


def _check_ip(ip, mask, gw):
    try:
        ipaddress.IPv4Address(ip)
        ipaddress.IPv4Network(f"0.0.0.0/{mask}")
        ipaddress.IPv4Address(gw or "0.0.0.0")
    except ValueError as e:
        raise ValueError(f"not a valid address: {e}")
    if ip.endswith(".0") or ip.endswith(".255"):
        raise ValueError(f"{ip} is a network / broadcast address")


def ip_setup_dialog(parent=None):
    """The Basler IP setup window (modal).  Close every Basler camera of the
    program before opening it."""
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                 QPushButton, QTreeWidget, QTreeWidgetItem,
                                 QLineEdit, QGridLayout, QHeaderView,
                                 QMessageBox)

    dlg = QDialog(parent)
    dlg.setWindowTitle("Basler IP setup")
    dlg.resize(900, 560)
    lay = QVBoxLayout(dlg)
    head = QLabel("Basler GigE cameras on every network port of this PC - "
                  "also the ones whose IP address does not fit the port "
                  "(those cannot be opened until they get a new IP).")
    head.setWordWrap(True)
    lay.addWidget(head)
    tree = QTreeWidget()
    tree.setHeaderLabels(["Camera", "MAC address", "IP now", "Mask", "IP mode",
                          "PC port", "State"])
    tree.setRootIsDecorated(False)
    tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    lay.addWidget(tree, stretch=1)
    msg = QLabel("")
    msg.setWordWrap(True)
    lay.addWidget(msg)

    g = QGridLayout()
    e_ip, e_mask, e_gw, e_name = (QLineEdit(), QLineEdit("255.255.255.0"),
                                  QLineEdit("0.0.0.0"), QLineEdit())
    for i, (lab, w) in enumerate((("New IP", e_ip), ("Subnet mask", e_mask),
                                  ("Gateway", e_gw),
                                  ("Name (optional)", e_name))):
        g.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
        g.addWidget(w, i // 2, (i % 2) * 2 + 1)
    lay.addLayout(g)
    row = QHBoxLayout()
    b_scan = QPushButton("Scan")
    b_sug = QPushButton("Suggest a free IP")
    b_tmp = QPushButton("Set temporary IP")
    b_tmp.setToolTip("Until the camera loses power.  Good for a quick test.")
    b_fix = QPushButton("Save fixed IP in camera")
    b_fix.setToolTip("Stored in the camera: it keeps this IP after a power "
                     "cycle.  Use this for production.")
    b_dhcp = QPushButton("Use DHCP / Auto IP")
    b_close = QPushButton("Close")
    for b in (b_scan, b_sug, b_tmp, b_fix, b_dhcp):
        row.addWidget(b)
    row.addStretch()
    row.addWidget(b_close)
    lay.addLayout(row)
    hint = QLabel("The PC port itself needs a fixed IP first (e.g. "
                  "172.17.21.1 / 255.255.255.0).  Then give each camera an "
                  "address in the same network (e.g. 172.17.21.12).  "
                  "One camera per PC port, or a switch on one port.")
    hint.setWordWrap(True)
    hint.setStyleSheet("color: gray; font-size: 8pt;")
    lay.addWidget(hint)
    state = {"cams": []}

    def say(text, good=False):
        msg.setStyleSheet(f"color: {'#2f9e44' if good else '#e8590c'};")
        msg.setText(text)

    def cur():
        it = tree.currentItem()
        if it is None:
            say("Select a camera in the list first.")
            return None
        return state["cams"][it.data(0, Qt.ItemDataRole.UserRole)]

    def scan():
        tree.clear()
        try:
            cams = gige_scan()
        except Exception as e:
            state["cams"] = []
            say(str(e))
            return
        state["cams"] = cams
        for i, c in enumerate(cams):
            st = ("OK - can be opened" if c["ok"] else
                  "IP does not fit the PC port - give it a new IP"
                  if c["ok"] is False else
                  "the PC port has no IP - set the PC IP first")
            it = QTreeWidgetItem([
                f"{c['name'] or c['model']}  (SN {c['sn']})",
                mac_text(c["mac"]), c["ip"], c["mask"], c["mode"],
                c["port"] or "?", st])
            it.setData(0, Qt.ItemDataRole.UserRole, i)
            it.setForeground(6, Qt.GlobalColor.darkGreen if c["ok"]
                             else Qt.GlobalColor.red)
            tree.addTopLevelItem(it)
        if cams:
            tree.setCurrentItem(tree.topLevelItem(0))
            bad = sum(1 for c in cams if not c["ok"])
            say(f"{len(cams)} camera(s) found" +
                (f", {bad} need a new IP." if bad else " - all OK."),
                good=not bad)
        else:
            say("No Basler GigE camera found.  Check the cable and the "
                "camera power (PoE or 12 V), and that the PC port is up.")

    def picked():
        c = cur()
        if c is None:
            return
        e_name.setText(c["name"])
        if c["ok"]:
            e_ip.setText(c["ip"])
            e_mask.setText(c["mask"])
        else:
            e_ip.setText(suggest_ip(c, state["cams"]))
            e_mask.setText("255.255.255.0")

    def suggest():
        c = cur()
        if c is not None:
            ip = suggest_ip(c, state["cams"])
            e_ip.setText(ip)
            if not ip:
                say("The PC port has no IP address - set it first.")

    def run(fn, what):
        c = cur()
        if c is None:
            return
        try:
            fn(c)
        except Exception as e:
            say(f"{what} failed: {e}")
            return
        say(f"{what}: done.  Scanning again...", good=True)
        QTimer.singleShot(2500, scan)        # the camera needs a moment

    def tmp():
        run(lambda c: force_ip(c["mac"], e_ip.text().strip(),
                               e_mask.text().strip(),
                               e_gw.text().strip() or "0.0.0.0"),
            "Temporary IP")

    def fix():
        c = cur()
        if c is None:
            return
        ip = e_ip.text().strip()
        if QMessageBox.question(
                dlg, "Save fixed IP",
                f"Store {ip} in camera {c['model']} (SN {c['sn']})?\n\n"
                "It keeps this address after a power cycle.") \
                != QMessageBox.StandardButton.Yes:
            return
        run(lambda c: set_fixed_ip(c["mac"], ip, e_mask.text().strip(),
                                   e_gw.text().strip() or "0.0.0.0",
                                   e_name.text().strip()), "Fixed IP")

    def dhcp():
        run(lambda c: set_dhcp(c["mac"], e_name.text().strip()),
            "DHCP / Auto IP")

    b_scan.clicked.connect(scan)
    b_sug.clicked.connect(suggest)
    b_tmp.clicked.connect(tmp)
    b_fix.clicked.connect(fix)
    b_dhcp.clicked.connect(dhcp)
    b_close.clicked.connect(dlg.accept)
    tree.itemSelectionChanged.connect(picked)
    QTimer.singleShot(50, scan)
    dlg.exec()


if __name__ == "__main__":
    import sys
    from PyQt6.QtWidgets import QApplication
    _app = QApplication(sys.argv)
    ip_setup_dialog()