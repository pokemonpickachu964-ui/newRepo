"""Desktop screen capture for the overlay application.

Windows: uses the Win32 GDI desktop API (BitBlt / PrintWindow) through ctypes,
which is dependency-free and works for a transparent always-on-top overlay.

Cross-platform fallback: a synthetic/test source so the pipeline can be exercised
and unit-tested on non-Windows development machines.

This module only READS pixels from the screen. It never opens the game process,
never reads game memory and never injects anything.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

IS_WINDOWS = sys.platform.startswith("win")


@dataclass
class CaptureRegion:
    left: int
    top: int
    width: int
    height: int

    def to_dict(self) -> dict:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


class ScreenCaptureError(RuntimeError):
    pass


class ScreenCapture:
    """Grabs the desktop (or a region) as BGR numpy arrays."""

    def __init__(self, region: Optional[CaptureRegion] = None, backend: str = "auto"):
        self.region = region
        self.backend = backend
        self._impl = None
        self.last_error: str = ""
        self.frames_captured = 0
        self.last_capture_ms = 0.0
        self._init_backend()

    # ------------------------------------------------------------------
    def _init_backend(self) -> None:
        if self.backend in ("auto", "win32") and IS_WINDOWS:
            self._impl = _Win32Capture()
            self.backend = "win32"
            return
        if self.backend in ("auto", "mss"):
            try:
                import mss  # type: ignore
                self._impl = _MssCapture()
                self.backend = "mss"
                return
            except Exception:
                pass
        if self.backend in ("auto", "win32") and not IS_WINDOWS:
            # On non-Windows development machines fall back to a test source so
            # the pipeline remains testable. The real app always uses Win32.
            self._impl = _SyntheticCapture()
            self.backend = "synthetic"
            return
        if self.backend == "synthetic":
            self._impl = _SyntheticCapture()
            return
        raise ScreenCaptureError(
            f"Screen capture backend '{self.backend}' is unavailable on this platform.")

    # ------------------------------------------------------------------
    def set_region(self, region: Optional[CaptureRegion]) -> None:
        self.region = region

    def grab(self):
        """Return a BGR numpy array of the region (or the whole screen)."""
        t0 = time.perf_counter()
        try:
            frame = self._impl.grab(self.region)
        except Exception as exc:
            self.last_error = str(exc)
            raise ScreenCaptureError(
                f"Screen capture failed: {exc}. Check that the overlay has "
                "permission to capture the desktop and that the region is on screen.") from exc
        self.last_capture_ms = (time.perf_counter() - t0) * 1000.0
        self.frames_captured += 1
        self.last_error = ""
        return frame

    def screen_size(self) -> Tuple[int, int]:
        return self._impl.screen_size()

    @property
    def available(self) -> bool:
        return self._impl is not None and not self.last_error

    def close(self) -> None:
        try:
            self._impl.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
class _Win32Capture:
    """GDI BitBlt capture via ctypes. No third-party dependency."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ctypes = ctypes
        self.wintypes = wintypes
        self.user32 = ctypes.windll.user32
        self.gdi32 = ctypes.windll.gdi32
        # per-monitor DPI awareness so capture coordinates match the overlay
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)   # PROCESS_PER_MONITOR_DPI_AWARE
        except Exception:
            try:
                self.user32.SetProcessDPIAware()
            except Exception:
                pass

    def screen_size(self) -> Tuple[int, int]:
        u = self.user32
        return (int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1)))

    def grab(self, region: Optional[CaptureRegion]):
        import numpy as np
        ctypes, wintypes = self.ctypes, self.wintypes
        u, g = self.user32, self.gdi32

        if region is None:
            left, top = 0, 0
            width, height = self.screen_size()
        else:
            left, top, width, height = region.left, region.top, region.width, region.height
        if width <= 0 or height <= 0:
            raise ScreenCaptureError("Capture region has a non-positive size.")

        hwnd = u.GetDesktopWindow()
        hdc = u.GetWindowDC(hwnd)
        if not hdc:
            raise ScreenCaptureError("Could not obtain the desktop device context.")
        mfc = g.CreateCompatibleDC(hdc)
        bmp = g.CreateCompatibleBitmap(hdc, width, height)
        old = g.SelectObject(mfc, bmp)
        SRCCOPY = 0x00CC0020
        ok = g.BitBlt(mfc, 0, 0, width, height, hdc, left, top, SRCCOPY)
        if not ok:
            g.SelectObject(mfc, old); g.DeleteObject(bmp); g.DeleteDC(mfc); u.ReleaseDC(hwnd, hdc)
            raise ScreenCaptureError("BitBlt failed (the desktop may be locked or "
                                     "protected content may be on screen).")

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                        ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                        ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                        ("biClrImportant", wintypes.DWORD)]

        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.biWidth = width
        bi.biHeight = -height          # top-down DIB
        bi.biPlanes = 1
        bi.biBitCount = 32
        bi.biCompression = 0           # BI_RGB

        buf = ctypes.create_string_buffer(width * height * 4)
        DIB_RGB_COLORS = 0
        g.GetDIBits(mfc, bmp, 0, height, buf, ctypes.byref(bi), DIB_RGB_COLORS)
        g.SelectObject(mfc, old)
        g.DeleteObject(bmp)
        g.DeleteDC(mfc)
        u.ReleaseDC(hwnd, hdc)

        img = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4)
        # GDI gives BGRA; drop alpha to get BGR
        return np.ascontiguousarray(img[:, :, :3])

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
class _MssCapture:
    def __init__(self):
        import mss  # type: ignore
        self.sct = mss.mss()

    def screen_size(self) -> Tuple[int, int]:
        m = self.sct.monitors[1] if len(self.sct.monitors) > 1 else self.sct.monitors[0]
        return (int(m["width"]), int(m["height"]))

    def grab(self, region: Optional[CaptureRegion]):
        import numpy as np
        if region is None:
            m = self.sct.monitors[1] if len(self.sct.monitors) > 1 else self.sct.monitors[0]
            box = {"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}
        else:
            box = {"left": region.left, "top": region.top,
                   "width": region.width, "height": region.height}
        shot = self.sct.grab(box)
        img = np.array(shot, dtype=np.uint8)[:, :, :3]
        return img

    def close(self) -> None:
        try:
            self.sct.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
class _SyntheticCapture:
    """Deterministic synthetic table used for tests and non-Windows development."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.t = 0.0

    def screen_size(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def grab(self, region: Optional[CaptureRegion]):
        import numpy as np
        from VisionEngine.models.synthetic_table import render_synthetic_table
        self.t += 0.033
        frame = render_synthetic_table(self.width, self.height, t=self.t)
        if region is not None:
            return frame[region.top:region.top + region.height,
                         region.left:region.left + region.width]
        return frame

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Monitor enumeration and window selection
#
# Both features only READ the desktop: monitor rectangles via the Win32 monitor
# API and window titles via EnumWindows/GetWindowText. The game process is never
# opened, never read and never modified.
# ---------------------------------------------------------------------------
@dataclass
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False

    def to_dict(self) -> dict:
        return {"index": self.index, "left": self.left, "top": self.top,
                "width": self.width, "height": self.height,
                "is_primary": self.is_primary}


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    visible: bool = True

    def to_dict(self) -> dict:
        return {"hwnd": self.hwnd, "title": self.title, "left": self.left,
                "top": self.top, "width": self.width, "height": self.height,
                "visible": self.visible}


class MonitorEnumerator:
    """Lists the attached monitors (Win32, mss or a synthetic fallback)."""

    def __init__(self):
        self.backend = "none"
        self._impl = None
        if IS_WINDOWS:
            try:
                self._impl = _Win32Monitors()
                self.backend = "win32"
                return
            except Exception:
                pass
        try:
            import mss  # type: ignore
            self._impl = _MssMonitors()
            self.backend = "mss"
            return
        except Exception:
            pass
        self._impl = _SyntheticMonitors()
        self.backend = "synthetic"

    def monitors(self):
        try:
            return self._impl.monitors()
        except Exception:
            return []

    def virtual_bounds(self) -> Optional[CaptureRegion]:
        """Bounding rectangle of every monitor, or None when unknown."""
        mons = self.monitors()
        if not mons:
            return None
        left = min(m.left for m in mons)
        top = min(m.top for m in mons)
        right = max(m.left + m.width for m in mons)
        bottom = max(m.top + m.height for m in mons)
        return CaptureRegion(left, top, right - left, bottom - top)


class _Win32Monitors:
    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ctypes = ctypes
        self.wintypes = wintypes
        self.user32 = ctypes.windll.user32

    def monitors(self):
        ctypes, wintypes = self.ctypes, self.wintypes
        u = self.user32

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", RECT),
                        ("rcWork", RECT), ("dwFlags", wintypes.DWORD)]

        found = []

        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(RECT), ctypes.c_double)

        def cb(hmonitor, hdc, lprect, lparam):
            info = MONITORINFO()
            info.cbSize = ctypes.sizeof(MONITORINFO)
            if u.GetMonitorInfoW(ctypes.c_void_p(hmonitor), ctypes.byref(info)):
                r = info.rcMonitor
                found.append(MonitorInfo(
                    index=len(found), left=int(r.left), top=int(r.top),
                    width=int(r.right - r.left), height=int(r.bottom - r.top),
                    is_primary=bool(info.dwFlags & 1)))
            return 1

        u.EnumDisplayMonitors(None, None, MONITORENUMPROC(cb), 0)
        return found


class _MssMonitors:
    def __init__(self):
        import mss  # type: ignore
        self.mss = mss

    def monitors(self):
        out = []
        with self.mss.mss() as sct:
            # monitors[0] is the virtual screen; the rest are real monitors
            real = sct.monitors[1:] if len(sct.monitors) > 1 else sct.monitors
            for i, m in enumerate(real):
                out.append(MonitorInfo(index=i, left=int(m["left"]), top=int(m["top"]),
                                       width=int(m["width"]), height=int(m["height"]),
                                       is_primary=(i == 0)))
        return out


class _SyntheticMonitors:
    """Single synthetic monitor so the API is usable in tests and on Linux."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width, self.height = width, height

    def monitors(self):
        return [MonitorInfo(index=0, left=0, top=0, width=self.width,
                            height=self.height, is_primary=True)]


class WindowEnumerator:
    """Lists top-level windows by title so a capture region can follow a window.

    Only window metadata is read (title and rectangle). No handle to the game is
    opened with write rights, no memory is read and no message is ever sent.
    """

    def __init__(self):
        self.available = IS_WINDOWS

    def windows(self, visible_only: bool = True, title_filter: str = ""):
        """Return top-level windows, optionally filtered by a title substring."""
        if not IS_WINDOWS:
            return []
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        out = []
        needle = (title_filter or "").lower()

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        EnumProc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

        def cb(hwnd, lparam):
            try:
                if visible_only and not u.IsWindowVisible(ctypes.c_void_p(hwnd)):
                    return 1
                length = u.GetWindowTextLengthW(ctypes.c_void_p(hwnd))
                if length <= 0:
                    return 1
                buf = ctypes.create_unicode_buffer(length + 1)
                u.GetWindowTextW(ctypes.c_void_p(hwnd), buf, length + 1)
                title = buf.value.strip()
                if not title:
                    return 1
                if needle and needle not in title.lower():
                    return 1
                r = RECT()
                if not u.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r)):
                    return 1
                w, h = int(r.right - r.left), int(r.bottom - r.top)
                if w <= 1 or h <= 1:
                    return 1
                out.append(WindowInfo(hwnd=int(hwnd), title=title, left=int(r.left),
                                      top=int(r.top), width=w, height=h,
                                      visible=bool(u.IsWindowVisible(ctypes.c_void_p(hwnd)))))
            except Exception:
                pass
            return 1

        u.EnumWindows(EnumProc(cb), 0)
        return out

    def find_window(self, title_substring: str) -> Optional[WindowInfo]:
        """First visible window whose title contains the substring (case-insensitive)."""
        wins = self.windows(visible_only=True, title_filter=title_substring)
        return wins[0] if wins else None

    def window_region(self, title_substring: str) -> Optional[CaptureRegion]:
        """Capture region covering the named window, or None if it is not found."""
        win = self.find_window(title_substring)
        if win is None:
            return None
        return CaptureRegion(win.left, win.top, win.width, win.height)
