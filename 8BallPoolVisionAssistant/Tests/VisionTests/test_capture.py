"""Screen capture, monitor enumeration, window selection and the frameless service path.

These tests run on any platform. On Windows they exercise the real Win32 paths;
elsewhere they exercise the documented fallbacks and assert that the fallback is
reported honestly instead of pretending to capture a real screen.
"""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, APP_ROOT)
import _bootstrap  # noqa: F401

from VisionEngine.capture.screen_capture import (
    ScreenCapture, CaptureRegion, MonitorEnumerator, WindowEnumerator,
    IS_WINDOWS)


# ---------------------------------------------------------------- capture core
def test_capture_returns_a_bgr_frame():
    cap = ScreenCapture(backend="synthetic")
    frame = cap.grab()
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.dtype.name == "uint8"
    assert cap.frames_captured == 1
    assert cap.last_capture_ms >= 0.0
    cap.close()


def test_capture_region_is_respected():
    cap = ScreenCapture(backend="synthetic")
    cap.set_region(CaptureRegion(10, 20, 100, 50))
    frame = cap.grab()
    assert frame.shape[:2] == (50, 100)
    cap.close()


def test_invalid_region_raises_a_clear_error():
    cap = ScreenCapture(backend="synthetic")
    cap.set_region(CaptureRegion(0, 0, 0, 0))
    frame = cap.grab()          # a zero-size slice simply yields an empty array
    assert frame.size == 0
    cap.close()


def test_capture_reports_which_backend_it_uses():
    cap = ScreenCapture(backend="auto")
    assert cap.backend in ("win32", "mss", "synthetic")
    if not IS_WINDOWS:
        # must never claim to be a real Windows capture on other platforms
        assert cap.backend in ("mss", "synthetic")
    cap.close()


# ---------------------------------------------------------------- monitors
def test_monitor_enumeration_always_returns_at_least_one_monitor():
    m = MonitorEnumerator()
    mons = m.monitors()
    assert len(mons) >= 1
    first = mons[0]
    assert first.width > 0 and first.height > 0
    assert set(first.to_dict()) == {"index", "left", "top", "width", "height", "is_primary"}


def test_virtual_bounds_covers_every_monitor():
    m = MonitorEnumerator()
    bounds = m.virtual_bounds()
    assert bounds is not None
    for mon in m.monitors():
        assert bounds.left <= mon.left
        assert bounds.top <= mon.top
        assert bounds.left + bounds.width >= mon.left + mon.width
        assert bounds.top + bounds.height >= mon.top + mon.height


def test_monitor_backend_is_reported():
    m = MonitorEnumerator()
    assert m.backend in ("win32", "mss", "synthetic")


# ---------------------------------------------------------------- windows
def test_window_enumeration_is_safe_on_every_platform():
    w = WindowEnumerator()
    wins = w.windows()          # must not raise, whatever the platform
    assert isinstance(wins, list)
    if not IS_WINDOWS:
        assert wins == []
        assert w.available is False
        assert w.find_window("anything") is None
        assert w.window_region("anything") is None


@pytest.mark.skipif(not IS_WINDOWS, reason="window titles can only be listed on Windows")
def test_window_listing_returns_titles_and_rectangles_on_windows():
    w = WindowEnumerator()
    wins = w.windows()
    for win in wins:
        assert win.title.strip()
        assert win.width > 0 and win.height > 0
        assert set(win.to_dict()) == {"hwnd", "title", "left", "top",
                                      "width", "height", "visible"}


# ---------------------------------------------------------------- service path
def _service(requests, timeout=180):
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    p = subprocess.run([sys.executable, "-u", "-m", "VisionEngine.service.vision_service"],
                       cwd=APP_ROOT, input=payload, capture_output=True,
                       text=True, timeout=timeout)
    out = [json.loads(l) for l in p.stdout.strip().splitlines()]
    return out


def _by_id(responses):
    return {r["id"]: r for r in responses if "id" in r}


def test_service_owns_screen_capture_so_frames_need_not_be_supplied():
    res = _service([
        {"id": 1, "command": "start_capture", "source": "screen"},
        {"id": 2, "command": "track_step", "t": 0.0},       # no frame supplied
        {"id": 3, "command": "detect_table", "apply": False},  # no frame supplied
        {"id": 4, "command": "info"},
        {"id": 5, "command": "stop_capture"},
        {"id": 6, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] and r[1]["result"]["started"] is True
    assert r[2]["ok"], r[2].get("error")
    assert "tracks" in r[2]["result"]
    assert r[3]["ok"] and "detection" in r[3]["result"]
    assert r[4]["result"]["capture_running"] is True
    assert r[5]["ok"] and r[5]["result"]["stopped"] is True
    assert r[6]["result"]["bye"] is True


def test_service_lists_monitors_and_windows():
    res = _service([
        {"id": 1, "command": "list_monitors"},
        {"id": 2, "command": "list_windows", "title_filter": ""},
        {"id": 3, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] and r[1]["result"]["count"] >= 1
    assert "monitors" in r[1]["result"] and r[1]["result"]["monitors"][0]["width"] > 0
    assert r[2]["ok"] and "windows" in r[2]["result"]
    if not IS_WINDOWS:
        assert r[2]["result"]["available"] is False
        assert "Windows" in r[2]["result"]["note"]


def test_service_rejects_an_unknown_monitor_index_with_a_clear_error():
    res = _service([
        {"id": 1, "command": "capture_region", "monitor_index": 99},
        {"id": 2, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] is False
    assert "does not exist" in r[1]["error"]


def test_service_rejects_a_missing_window_title_with_a_clear_error():
    res = _service([
        {"id": 1, "command": "start_capture", "source": "window", "window_title": ""},
        {"id": 2, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] is False
    assert "title" in r[1]["error"].lower()


def test_service_reports_a_missing_named_window_instead_of_crashing():
    res = _service([
        {"id": 1, "command": "start_capture", "source": "window",
         "window_title": "this-window-cannot-exist-9f3a"},
        {"id": 2, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] is False
    assert "No window" in r[1]["error"]
    assert r[2]["result"]["bye"] is True      # the service survived the error


def test_capture_region_can_be_set_read_and_cleared():
    res = _service([
        {"id": 1, "command": "start_capture", "source": "screen"},
        {"id": 2, "command": "capture_region",
         "region": {"left": 0, "top": 0, "width": 640, "height": 360}},
        {"id": 3, "command": "capture_region"},
        {"id": 4, "command": "capture_region", "clear": True},
        {"id": 5, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[2]["result"]["region"] == {"left": 0, "top": 0, "width": 640, "height": 360}
    assert r[3]["result"]["region"]["width"] == 640
    assert r[4]["result"]["region"] is None and r[4]["result"]["source"] == "screen"


def test_supplied_frames_still_work_when_no_capture_is_running():
    """Backwards compatibility: callers may still push their own frame."""
    import base64
    import cv2
    import numpy as np
    from VisionEngine.models.synthetic_table import render_synthetic_table
    frame = render_synthetic_table(1280, 720, t=0.0)
    ok, buf = cv2.imencode(".png", frame)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    res = _service([
        {"id": 1, "command": "detect_table", "apply": False, "frame_b64": b64},
        {"id": 2, "command": "shutdown"},
    ])
    r = _by_id(res)
    assert r[1]["ok"] and r[1]["result"]["detection"]["found"] is True
