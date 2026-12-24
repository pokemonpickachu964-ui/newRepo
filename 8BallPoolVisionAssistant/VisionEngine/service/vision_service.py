"""Local JSON vision service.

The WPF desktop application starts this service as a managed child process and
communicates with it over newline-delimited JSON on stdin/stdout (no network
port, no external server, no cloud dependency).

Protocol
--------
Request  : {"id": 1, "command": "ping", ...}
Response : {"id": 1, "ok": true, "result": {...}} or
           {"id": 1, "ok": false, "error": "...", "hint": "..."}

Commands
--------
ping, info, detect_table, detect_balls, track_step, reset_tracker,
start_capture, stop_capture, capture_region, list_monitors, list_windows,
set_calibration, get_calibration, save_calibration, load_calibration,
predict_shot, predict_candidates, validate_prediction, classify_ball,
shutdown

Only screen pixels are processed. The service never opens a game process, never
reads game memory and never sends input to any window.
"""

from __future__ import annotations

import base64
import json
import sys
import time
import traceback
from typing import Any, Dict, Optional

import _bootstrap  # noqa: F401  (puts the app root on sys.path)

try:
    import numpy as np
    import cv2
except ImportError as exc:  # pragma: no cover
    print(json.dumps({"ok": False, "error": f"OpenCV/numpy missing: {exc}"}), flush=True)
    raise

from VisionEngine.calibration.transform import TableTransform
from VisionEngine.calibration.calibration_profile import (
    CalibrationProfile, CalibrationStore, PocketMarker, CushionLines)
from VisionEngine.detection.table_detector import detect_table
from VisionEngine.detection.ball_detector import detect_balls, classify_ball, DetectionSettings
from VisionEngine.tracking.ball_tracker import BallTracker, Detection, CLASS_CUE
from VisionEngine.validation.trajectory_validator import (
    validate_prediction, ObservedSample, ObservedEvent)
from VisionEngine.capture.screen_capture import (
    ScreenCapture, ScreenCaptureError, CaptureRegion,
    MonitorEnumerator, WindowEnumerator)
from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.pocket import Pocket, standard_pockets
from PhysicsEngine.Physics.constants import PhysicsParams
from TrajectoryEngine.prediction import predict_shot, predict_candidates


class VisionService:
    """Stateful service handling one desktop-app session."""

    def __init__(self, profile_dir: Optional[str] = None):
        self.tracker = BallTracker()
        self.profile = CalibrationProfile()
        self.store = CalibrationStore(profile_dir)
        self.settings = DetectionSettings()
        self.transform: Optional[TableTransform] = None
        self.last_detection = None
        self.frame_counter = 0
        self.model_detector = None
        self.started = time.time()
        self.physics = PhysicsParams()
        self.last_error = ""
        # screen capture owned by the service (pixels only - never game memory)
        self.capture: Optional[ScreenCapture] = None
        self.capture_region: Optional[CaptureRegion] = None
        self.capture_source = "screen"          # screen | monitor | window | supplied
        self.capture_window_title = ""
        self.capture_monitor_index = 0
        self.monitors = MonitorEnumerator()
        self.windows = WindowEnumerator()
        self.last_capture_ms = 0.0

    # ------------------------------------------------------------------
    # Frame decoding
    # ------------------------------------------------------------------
    def decode_frame(self, payload: Dict[str, Any]):
        """Accept base64 PNG/JPEG bytes, a file path, raw pixels, or - when the
        caller supplies no frame at all - grab one from the screen capture that
        this service owns. The WPF desktop application takes the second route so
        it never has to ship whole frames across the JSON pipe.
        """
        if not any(k in payload for k in ("frame_b64", "frame_path", "pixels_b64")):
            return self.grab_frame()

        if "frame_b64" in payload:
            data = base64.b64decode(payload["frame_b64"])
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("The supplied image could not be decoded.")
            return img
        if "frame_path" in payload:
            img = cv2.imread(payload["frame_path"], cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read image file: {payload['frame_path']}")
            return img
        if "width" in payload and "height" in payload and "pixels_b64" in payload:
            w, h = int(payload["width"]), int(payload["height"])
            raw = np.frombuffer(base64.b64decode(payload["pixels_b64"]), dtype=np.uint8)
            channels = raw.size // (w * h)
            return raw.reshape(h, w, channels)[:, :, :3]
        raise ValueError("No frame supplied (expected frame_b64, frame_path or pixels_b64).")

    # ------------------------------------------------------------------
    # Screen capture owned by the service
    # ------------------------------------------------------------------
    def ensure_capture(self, backend: str = "auto") -> ScreenCapture:
        """Create the capture object on first use."""
        if self.capture is None or self.capture.backend != backend:
            if self.capture is not None:
                try:
                    self.capture.close()
                except Exception:
                    pass
            self.capture = ScreenCapture(self.capture_region, backend=backend)
        return self.capture

    def grab_frame(self):
        """Capture one BGR frame from the configured source."""
        cap = self.ensure_capture()
        region = self.capture_region
        if self.capture_source == "window" and self.capture_window_title:
            region = self.windows.window_region(self.capture_window_title)
            if region is None:
                raise ScreenCaptureError(
                    f"No window whose title contains '{self.capture_window_title}' was found. "
                    "Open the game window, or switch the capture source back to the screen.")
            self.capture_region = region
        cap.set_region(region)
        t0 = time.perf_counter()
        frame = cap.grab()
        self.last_capture_ms = (time.perf_counter() - t0) * 1000.0
        return frame

    def cmd_start_capture(self, req: dict) -> dict:
        backend = req.get("backend", "auto")
        source = req.get("source", "screen")
        region = req.get("region")
        if region:
            self.capture_region = CaptureRegion(int(region["left"]), int(region["top"]),
                                                int(region["width"]), int(region["height"]))
        self.capture_source = source
        if source == "monitor":
            self.capture_monitor_index = int(req.get("monitor_index", 0))
            mons = self.monitors.monitors()
            if not mons:
                raise ScreenCaptureError("No monitors were reported by the operating system.")
            if not (0 <= self.capture_monitor_index < len(mons)):
                raise ScreenCaptureError(
                    f"Monitor {self.capture_monitor_index} does not exist "
                    f"({len(mons)} monitor(s) detected).")
            m = mons[self.capture_monitor_index]
            self.capture_region = CaptureRegion(m.left, m.top, m.width, m.height)
        elif source == "window":
            self.capture_window_title = str(req.get("window_title", "") or "")
            if not self.capture_window_title:
                raise ScreenCaptureError("A window title is required for window capture.")
            region = self.windows.window_region(self.capture_window_title)
            if region is None:
                raise ScreenCaptureError(
                    f"No window whose title contains '{self.capture_window_title}' was found.")
            self.capture_region = region
        cap = self.ensure_capture(backend)
        cap.set_region(self.capture_region)
        # grab once so failures are reported immediately rather than on the first frame
        frame = cap.grab()
        return {
            "started": True,
            "backend": cap.backend,
            "source": self.capture_source,
            "region": self.capture_region.to_dict() if self.capture_region else None,
            "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
            "screen_size": list(cap.screen_size()),
        }

    def cmd_stop_capture(self, req: dict) -> dict:
        if self.capture is not None:
            try:
                self.capture.close()
            except Exception:
                pass
        self.capture = None
        return {"stopped": True}

    def cmd_list_monitors(self, req: dict) -> dict:
        mons = self.monitors.monitors()
        return {"monitors": [m.to_dict() for m in mons],
                "count": len(mons),
                "backend": self.monitors.backend,
                "virtual_bounds": (self.monitors.virtual_bounds().to_dict()
                                   if self.monitors.virtual_bounds() else None)}

    def cmd_list_windows(self, req: dict) -> dict:
        needle = str(req.get("title_filter", "") or "")
        wins = self.windows.windows(visible_only=bool(req.get("visible_only", True)),
                                    title_filter=needle)
        return {"windows": [w.to_dict() for w in wins],
                "count": len(wins),
                "available": self.windows.available,
                "note": "" if self.windows.available else
                        "Window enumeration is only available on Windows."}

    def cmd_capture_region(self, req: dict) -> dict:
        """Get or set the capture region without restarting capture."""
        if req.get("clear"):
            self.capture_region = None
            self.capture_source = "screen"
        elif "region" in req and req["region"]:
            r = req["region"]
            self.capture_region = CaptureRegion(int(r["left"]), int(r["top"]),
                                                int(r["width"]), int(r["height"]))
            self.capture_source = "screen"
        elif "monitor_index" in req:
            mons = self.monitors.monitors()
            idx = int(req["monitor_index"])
            if not (0 <= idx < len(mons)):
                raise ScreenCaptureError(f"Monitor {idx} does not exist ({len(mons)} detected).")
            m = mons[idx]
            self.capture_region = CaptureRegion(m.left, m.top, m.width, m.height)
            self.capture_source = "monitor"
            self.capture_monitor_index = idx
        elif "window_title" in req:
            title = str(req["window_title"] or "")
            region = self.windows.window_region(title)
            if region is None:
                raise ScreenCaptureError(f"No window whose title contains '{title}' was found.")
            self.capture_region = region
            self.capture_source = "window"
            self.capture_window_title = title
        if self.capture is not None:
            self.capture.set_region(self.capture_region)
        return {"region": self.capture_region.to_dict() if self.capture_region else None,
                "source": self.capture_source,
                "window_title": self.capture_window_title,
                "monitor_index": self.capture_monitor_index}

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def cmd_ping(self, req: dict) -> dict:
        return {"pong": True, "time": time.time(), "uptime": time.time() - self.started}

    def cmd_info(self, req: dict) -> dict:
        try:
            import torch  # noqa
            torch_version = torch.__version__
        except Exception:
            torch_version = None
        return {
            "service": "8BallPoolVisionAssistant vision service",
            "version": "1.0.0",
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "torch": torch_version,
            "cuda_available": _cuda_available(),
            "model_loaded": self.model_detector is not None,
            "calibration_complete": self.profile.is_complete,
            "tracked_balls": self.tracker.ball_count(),
            "cue_ball_id": self.tracker.cue_id,
            "manual_calibration_active": self.profile.has_manual_override,
            "capture_running": self.capture is not None,
            "capture_backend": self.capture.backend if self.capture else None,
            "capture_source": self.capture_source,
            "capture_region": (self.capture_region.to_dict() if self.capture_region else None),
            "monitors": len(self.monitors.monitors()),
        }

    def cmd_detect_table(self, req: dict) -> dict:
        frame = self.decode_frame(req)
        det = detect_table(frame, model_detector=self.model_detector)
        self.last_detection = det
        applied = False
        if req.get("apply", True):
            applied = self.profile.apply_automatic_detection(det)
        if applied:
            self.transform = self.profile.transform()
        return {"detection": det.to_dict(), "applied": applied,
                "manual_override_active": self.profile.has_manual_override}

    def cmd_detect_balls(self, req: dict) -> dict:
        frame = self.decode_frame(req)
        rect = self.profile.rect if self.profile.rect.width > 1 else None
        pockets = [(p.center[0], p.center[1], p.radius) for p in self.profile.pockets]
        dets = detect_balls(frame, rect, self.settings,
                            model_detector=self.model_detector,
                            pocket_positions=pockets or None)
        return {"balls": [_ball_to_dict(b) for b in dets], "count": len(dets)}

    def cmd_classify_ball(self, req: dict) -> dict:
        frame = self.decode_frame(req)
        c = req.get("center")
        if not c or len(c) != 2:
            raise ValueError("center [x, y] is required.")
        radius = float(req.get("radius", 10.0))
        cls, conf, feats = classify_ball(frame, (float(c[0]), float(c[1])), radius)
        return {"ball_class": cls, "confidence": conf, "features": feats}

    def cmd_track_step(self, req: dict) -> dict:
        frame = self.decode_frame(req)
        t = float(req.get("t", time.time()))
        rect = self.profile.rect if self.profile.rect.width > 1 else None
        pockets = [(p.center[0], p.center[1], p.radius) for p in self.profile.pockets]
        dets = detect_balls(frame, rect, self.settings,
                            model_detector=self.model_detector,
                            pocket_positions=pockets or None)
        tds = [Detection(b.center, b.radius, b.confidence, b.ball_class,
                         b.class_confidence, _signature(frame, b.center, b.radius))
               for b in dets]
        tf = self.transform or self.profile.transform()
        tracks = self.tracker.update(tds, t, transform=tf)
        self.frame_counter += 1
        cue = self.tracker.cue_ball()
        return {
            "tracks": [t_.to_dict() for t_ in tracks],
            "cue_ball_id": self.tracker.cue_id,
            "cue_ball": cue.to_dict() if cue else None,
            "target_ball_id": self.tracker.target_id,
            "ball_count": self.tracker.ball_count(),
            "frame": self.frame_counter,
            "low_confidence": [t_.id for t_ in self.tracker.low_confidence_tracks()],
            "warnings": self._tracking_warnings(tracks, tf),
        }

    def _tracking_warnings(self, tracks, tf) -> list:
        w = []
        if tf is None:
            w.append("No table calibration is active, so table-relative positions "
                     "are unavailable. Calibrate the table first.")
        if self.tracker.cue_id is None:
            w.append("No cue ball detected. Click the cue ball to identify it manually.")
        cands = [t for t in tracks if t.ball_class == CLASS_CUE]
        if len(cands) > 1:
            w.append("Multiple possible cue balls detected; the most confident one "
                     "was selected. Correct it in Ball Detection if wrong.")
        low = self.tracker.low_confidence_tracks()
        if low:
            w.append(f"{len(low)} ball detection(s) have low confidence.")
        return w

    def cmd_reset_tracker(self, req: dict) -> dict:
        self.tracker.reset()
        return {"reset": True}

    # ---- calibration ----
    def cmd_set_calibration(self, req: dict) -> dict:
        prof = self.profile
        if "name" in req:
            prof.name = req["name"]
        if req.get("reset"):
            prof.reset()
        if "corners" in req and req["corners"]:
            prof.set_corners(req["corners"])
        elif "rect" in req and req["rect"]:
            r = req["rect"]
            prof.set_rect(r["left"], r["top"], r["width"], r["height"])
        if "cushion_lines" in req:
            prof.set_cushion_lines(**{k: v for k, v in req["cushion_lines"].items()
                                      if k in ("top", "bottom", "left", "right", "inset")})
        if "table_width" in req or "table_height" in req:
            prof.set_table_size(float(req.get("table_width", prof.table_width)),
                                float(req.get("table_height", prof.table_height)))
        if "dpi_scale" in req:
            prof.dpi_scale = float(req["dpi_scale"])
        if "pockets" in req:
            prof.pockets = [PocketMarker(
                int(p["index"]), (float(p["center"][0]), float(p["center"][1])),
                float(p["radius"])) for p in req["pockets"]]
            prof.pockets.sort(key=lambda p: p.index)
            prof.source = "manual"
        if req.get("auto_place_pockets"):
            prof.auto_place_pockets_from_rect()
        self.transform = prof.transform()
        return {"profile": prof.to_dict(), "complete": prof.is_complete,
                "pockets_world": prof.pockets_world()}

    def cmd_get_calibration(self, req: dict) -> dict:
        return {"profile": self.profile.to_dict(), "complete": self.profile.is_complete,
                "pockets_world": self.profile.pockets_world(),
                "profiles_available": self.store.list_profiles()}

    def cmd_save_calibration(self, req: dict) -> dict:
        name = req.get("name") or self.profile.name
        path = self.store.save(self.profile, name)
        return {"saved": True, "path": path, "name": name}

    def cmd_load_calibration(self, req: dict) -> dict:
        name = req.get("name", "default")
        prof = self.store.load(name)
        if prof is None:
            raise FileNotFoundError(
                f"No saved calibration named '{name}' was found in {self.store.directory}.")
        self.profile = prof
        self.transform = prof.transform()
        return {"loaded": True, "profile": prof.to_dict(), "complete": prof.is_complete,
                "pockets_world": prof.pockets_world()}

    # ---- manual ball correction ----
    def cmd_manual_ball(self, req: dict) -> dict:
        action = req.get("action")
        if action == "add":
            c = req["center"]
            tr = self.tracker.add_manual_ball((float(c[0]), float(c[1])),
                                              float(req.get("radius", 10.0)),
                                              req.get("ball_class", "unknown"))
            return {"added": True, "track": tr.to_dict()}
        if action == "set_class":
            ok = self.tracker.set_class(int(req["track_id"]), req["ball_class"])
            return {"ok": ok}
        if action == "set_cue":
            ok = self.tracker.set_cue(int(req["track_id"]))
            return {"ok": ok, "cue_ball_id": self.tracker.cue_id}
        if action == "set_target":
            tid = req.get("track_id")
            ok = self.tracker.set_target(None if tid is None else int(tid))
            return {"ok": ok, "target_ball_id": self.tracker.target_id}
        if action == "set_outline":
            ok = self.tracker.set_outline_visible(int(req["track_id"]), bool(req["visible"]))
            return {"ok": ok, "cue_still_tracked": self.tracker.cue_id}
        if action == "remove":
            return {"ok": self.tracker.remove_track(int(req["track_id"]))}
        raise ValueError(f"Unknown manual_ball action: {action}")

    # ---- prediction ----
    def _balls_from_request(self, req: dict):
        """Balls in TABLE WORLD units, from the request or from the tracker."""
        if "balls" in req and req["balls"]:
            balls = []
            for i, b in enumerate(req["balls"]):
                balls.append(Ball(
                    id=int(b.get("id", i)),
                    position=Vec2(float(b["position"][0]), float(b["position"][1])),
                    velocity=Vec2(0.0, 0.0),
                    ball_class=b.get("ball_class", "unknown")))
            return balls
        tf = self.transform or self.profile.transform()
        if tf is None:
            raise ValueError("Table calibration is required before prediction.")
        balls = []
        for t_ in self.tracker.visible_tracks():
            balls.append(Ball(id=t_.id,
                              position=Vec2(*tf.screen_to_world(*t_.center)),
                              ball_class=t_.ball_class))
        return balls

    def _pockets_from_request(self, req: dict):
        if "pockets" in req and req["pockets"]:
            return [Pocket(int(p["index"]), Vec2(float(p["center"][0]), float(p["center"][1])),
                           float(p.get("radius", 8.0))) for p in req["pockets"]]
        pw = self.profile.pockets_world()
        if pw:
            return [Pocket(int(p["index"]), Vec2(*p["world_center"]),
                           float(p["world_radius"])) for p in pw]
        return standard_pockets(self.physics.table_width, self.physics.table_height,
                                self.physics.pocket_radius, self.physics.ball_radius)

    def _params_from_request(self, req: dict) -> PhysicsParams:
        p = self.physics.clone()
        d = req.get("physics") or {}
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p

    def cmd_predict_shot(self, req: dict) -> dict:
        balls = self._balls_from_request(req)
        params = self._params_from_request(req)
        pockets = self._pockets_from_request(req)
        cue_id = req.get("cue_id", self.tracker.cue_id)
        if cue_id is None:
            cue = next((b for b in balls if b.ball_class == "cue"), None)
            if cue is None:
                raise ValueError("No cue ball is available. Detect or select the cue ball first.")
            cue_id = cue.id
        direction = req.get("direction", [1.0, 0.0])
        d = Vec2(float(direction[0]), float(direction[1])).normalized()
        pred = predict_shot(
            balls, int(cue_id), d, float(req.get("power", 0.6)), params,
            spin=Vec2(*req["spin"]) if req.get("spin") else None,
            target_id=req.get("target_id", self.tracker.target_id),
            pocket_index=req.get("pocket_index"),
            pockets=pockets, shot_type=req.get("shot_type", "custom"),
            max_time=req.get("max_time"))
        return {"prediction": pred.to_dict()}

    def cmd_predict_candidates(self, req: dict) -> dict:
        balls = self._balls_from_request(req)
        params = self._params_from_request(req)
        pockets = self._pockets_from_request(req)
        cue_id = req.get("cue_id", self.tracker.cue_id)
        if cue_id is None:
            cue = next((b for b in balls if b.ball_class == "cue"), None)
            if cue is None:
                raise ValueError("No cue ball is available. Detect or select the cue ball first.")
            cue_id = cue.id
        out = predict_candidates(
            balls, int(cue_id), req.get("shot_type", "automatic"), params,
            target_id=req.get("target_id", self.tracker.target_id),
            pocket_index=req.get("pocket_index"),
            pockets=pockets, power_fraction=float(req.get("power", 0.6)),
            spin=Vec2(*req["spin"]) if req.get("spin") else None,
            max_candidates=int(req.get("max_candidates", 8)),
            max_time=req.get("max_time"))
        return {"candidates": [{"aim": {"shot_type": c.shot_type,
                                        "cue_direction": c.cue_direction.to_tuple(),
                                        "target_id": c.target_id,
                                        "pocket_index": c.pocket_index,
                                        "via_ball_id": c.via_ball_id,
                                        "bank_rail": c.bank_rail,
                                        "score": c.score,
                                        "description": c.description},
                                "prediction": p.to_dict()} for c, p in out]}

    def cmd_validate_prediction(self, req: dict) -> dict:
        prediction = req.get("prediction")
        if not prediction:
            raise ValueError("A prediction object is required.")
        obs = [ObservedSample(float(o["t"]), int(o["ball_id"]),
                              (float(o["position"][0]), float(o["position"][1])))
               for o in req.get("observed", [])]
        events = [ObservedEvent(float(e["t"]), e["kind"], int(e["ball_id"]),
                                e.get("other_id"), e.get("pocket_index"),
                                tuple(e["point"]) if e.get("point") else None)
                  for e in req.get("observed_events", [])]
        px = float(req.get("px_per_world", 1.0))
        rep = validate_prediction(prediction, obs, events, px)
        return {"report": rep.to_dict()}

    def cmd_set_physics(self, req: dict) -> dict:
        d = req.get("physics") or {}
        for k, v in d.items():
            if hasattr(self.physics, k):
                setattr(self.physics, k, v)
        return {"physics": self.physics.to_dict(),
                "estimated_fields": self.physics.estimated_fields()}

    def cmd_shutdown(self, req: dict) -> dict:
        if self.capture is not None:
            try:
                self.capture.close()
            except Exception:
                pass
            self.capture = None
        return {"bye": True}

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def handle(self, request: dict) -> dict:
        cmd = request.get("command")
        rid = request.get("id")
        try:
            fn = getattr(self, f"cmd_{cmd}", None) if cmd else None
            if fn is None:
                return {"id": rid, "ok": False, "error": f"Unknown command: {cmd}",
                        "hint": "Supported commands: " + ", ".join(self.commands())}
            result = fn(request)
            return {"id": rid, "ok": True, "result": result}
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {"id": rid, "ok": False, "error": self.last_error,
                    "hint": _hint_for(exc), "trace": traceback.format_exc(limit=3)}

    def commands(self):
        return sorted(n[4:] for n in dir(self) if n.startswith("cmd_"))


def _ball_to_dict(b) -> dict:
    return {"center": list(b.center), "radius": b.radius, "bbox": list(b.bbox),
            "confidence": b.confidence, "ball_class": b.ball_class,
            "class_confidence": b.class_confidence,
            "outline_color": list(b.outline_color), "source": b.source,
            "features": b.features}


def _signature(frame, center, radius):
    """Cheap Lab appearance signature used for stable tracking association."""
    try:
        cx, cy = int(center[0]), int(center[1])
        r = int(max(2, radius))
        h, w = frame.shape[:2]
        x0, y0 = max(0, cx - r), max(0, cy - r)
        x1, y1 = min(w, cx + r + 1), min(h, cy + r + 1)
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            return (0.0, 0.0, 0.0)
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float64)
        m = lab.reshape(-1, 3).mean(axis=0)
        return (float(m[0]), float(m[1]), float(m[2]))
    except Exception:
        return (0.0, 0.0, 0.0)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _hint_for(exc: Exception) -> str:
    msg = str(exc).lower()
    if "calibration" in msg:
        return "Open Table Calibration and set the four corners and six pocket markers, " \
               "or load a saved calibration profile."
    if "cue ball" in msg:
        return "Enable ball detection, then click the cue ball on the table to identify it."
    if "frame" in msg:
        return "Check that screen capture is running and that the captured region is valid."
    if "no such file" in msg or "not found" in msg:
        return "The named item does not exist yet. Save it first, or check the name."
    if "opencv" in msg or "cv2" in msg:
        return "Install the Python dependencies: pip install -r requirements.txt"
    return "See Logs and Diagnostics for details."


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    profile_dir = None
    for i, a in enumerate(argv):
        if a == "--profile-dir" and i + 1 < len(argv):
            profile_dir = argv[i + 1]
    service = VisionService(profile_dir)
    # announce readiness so the desktop app can synchronise
    print(json.dumps({"event": "ready", "commands": service.commands()}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            print(json.dumps({"ok": False, "error": f"Invalid JSON request: {exc}"}), flush=True)
            continue
        response = service.handle(request)
        print(json.dumps(response, default=_json_default), flush=True)
        if request.get("command") == "shutdown":
            break
    return 0


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


if __name__ == "__main__":
    raise SystemExit(main())
