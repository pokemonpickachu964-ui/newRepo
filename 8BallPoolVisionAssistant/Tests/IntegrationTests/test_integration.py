"""Integration tests: JSON service protocol, end-to-end detection -> tracking ->
prediction, and prediction validation (Phases 5-11)."""

import base64
import json
import os
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import _bootstrap  # noqa: F401

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from VisionEngine.models.synthetic_table import render_synthetic_table, ball_layout
from VisionEngine.detection.table_detector import detect_table
from VisionEngine.detection.ball_detector import detect_balls, DetectionSettings
from VisionEngine.tracking.ball_tracker import BallTracker, Detection
from VisionEngine.calibration.calibration_profile import CalibrationProfile, CalibrationStore
from VisionEngine.calibration.transform import TableTransform, TABLE_WIDTH, TABLE_HEIGHT
from VisionEngine.validation.trajectory_validator import (
    validate_prediction, synthetic_observation_from_prediction)
from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.pocket import Pocket, standard_pockets
from PhysicsEngine.Physics.constants import PhysicsParams, POCKET_RADIUS
from TrajectoryEngine.prediction import predict_shot
from TrajectoryEngine.shot_analysis import direct_aim


# ---------------------------------------------------------------------------
# End-to-end pipeline: frame -> calibration -> balls -> tracking -> prediction
# ---------------------------------------------------------------------------
def test_full_pipeline_frame_to_prediction():
    img = render_synthetic_table(1280, 720, t=0.0, felt="green")
    det = detect_table(img)
    assert det.found

    prof = CalibrationProfile(name="e2e")
    assert prof.apply_automatic_detection(det) is True
    assert prof.is_complete
    tf = prof.transform()
    assert tf is not None

    pockets_px = [(p.center[0], p.center[1], p.radius) for p in prof.pockets]
    balls_px = detect_balls(img, prof.rect, DetectionSettings(), pocket_positions=pockets_px)
    assert balls_px

    tr = BallTracker()
    tracks = tr.update([Detection(b.center, b.radius, b.confidence, b.ball_class,
                                  b.class_confidence) for b in balls_px], 0.0, transform=tf)
    cue = tr.cue_ball()
    assert cue is not None and cue.is_cue

    # convert tracked balls to world coordinates and predict a shot
    world_balls = [Ball(t.id, Vec2(*tf.screen_to_world(*t.center)), ball_class=t.ball_class)
                   for t in tracks]
    pockets_world = [Pocket(p["index"], Vec2(*p["world_center"]), p["world_radius"])
                     for p in prof.pockets_world()]
    target = next((b for b in world_balls if b.ball_class == "solid"), world_balls[0])
    aim = direct_aim(next(b for b in world_balls if b.id == cue.id), target,
                     pockets_world[0] if pockets_world else Pocket(0, Vec2(0, 0), POCKET_RADIUS))
    direction = aim.cue_direction if aim else Vec2(1, 0)
    pred = predict_shot(world_balls, cue.id, direction, 0.6, PhysicsParams(),
                        target_id=target.id, pockets=pockets_world or None)
    assert pred.trajectories
    assert cue.id in pred.trajectories


def test_pipeline_prediction_resolution_independence():
    """The same physical layout at two screen sizes must give the same world prediction."""
    results = []
    for scale in (1.0, 0.5):
        img = render_synthetic_table(1280, 720, t=0.0, felt="blue", scale=scale)
        det = detect_table(img)
        assert det.found
        tf = det.to_transform()
        pockets_px = [(p.center[0], p.center[1], p.radius) for p in det.pockets]
        balls_px = detect_balls(img, det.rect, DetectionSettings(), pocket_positions=pockets_px)
        tr = BallTracker()
        tracks = tr.update([Detection(b.center, b.radius, b.confidence, b.ball_class,
                                      b.class_confidence) for b in balls_px], 0.0, transform=tf)
        cue = tr.cue_ball()
        results.append((tf, cue.world_position))
    # cue ball world x should be similar at both resolutions
    assert abs(results[0][1][0] - results[1][1][0]) < 8.0


# ---------------------------------------------------------------------------
# Validation of predictions (requirement 13)
# ---------------------------------------------------------------------------
def _simple_prediction():
    cue = Ball(0, Vec2(-60, 0), Vec2(0, 0), ball_class="cue")
    target = Ball(1, Vec2(0, 0), Vec2(0, 0), ball_class="solid")
    pocket = Pocket(3, Vec2(60, 0), 9.0)
    aim = direct_aim(cue, target, pocket)
    return predict_shot([cue, target], 0, aim.cue_direction, 0.6, PhysicsParams(),
                        target_id=1, pocket_index=3, pockets=[pocket])


def test_validation_zero_error_against_perfect_observation():
    pred = _simple_prediction().to_dict()
    samples, events = synthetic_observation_from_prediction(pred, noise_world=0.0, dt=0.02)
    rep = validate_prediction(pred, samples, events, px_per_world=4.0)
    assert rep.sample_count > 0
    assert rep.mean_trajectory_error_world == pytest.approx(0.0, abs=1e-6)
    assert rep.mean_trajectory_error_px == pytest.approx(0.0, abs=1e-4)
    assert rep.simulation_confidence > 0.9
    assert rep.reliable is True
    assert rep.verdict


def test_validation_measures_injected_noise():
    pred = _simple_prediction().to_dict()
    samples, events = synthetic_observation_from_prediction(pred, noise_world=2.0, dt=0.02)
    rep = validate_prediction(pred, samples, events, px_per_world=4.0)
    assert rep.mean_trajectory_error_world > 0.0
    assert rep.mean_trajectory_error_px == pytest.approx(
        rep.mean_trajectory_error_world * 4.0, rel=1e-6)
    assert rep.sample_count > 0


def test_validation_refuses_to_claim_accuracy_without_evidence():
    pred = _simple_prediction().to_dict()
    rep = validate_prediction(pred, [], [], px_per_world=4.0)
    assert rep.reliable is False
    assert rep.sample_count == 0
    assert rep.simulation_confidence == 0.0
    assert "no accuracy claim" in rep.verdict.lower()


def test_validation_reports_pocket_accuracy():
    pred = _simple_prediction().to_dict()
    samples, events = synthetic_observation_from_prediction(pred, 0.0, 0.02)
    rep = validate_prediction(pred, samples, events, px_per_world=4.0)
    assert rep.pocket_predictions > 0
    assert rep.pocket_accuracy is not None
    assert 0.0 <= rep.pocket_accuracy <= 1.0


def test_validation_gives_calibration_hints_when_error_is_large():
    pred = _simple_prediction().to_dict()
    samples, events = synthetic_observation_from_prediction(pred, noise_world=25.0, dt=0.02)
    rep = validate_prediction(pred, samples, events, px_per_world=4.0)
    assert rep.calibration_hints
    joined = " ".join(rep.calibration_hints).lower()
    assert "calibrat" in joined


def test_validation_serialises():
    pred = _simple_prediction().to_dict()
    samples, events = synthetic_observation_from_prediction(pred, 1.0, 0.02)
    d = validate_prediction(pred, samples, events, 4.0).to_dict()
    for key in ("mean_trajectory_error_px", "mean_stopping_error_px",
                "simulation_confidence", "calibration_hints", "verdict"):
        assert key in d


# ---------------------------------------------------------------------------
# JSON service protocol
# ---------------------------------------------------------------------------
class ServiceClient:
    """Drives the vision service over stdin/stdout exactly like the WPF app does."""

    def __init__(self, tmp_path):
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "VisionEngine.service.vision_service",
             "--profile-dir", str(tmp_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=ROOT, env=env)
        ready = self._read()
        assert ready.get("event") == "ready", ready
        self.n = 0

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise AssertionError(f"service produced no output; stderr:\n{err}")
        return json.loads(line)

    def call(self, command, **kw):
        self.n += 1
        req = {"id": self.n, "command": command}
        req.update(kw)
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self):
        try:
            self.call("shutdown")
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


@pytest.fixture()
def service(tmp_path):
    c = ServiceClient(tmp_path)
    yield c
    c.close()


def _b64(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_service_ping_and_info(service):
    r = service.call("ping")
    assert r["ok"] is True and r["result"]["pong"] is True
    i = service.call("info")
    assert i["ok"] is True
    res = i["result"]
    assert res["service"].startswith("8BallPoolVisionAssistant")
    assert res["opencv"] and res["numpy"]
    assert "cuda_available" in res


def test_service_unknown_command_is_handled(service):
    r = service.call("does_not_exist")
    assert r["ok"] is False
    assert "Unknown command" in r["error"]
    assert r["hint"]


def test_service_detects_table_and_balls(service):
    img = render_synthetic_table(1280, 720, t=0.0, felt="purple")
    r = service.call("detect_table", frame_b64=_b64(img))
    assert r["ok"] is True
    det = r["result"]["detection"]
    assert det["found"] is True
    assert len(det["pockets"]) == 6
    assert r["result"]["applied"] is True

    b = service.call("detect_balls", frame_b64=_b64(img))
    assert b["ok"] is True
    assert b["result"]["count"] >= 5


def test_service_tracking_and_cue_ball(service):
    img = render_synthetic_table(1280, 720, t=0.0, felt="green")
    assert service.call("detect_table", frame_b64=_b64(img))["ok"]
    r = service.call("track_step", frame_b64=_b64(img), t=0.0)
    assert r["ok"] is True
    res = r["result"]
    assert res["ball_count"] >= 5
    assert res["cue_ball_id"] is not None
    assert res["cue_ball"]["is_cue"] is True


def test_service_calibration_round_trip(service, tmp_path):
    r = service.call("set_calibration", name="t",
                     rect={"left": 100, "top": 50, "width": 800, "height": 400},
                     auto_place_pockets=True)
    assert r["ok"] is True
    assert r["result"]["complete"] is True
    assert len(r["result"]["pockets_world"]) == 6

    s = service.call("save_calibration", name="t")
    assert s["ok"] is True and os.path.isfile(s["result"]["path"])

    service.call("set_calibration", reset=True, name="t")
    assert service.call("get_calibration")["result"]["complete"] is False

    l = service.call("load_calibration", name="t")
    assert l["ok"] is True and l["result"]["complete"] is True


def test_service_missing_calibration_error_is_useful(service):
    r = service.call("load_calibration", name="does-not-exist")
    assert r["ok"] is False
    assert "No saved calibration" in r["error"]
    assert r["hint"]


def test_service_predict_shot_returns_trajectories(service):
    balls = [{"id": 0, "position": [-60, 0], "ball_class": "cue"},
             {"id": 1, "position": [0, 0], "ball_class": "solid"}]
    r = service.call("predict_shot", balls=balls, cue_id=0, direction=[1, 0], power=0.6)
    assert r["ok"] is True
    pred = r["result"]["prediction"]
    assert set(pred["trajectories"].keys()) == {"0", "1"}
    assert pred["estimated_parameters_used"] is True


def test_service_predict_candidates_all_shot_types(service):
    balls = [{"id": 0, "position": [-60, 0], "ball_class": "cue"},
             {"id": 1, "position": [0, 0], "ball_class": "solid"},
             {"id": 2, "position": [30, 10], "ball_class": "stripe"}]
    for shot in ("direct", "bank", "combination", "trick", "automatic"):
        r = service.call("predict_candidates", balls=balls, cue_id=0, target_id=1,
                         pocket_index=3, shot_type=shot, power=0.6)
        assert r["ok"] is True, r
        assert r["result"]["candidates"], f"no candidates for {shot}"


def test_service_validate_prediction(service):
    balls = [{"id": 0, "position": [-60, 0], "ball_class": "cue"},
             {"id": 1, "position": [0, 0], "ball_class": "solid"}]
    pred = service.call("predict_shot", balls=balls, cue_id=0,
                        direction=[1, 0], power=0.6)["result"]["prediction"]
    samples, events = synthetic_observation_from_prediction(pred, 0.0, 0.02)
    r = service.call("validate_prediction", prediction=pred,
                     observed=[{"t": s.t, "ball_id": s.ball_id,
                                "position": list(s.position)} for s in samples],
                     observed_events=[{"t": e.t, "kind": e.kind, "ball_id": e.ball_id,
                                       "other_id": e.other_id,
                                       "point": list(e.point) if e.point else None}
                                      for e in events],
                     px_per_world=4.0)
    assert r["ok"] is True
    rep = r["result"]["report"]
    assert rep["sample_count"] > 0
    assert rep["reliable"] is True


def test_service_manual_ball_correction(service):
    img = render_synthetic_table(1280, 720, t=0.0, felt="green")
    service.call("detect_table", frame_b64=_b64(img))
    service.call("track_step", frame_b64=_b64(img), t=0.0)
    r = service.call("manual_ball", action="add", center=[300, 300], radius=10,
                     ball_class="stripe")
    assert r["ok"] is True and r["result"]["added"] is True
    tid = r["result"]["track"]["id"]
    assert service.call("manual_ball", action="set_class", track_id=tid,
                        ball_class="eight")["ok"] is True
    assert service.call("manual_ball", action="set_target", track_id=tid)["ok"] is True
    assert service.call("manual_ball", action="set_outline", track_id=tid,
                        visible=False)["result"]["cue_still_tracked"] is not None
    assert service.call("manual_ball", action="remove", track_id=tid)["ok"] is True


def test_service_invalid_json_is_reported(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "VisionEngine.service.vision_service",
                             "--profile-dir", str(tmp_path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=ROOT, env=env)
    proc.stdout.readline()                      # ready banner
    proc.stdin.write("this is not json\n")
    proc.stdin.flush()
    resp = json.loads(proc.stdout.readline())
    assert resp["ok"] is False and "Invalid JSON" in resp["error"]
    proc.stdin.write(json.dumps({"id": 1, "command": "shutdown"}) + "\n")
    proc.stdin.flush()
    proc.terminate()
    proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
