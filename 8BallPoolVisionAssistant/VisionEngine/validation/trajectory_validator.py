"""Prediction validation against observed gameplay.

Requirement 13: never claim perfect accuracy without measured evidence. This
module compares predicted trajectories against observed ball positions (from the
tracker while watching the user's own recorded gameplay) and reports measured
errors.

It measures:
  * position error in pixels and in table world units,
  * average trajectory error,
  * stopping-position error,
  * collision-prediction error (predicted vs observed contact points/times),
  * pocket-prediction accuracy (predicted vs observed pocketing),
  * an overall simulation confidence derived from those measurements,
  * which physics parameters most likely need calibration when error is high.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class ObservedSample:
    """One observed position of one ball, in table world units."""
    t: float
    ball_id: int
    position: Tuple[float, float]


@dataclass
class ObservedEvent:
    t: float
    kind: str                 # "collision" | "pocketed" | "stop"
    ball_id: int
    other_id: Optional[int] = None
    pocket_index: Optional[int] = None
    point: Optional[Tuple[float, float]] = None


@dataclass
class BallError:
    ball_id: int
    mean_error_world: float
    mean_error_px: float
    max_error_world: float
    max_error_px: float
    samples: int
    stopping_error_world: Optional[float] = None
    stopping_error_px: Optional[float] = None
    predicted_pocketed: Optional[bool] = None
    observed_pocketed: Optional[bool] = None


@dataclass
class ValidationReport:
    """Measured accuracy of a prediction against observed gameplay."""
    ball_errors: List[BallError] = field(default_factory=list)
    mean_trajectory_error_world: float = 0.0
    mean_trajectory_error_px: float = 0.0
    mean_stopping_error_world: float = 0.0
    mean_stopping_error_px: float = 0.0
    collision_error_world: Optional[float] = None
    collision_time_error: Optional[float] = None
    collisions_predicted: int = 0
    collisions_observed: int = 0
    collisions_matched: int = 0
    pocket_predictions: int = 0
    pocket_correct: int = 0
    pocket_accuracy: Optional[float] = None
    simulation_confidence: float = 0.0
    sample_count: int = 0
    calibration_hints: List[str] = field(default_factory=list)
    verdict: str = ""
    reliable: bool = False

    def to_dict(self) -> dict:
        return {
            "ball_errors": [
                {
                    "ball_id": b.ball_id,
                    "mean_error_world": b.mean_error_world,
                    "mean_error_px": b.mean_error_px,
                    "max_error_world": b.max_error_world,
                    "max_error_px": b.max_error_px,
                    "samples": b.samples,
                    "stopping_error_world": b.stopping_error_world,
                    "stopping_error_px": b.stopping_error_px,
                    "predicted_pocketed": b.predicted_pocketed,
                    "observed_pocketed": b.observed_pocketed,
                } for b in self.ball_errors],
            "mean_trajectory_error_world": self.mean_trajectory_error_world,
            "mean_trajectory_error_px": self.mean_trajectory_error_px,
            "mean_stopping_error_world": self.mean_stopping_error_world,
            "mean_stopping_error_px": self.mean_stopping_error_px,
            "collision_error_world": self.collision_error_world,
            "collision_time_error": self.collision_time_error,
            "collisions_predicted": self.collisions_predicted,
            "collisions_observed": self.collisions_observed,
            "collisions_matched": self.collisions_matched,
            "pocket_predictions": self.pocket_predictions,
            "pocket_correct": self.pocket_correct,
            "pocket_accuracy": self.pocket_accuracy,
            "simulation_confidence": self.simulation_confidence,
            "sample_count": self.sample_count,
            "calibration_hints": self.calibration_hints,
            "verdict": self.verdict,
            "reliable": self.reliable,
        }


def _interp_path(points: Sequence[Tuple[float, Tuple[float, float]]], t: float):
    """Linear interpolation of a predicted path at time t."""
    if not points:
        return None
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    lo, hi = 0, len(points) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if points[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, p0 = points[lo]
    t1, p1 = points[hi]
    if abs(t1 - t0) < 1e-12:
        return p1
    a = (t - t0) / (t1 - t0)
    return (p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a)


def validate_prediction(
    prediction: dict,
    observed: Sequence[ObservedSample],
    observed_events: Sequence[ObservedEvent] = (),
    px_per_world: float = 1.0,
    min_samples: int = 8,
) -> ValidationReport:
    """Compare a serialised TrajectoryPrediction against observed samples.

    `prediction` is the dict produced by TrajectoryPrediction.to_dict().
    `observed` are tracked positions in TABLE WORLD units, time-aligned to the
    shot start (t = 0 when the cue ball was struck).
    """
    rep = ValidationReport()
    trajs = prediction.get("trajectories", {})
    if not trajs:
        rep.verdict = "No prediction available to validate."
        return rep
    if len(observed) < min_samples:
        rep.verdict = (f"Not enough observed samples ({len(observed)} of {min_samples} required) "
                       f"to measure prediction accuracy. No accuracy claim can be made.")
        rep.sample_count = len(observed)
        rep.reliable = False
        rep.simulation_confidence = 0.0
        rep.calibration_hints = [
            "Record a shot with observable ball movement before judging prediction accuracy."]
        return rep

    by_ball: Dict[int, List[ObservedSample]] = {}
    for s in observed:
        by_ball.setdefault(s.ball_id, []).append(s)

    predicted_pocketed = {}
    for k, t in trajs.items():
        predicted_pocketed[int(k)] = bool(t.get("pocketed"))

    observed_pocketed = {e.ball_id for e in observed_events if e.kind == "pocketed"}

    all_means: List[float] = []
    all_stops: List[float] = []

    for bid, samples in by_ball.items():
        key = str(bid)
        if key not in trajs:
            continue
        pts = [(float(p[0]), (float(p[1][0]), float(p[1][1]))) for p in trajs[key]["points"]]
        errs = []
        for s in samples:
            p = _interp_path(pts, s.t)
            if p is None:
                continue
            errs.append(math.hypot(p[0] - s.position[0], p[1] - s.position[1]))
        if not errs:
            continue
        mean_e = sum(errs) / len(errs)
        max_e = max(errs)

        # stopping-position error: compare predicted end to the last observed point
        stop_e = None
        if pts:
            end_pred = pts[-1][1]
            last_obs = max(samples, key=lambda s: s.t).position
            stop_e = math.hypot(end_pred[0] - last_obs[0], end_pred[1] - last_obs[1])
            all_stops.append(stop_e)

        be = BallError(
            ball_id=bid,
            mean_error_world=mean_e,
            mean_error_px=mean_e * px_per_world,
            max_error_world=max_e,
            max_error_px=max_e * px_per_world,
            samples=len(errs),
            stopping_error_world=stop_e,
            stopping_error_px=None if stop_e is None else stop_e * px_per_world,
            predicted_pocketed=predicted_pocketed.get(bid),
            observed_pocketed=(bid in observed_pocketed) if observed_events else None,
        )
        rep.ball_errors.append(be)
        all_means.append(mean_e)

    rep.sample_count = sum(b.samples for b in rep.ball_errors)
    if all_means:
        rep.mean_trajectory_error_world = sum(all_means) / len(all_means)
        rep.mean_trajectory_error_px = rep.mean_trajectory_error_world * px_per_world
    if all_stops:
        rep.mean_stopping_error_world = sum(all_stops) / len(all_stops)
        rep.mean_stopping_error_px = rep.mean_stopping_error_world * px_per_world

    # ---- collision prediction error ----
    pred_collisions = [m for m in prediction.get("markers", []) if m.get("kind") == "collision"]
    obs_collisions = [e for e in observed_events if e.kind == "collision"]
    rep.collisions_predicted = len(pred_collisions)
    rep.collisions_observed = len(obs_collisions)
    if pred_collisions and obs_collisions:
        dists = []
        times = []
        matched = 0
        for oc in obs_collisions:
            best = None
            for pc in pred_collisions:
                if pc.get("point") is None or oc.point is None:
                    continue
                d = math.hypot(pc["point"][0] - oc.point[0], pc["point"][1] - oc.point[1])
                if best is None or d < best[0]:
                    best = (d, abs(float(pc.get("t", 0.0)) - oc.t))
            if best is not None:
                dists.append(best[0])
                times.append(best[1])
                if best[0] < 6.0:
                    matched += 1
        if dists:
            rep.collision_error_world = sum(dists) / len(dists)
            rep.collision_time_error = sum(times) / len(times)
            rep.collisions_matched = matched
    elif pred_collisions or obs_collisions:
        rep.collisions_matched = 0

    # ---- pocket prediction accuracy ----
    if observed_events:
        preds = [b for b in rep.ball_errors if b.predicted_pocketed is not None]
        if preds:
            rep.pocket_predictions = len(preds)
            rep.pocket_correct = sum(
                1 for b in preds if bool(b.predicted_pocketed) == bool(b.observed_pocketed))
            rep.pocket_accuracy = rep.pocket_correct / rep.pocket_predictions

    # ---- confidence and calibration hints ----
    rep.simulation_confidence = _confidence(rep, px_per_world)
    rep.calibration_hints = _calibration_hints(rep, px_per_world)
    rep.reliable = rep.simulation_confidence >= 0.6 and rep.sample_count >= min_samples
    rep.verdict = _verdict(rep, px_per_world)
    return rep


def _confidence(rep: ValidationReport, px_per_world: float) -> float:
    """Map measured errors onto a 0..1 confidence. No evidence -> 0."""
    if rep.sample_count == 0:
        return 0.0
    # 3 world units is roughly one ball radius (CONFIRMED radius 3.800475), so an
    # error of that order means the prediction is off by a ball diameter.
    radius = 3.800475
    traj_score = max(0.0, 1.0 - rep.mean_trajectory_error_world / (2.0 * radius))
    stop_score = max(0.0, 1.0 - rep.mean_stopping_error_world / (4.0 * radius)) \
        if rep.ball_errors else 0.0
    score = 0.55 * traj_score + 0.30 * stop_score
    if rep.pocket_accuracy is not None:
        score += 0.15 * rep.pocket_accuracy
    else:
        score += 0.15 * traj_score
    return float(max(0.0, min(1.0, score)))


def _calibration_hints(rep: ValidationReport, px_per_world: float) -> List[str]:
    """Suggest which physics parameters to calibrate, from the error pattern."""
    hints: List[str] = []
    radius = 3.800475
    if not rep.ball_errors:
        return ["Record a shot with observable ball movement to enable calibration hints."]
    mean_e = rep.mean_trajectory_error_world
    stop_e = rep.mean_stopping_error_world

    if mean_e > radius * 2.0:
        hints.append("Large trajectory error: calibrate the initial speed multiplier "
                     "(max cue speed) - this parameter is ESTIMATED, not taken from the game.")
    if stop_e > radius * 3.0:
        hints.append("Stopping positions are off: calibrate rolling friction "
                     "(reference literal 10.878) against observed travel distance.")
    if rep.collision_time_error is not None and rep.collision_time_error > 0.15:
        hints.append("Collisions happen at the wrong time: reduce the initial speed "
                     "multiplier or increase simulation quality (sub-steps per tick).")
    if rep.collision_error_world is not None and rep.collision_error_world > radius:
        hints.append("Collision points are displaced: verify manual table calibration "
                     "(corners and the six pocket markers) before adjusting physics.")
    if rep.pocket_accuracy is not None and rep.pocket_accuracy < 0.6:
        hints.append("Pocket outcomes are predicted incorrectly: re-check the pocket "
                     "marker positions and the pocket radius in Table Calibration.")
    if rep.collisions_predicted != rep.collisions_observed and rep.collisions_observed:
        hints.append("The number of collisions differs from the observation: verify ball "
                     "detection and tracking IDs before changing physics parameters.")
    if not hints:
        hints.append("Measured errors are small relative to the ball radius; no "
                     "calibration change is indicated by this sample.")
    hints.append("Note: the physics is derived from the supplied reference source but the "
                 "cue-power mapping is ESTIMATED, so exact agreement is not expected.")
    return hints


def _verdict(rep: ValidationReport, px_per_world: float) -> str:
    if rep.sample_count == 0:
        return "No comparable samples were recorded, so no accuracy claim can be made."
    radius = 3.800475
    if rep.mean_trajectory_error_world <= radius * 0.5:
        return (f"Measured mean trajectory error {rep.mean_trajectory_error_world:.2f} world "
                f"units ({rep.mean_trajectory_error_px:.1f} px) over {rep.sample_count} samples "
                f"- within half a ball radius for this recording.")
    if rep.mean_trajectory_error_world <= radius * 2.0:
        return (f"Measured mean trajectory error {rep.mean_trajectory_error_world:.2f} world "
                f"units ({rep.mean_trajectory_error_px:.1f} px) over {rep.sample_count} samples "
                f"- usable but outside one ball radius; calibration is recommended.")
    return (f"Measured mean trajectory error {rep.mean_trajectory_error_world:.2f} world units "
            f"({rep.mean_trajectory_error_px:.1f} px) over {rep.sample_count} samples - "
            f"prediction is not reliable for this recording.")


def synthetic_observation_from_prediction(prediction: dict, noise_world: float = 0.0,
                                          dt: float = 0.02, seed: int = 0):
    """Build a synthetic 'observation' from a prediction.

    Used by the automated tests and by the app's self-test to verify the
    validation maths (a perfect observation must yield ~0 error). It is NOT
    evidence of real-world accuracy.
    """
    import random
    rng = random.Random(seed)
    samples: List[ObservedSample] = []
    trajs = prediction.get("trajectories", {})
    for k, t in trajs.items():
        pts = [(float(p[0]), (float(p[1][0]), float(p[1][1]))) for p in t["points"]]
        if not pts:
            continue
        t_end = pts[-1][0]
        tt = 0.0
        while tt <= t_end + 1e-9:
            p = _interp_path(pts, tt)
            if p is None:
                break
            samples.append(ObservedSample(
                tt, int(k),
                (p[0] + rng.uniform(-noise_world, noise_world),
                 p[1] + rng.uniform(-noise_world, noise_world))))
            tt += dt
    events: List[ObservedEvent] = []
    for m in prediction.get("markers", []):
        kind = m.get("kind")
        if kind == "collision":
            events.append(ObservedEvent(float(m.get("t", 0.0)), "collision",
                                        int(m.get("ball_id", 0)),
                                        other_id=m.get("other_id"),
                                        point=tuple(m["point"]) if m.get("point") else None))
        elif kind in ("pocketed", "pocket_enter"):
            events.append(ObservedEvent(float(m.get("t", 0.0)), "pocketed",
                                        int(m.get("ball_id", 0)),
                                        pocket_index=m.get("pocket_index"),
                                        point=tuple(m["point"]) if m.get("point") else None))
        elif kind == "stop":
            events.append(ObservedEvent(float(m.get("t", 0.0)), "stop",
                                        int(m.get("ball_id", 0)),
                                        point=tuple(m["point"]) if m.get("point") else None))
    return samples, events
