"""Complete trajectory prediction for a selected shot.

This is the layer the UI renders. Given detected balls (in table world units),
a cue ball, an aim direction and power/spin settings, it:

  * runs the full multi-ball simulation until every ball stops or is pocketed,
  * produces one trajectory per affected ball,
  * classifies and orders every event (collision marker, bounce marker,
    direction arrow, pocket-entry marker, final stopping marker),
  * can produce candidates for direct / bank / combination / trick / automatic.

Nothing here touches the game; it consumes ball positions that came from screen
capture + calibration. See Documentation/PHYSICS_AUDIT.md for accuracy limits.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import math

from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.pocket import Pocket, standard_pockets
from PhysicsEngine.Physics.cushion import default_cushion
from PhysicsEngine.Physics.constants import (
    PhysicsParams,
    POCKET_STATE_POCKETED,
    POCKET_STATE_FALLING,
    POCKET_STATE_ON_TABLE,
)
from PhysicsEngine.Physics.simulation import simulate, SimulationResult
from TrajectoryEngine.shot_analysis import (
    build_candidates,
    make_cue_ball_for_shot,
    AimCandidate,
    SHOT_AUTO,
)


@dataclass
class Marker:
    """A point of interest on a trajectory, in table world units."""
    t: float
    position: Vec2
    kind: str            # "collision" | "bounce" | "pocket_enter" | "pocketed" | "stop"
    ball_id: int
    other_id: Optional[int] = None
    pocket_index: Optional[int] = None
    direction: Optional[Vec2] = None   # unit vector for arrows
    label: str = ""


@dataclass
class BallTrajectory:
    """Full predicted path for one ball."""
    ball_id: int
    ball_class: str
    points: List[Tuple[float, Vec2]]           # (time, position)
    start: Vec2
    end: Vec2
    markers: List[Marker] = field(default_factory=list)
    pocketed: bool = False
    pocket_index: Optional[int] = None
    is_cue: bool = False
    is_target: bool = False
    distance: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ball_id": self.ball_id,
            "ball_class": self.ball_class,
            "is_cue": self.is_cue,
            "is_target": self.is_target,
            "pocketed": self.pocketed,
            "pocket_index": self.pocket_index,
            "start": self.start.to_tuple(),
            "end": self.end.to_tuple(),
            "distance": self.distance,
            "points": [(t, p.to_tuple()) for t, p in self.points],
            "markers": [
                {
                    "t": m.t,
                    "position": m.position.to_tuple(),
                    "kind": m.kind,
                    "ball_id": m.ball_id,
                    "other_id": m.other_id,
                    "pocket_index": m.pocket_index,
                    "direction": None if m.direction is None else m.direction.to_tuple(),
                    "label": m.label,
                }
                for m in self.markers
            ],
        }


@dataclass
class TrajectoryPrediction:
    """The complete prediction returned to the renderer / UI."""
    trajectories: Dict[int, BallTrajectory]
    markers: List[Marker]
    total_time: float
    completed: bool                 # True when every ball stopped or was pocketed
    cue_id: Optional[int]
    target_id: Optional[int]
    pocket_index: Optional[int]
    shot_type: str
    events: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    estimated_parameters_used: bool = True

    @property
    def affected_ball_ids(self) -> List[int]:
        return list(self.trajectories.keys())

    def to_dict(self) -> dict:
        return {
            "trajectories": {str(k): v.to_dict() for k, v in self.trajectories.items()},
            "markers": [
                {
                    "t": m.t,
                    "position": m.position.to_tuple(),
                    "kind": m.kind,
                    "ball_id": m.ball_id,
                    "other_id": m.other_id,
                    "pocket_index": m.pocket_index,
                    "direction": None if m.direction is None else m.direction.to_tuple(),
                    "label": m.label,
                }
                for m in self.markers
            ],
            "total_time": self.total_time,
            "completed": self.completed,
            "cue_id": self.cue_id,
            "target_id": self.target_id,
            "pocket_index": self.pocket_index,
            "shot_type": self.shot_type,
            "events": self.events,
            "warnings": self.warnings,
            "estimated_parameters_used": self.estimated_parameters_used,
        }


def predict_shot(
    balls: List[Ball],
    cue_id: int,
    direction: Vec2,
    power_fraction: float,
    params: PhysicsParams,
    spin: Optional[Vec2] = None,
    target_id: Optional[int] = None,
    pocket_index: Optional[int] = None,
    pockets: Optional[List[Pocket]] = None,
    shot_type: str = "custom",
    max_time: Optional[float] = None,
) -> TrajectoryPrediction:
    """Predict the complete outcome of striking the cue ball along `direction`.

    The simulation continues until every affected ball has stopped moving or has
    been pocketed (or the configured time budget is reached). Every affected
    ball receives its own trajectory.
    """
    warnings: List[str] = []
    if pockets is None:
        pockets = standard_pockets(params.table_width, params.table_height,
                                   params.pocket_radius, params.ball_radius)
    if cue_id not in {b.id for b in balls}:
        return TrajectoryPrediction({}, [], 0.0, False, None, target_id, pocket_index,
                                    shot_type, warnings=["No cue ball available for prediction."])

    working = [b.clone() for b in balls]
    cue = next(b for b in working if b.id == cue_id)
    new_cue = make_cue_ball_for_shot(cue, direction, power_fraction, params, spin)
    for i, b in enumerate(working):
        if b.id == cue_id:
            working[i] = new_cue

    cushions = default_cushion(params.table_width, params.table_height,
                               params.ball_radius, params.pocket_radius)
    result: SimulationResult = simulate(working, params, cushions=cushions,
                                        pockets=pockets, max_time=max_time)

    if not result.stopped:
        warnings.append(
            "Simulation reached its time limit before every ball stopped; "
            "the remaining path is not shown.")
    if params.max_cue_speed <= 0:
        warnings.append("Initial speed multiplier is zero; the cue ball will not move.")

    trajectories, markers = _build_trajectories(result, working, cue_id, target_id, pocket_index)

    return TrajectoryPrediction(
        trajectories=trajectories,
        markers=markers,
        total_time=result.total_time,
        completed=result.stopped,
        cue_id=cue_id,
        target_id=target_id,
        pocket_index=pocket_index,
        shot_type=shot_type,
        events=[
            {
                "t": e.t,
                "kind": e.kind,
                "ball_id": e.ball_id,
                "other_id": e.other_id,
                "pocket_index": e.pocket_index,
                "normal": e.normal.to_tuple(),
                "point": e.point.to_tuple(),
            }
            for e in result.events
        ],
        warnings=warnings,
        estimated_parameters_used=True,
    )


def predict_candidates(
    balls: List[Ball],
    cue_id: int,
    shot_type: str,
    params: PhysicsParams,
    target_id: Optional[int] = None,
    pocket_index: Optional[int] = None,
    pockets: Optional[List[Pocket]] = None,
    power_fraction: float = 0.6,
    spin: Optional[Vec2] = None,
    max_candidates: int = 8,
    max_time: Optional[float] = None,
) -> List[Tuple[AimCandidate, TrajectoryPrediction]]:
    """Build and simulate aim candidates for the requested shot type."""
    if pockets is None:
        pockets = standard_pockets(params.table_width, params.table_height,
                                   params.pocket_radius, params.ball_radius)
    cue = next((b for b in balls if b.id == cue_id), None)
    if cue is None:
        return []
    target = next((b for b in balls if b.id == target_id), None) if target_id is not None else None
    pocket = None
    if pocket_index is not None:
        pocket = next((p for p in pockets if p.index == pocket_index), None)

    cands = build_candidates(shot_type, cue, balls, target, pocket, params)[:max_candidates]
    out: List[Tuple[AimCandidate, TrajectoryPrediction]] = []
    for c in cands:
        pred = predict_shot(
            balls, cue_id, c.cue_direction, power_fraction, params, spin=spin,
            target_id=c.target_id, pocket_index=c.pocket_index, pockets=pockets,
            shot_type=c.shot_type, max_time=max_time)
        out.append((c, pred))
    return out


def _build_trajectories(
    result: SimulationResult,
    balls: List[Ball],
    cue_id: int,
    target_id: Optional[int],
    pocket_index: Optional[int],
) -> Tuple[Dict[int, BallTrajectory], List[Marker]]:
    by_id = {b.id: b for b in balls}
    trajectories: Dict[int, BallTrajectory] = {}
    all_markers: List[Marker] = []

    pocket_of: Dict[int, int] = {}
    for e in result.events:
        if e.kind in ("pocketed", "pocket_enter") and e.pocket_index is not None:
            pocket_of[e.ball_id] = e.pocket_index

    for bid, pts in result.paths.items():
        src = by_id.get(bid)
        ball_class = src.ball_class if src is not None else "unknown"
        points = [(p.t, p.position) for p in pts]
        if not points:
            continue
        start = points[0][1]
        end = points[-1][1]
        dist = 0.0
        for i in range(1, len(points)):
            dist += points[i][1].distance_to(points[i - 1][1])
        final = next((b for b in result.final_balls if b.id == bid), None)
        pocketed = bool(final is not None and final.pocket_state == POCKET_STATE_POCKETED)
        pocket_idx = pocket_of.get(bid) if pocketed else None

        traj = BallTrajectory(
            ball_id=bid,
            ball_class=ball_class,
            points=points,
            start=start,
            end=end,
            pocketed=pocketed,
            pocket_index=pocket_idx,
            is_cue=(bid == cue_id),
            is_target=(target_id is not None and bid == target_id),
            distance=dist,
        )
        trajectories[bid] = traj

    # events -> markers attached to the relevant ball
    for e in result.events:
        kind = e.kind
        if kind == "ball":
            label = f"collision {e.ball_id}\u2194{e.other_id}"
            d = e.normal.normalized() if e.normal.length_sq() > 0 else None
            m = Marker(e.t, e.point, "collision", e.ball_id, e.other_id, None, d, label)
            all_markers.append(m)
            if e.ball_id in trajectories:
                trajectories[e.ball_id].markers.append(m)
            if e.other_id in trajectories:
                trajectories[e.other_id].markers.append(
                    Marker(e.t, e.point, "collision", e.other_id, e.ball_id, None, d, label))
        elif kind == "cushion":
            d = (-e.normal).normalized() if e.normal.length_sq() > 0 else None
            m = Marker(e.t, e.point, "bounce", e.ball_id, None, None, d,
                       f"cushion bounce ball {e.ball_id}")
            all_markers.append(m)
            if e.ball_id in trajectories:
                trajectories[e.ball_id].markers.append(m)
        elif kind == "pocket_enter":
            m = Marker(e.t, e.point, "pocket_enter", e.ball_id, None, e.pocket_index, None,
                       f"ball {e.ball_id} enters pocket {(e.pocket_index or 0) + 1}")
            all_markers.append(m)
            if e.ball_id in trajectories:
                trajectories[e.ball_id].markers.append(m)
        elif kind == "pocketed":
            m = Marker(e.t, e.point, "pocketed", e.ball_id, None, e.pocket_index, None,
                       f"ball {e.ball_id} pocketed")
            all_markers.append(m)
            if e.ball_id in trajectories:
                trajectories[e.ball_id].markers.append(m)
        elif kind == "stop":
            m = Marker(e.t, e.point, "stop", e.ball_id, None, None, None,
                       f"ball {e.ball_id} stops")
            all_markers.append(m)
            if e.ball_id in trajectories:
                trajectories[e.ball_id].markers.append(m)

    # add direction arrows sampled along each trajectory
    for traj in trajectories.values():
        pts = traj.points
        if len(pts) >= 2:
            step = max(1, len(pts) // 4)
            for i in range(step, len(pts), step):
                d = (pts[i][1] - pts[i - 1][1])
                if d.length() > 1e-6:
                    traj.markers.append(Marker(pts[i][0], pts[i][1], "direction",
                                               traj.ball_id, None, None, d.normalized(), ""))

    for t in trajectories.values():
        t.markers.sort(key=lambda m: m.t)
    all_markers.sort(key=lambda m: m.t)
    return trajectories, all_markers
