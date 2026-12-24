"""Fixed-timestep event-driven physics simulation.

Reimplements the reference simulation loop (src/Prediction.cpp:657-690) with
independent code. The reference structure, which we follow:

    do {
        time = gTimePerTick
        do {
            time2 = time ; collision.valid = false
            for each on-table ball: findFirstCollision(..., &time2)  # earliest hit
            for each moving on-table ball: move(time2)
            if collision.valid: handleCollision()
            time = time - time2
        } while (time > 1e-11)
        for each on-table ball: calcVelocity()      # ONCE per full tick
    } while (any on-table ball is moving or spinning)

Produces full per-ball trajectories plus collision / bounce / pocket-entry /
stopping markers for visualisation and validation.

NOTE: this does not reproduce the real game exactly -- power/spin mapping, table
shape and pocket positions are estimated or supplied by user calibration. See
Documentation/PHYSICS_AUDIT.md.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import math

from .vector2 import Vec2
from .ball import Ball
from .cushion import CushionSegment, default_cushion
from .pocket import Pocket, standard_pockets
from .constants import (
    PhysicsParams,
    POCKET_STATE_ON_TABLE,
    POCKET_STATE_FALLING,
    POCKET_STATE_POCKETED,
    LOOP_TIME_EPSILON,
)
from .collision import (
    ball_ball_toi,
    ball_cushion_toi,
    resolve_ball_ball,
    resolve_cushion,
    apply_friction,
)


@dataclass
class TrajectoryPoint:
    t: float
    position: Vec2
    velocity: Vec2


@dataclass
class SimEvent:
    t: float
    kind: str  # "ball", "cushion", "pocket_enter", "pocketed", "stop"
    ball_id: int
    other_id: Optional[int] = None
    pocket_index: Optional[int] = None
    normal: Vec2 = field(default_factory=lambda: Vec2(0, 0))
    point: Vec2 = field(default_factory=lambda: Vec2(0, 0))


@dataclass
class SimulationResult:
    paths: Dict[int, List[TrajectoryPoint]]
    events: List[SimEvent]
    final_balls: List[Ball]
    total_time: float
    stopped: bool
    first_hit_ball: Optional[int] = None   # reference tracks firstHitBall


def _is_moving_or_spinning(b: Ball, params: PhysicsParams) -> bool:
    return b.is_moving(params.rest_speed_threshold, params.rest_spin_threshold)


def simulate(
    balls: List[Ball],
    params: PhysicsParams,
    cushions: Optional[List[CushionSegment]] = None,
    pockets: Optional[List[Pocket]] = None,
    max_time: Optional[float] = None,
) -> SimulationResult:
    """Run the full multi-ball simulation and return trajectories + events."""
    if cushions is None:
        cushions = default_cushion(
            params.table_width, params.table_height, params.ball_radius, params.pocket_radius)
    if pockets is None:
        pockets = standard_pockets(
            params.table_width, params.table_height, params.pocket_radius, params.ball_radius)
    if max_time is None:
        max_time = params.max_simulation_seconds

    work: Dict[int, Ball] = {b.id: b.clone() for b in balls}
    active_ids = [b.id for b in balls if b.active and b.pocket_state == POCKET_STATE_ON_TABLE]

    tick = params.tick
    sub = max(1, int(params.substeps_per_tick))
    dt_tick = tick / sub   # quality knob: split each reference tick further

    paths: Dict[int, List[TrajectoryPoint]] = {
        i: [TrajectoryPoint(0.0, work[i].position, work[i].velocity)] for i in active_ids
    }
    events: List[SimEvent] = []
    first_hit_ball: Optional[int] = None

    elapsed = 0.0
    terminated_by_budget = False

    while True:
        # Time budget is a hard stop: never simulate past max_time.
        if elapsed >= max_time:
            terminated_by_budget = True
            break

        # Termination test mirrors the reference: stop when no on-table ball is
        # moving or spinning. Pocket entry is tested first, because the reference
        # evaluates the table bounds inside findFirstCollision on every step --
        # a ball that is already at rest but sitting over a pocket must still
        # fall in.
        _apply_pockets(work, active_ids, pockets, params, events, elapsed)

        any_moving = False
        for i in active_ids:
            b = work[i]
            if b.pocket_state == POCKET_STATE_FALLING or _is_moving_or_spinning(b, params):
                any_moving = True
                break
        if not any_moving:
            break

        # --- inner loop: resolve collisions within this tick ---
        # never step past the overall time budget
        step_dt = min(dt_tick, max_time - elapsed)
        if step_dt <= 0.0:
            terminated_by_budget = True
            break
        time_left = step_dt
        guard = 0
        while time_left > LOOP_TIME_EPSILON and guard < 64:
            guard += 1
            best = None
            best_t = time_left
            best_kind = None
            # findFirstCollision over every on-table ball
            for ii in range(len(active_ids)):
                a = work[active_ids[ii]]
                if a.pocket_state != POCKET_STATE_ON_TABLE:
                    continue
                for jj in range(ii + 1, len(active_ids)):
                    c = work[active_ids[jj]]
                    if c.pocket_state != POCKET_STATE_ON_TABLE:
                        continue
                    t = ball_ball_toi(a, c, time_left)
                    if t is not None and t < best_t:
                        best_t, best, best_kind = t, (a, c), "ball"
            for i in active_ids:
                b = work[i]
                if b.pocket_state != POCKET_STATE_ON_TABLE:
                    continue
                for seg in cushions:
                    t = ball_cushion_toi(b, seg, time_left)
                    if t is not None and t < best_t:
                        best_t, best, best_kind = t, (b, seg), "cushion"

            # move all moving balls by best_t (reference: move(time2))
            if best_t > 0.0:
                for i in active_ids:
                    b = work[i]
                    if b.pocket_state != POCKET_STATE_ON_TABLE:
                        continue
                    if not _is_moving_or_spinning(b, params):
                        continue
                    b.position = b.position + b.velocity * best_t
                    paths[i].append(TrajectoryPoint(elapsed + best_t, b.position, b.velocity))
                # pocket capture is evaluated immediately after moving so that a
                # ball crossing a pocket mouth mid-tick is captured rather than
                # allowed to leave the table.
                _apply_pockets(work, active_ids, pockets, params, events, elapsed + best_t)
            elapsed += best_t
            time_left -= best_t

            if best is None:
                break   # nothing left to collide with in this tick

            if best_kind == "ball":
                a, c = best
                n = resolve_ball_ball(a, c, params.ball_restitution)
                contact = (a.position + c.position) * 0.5
                events.append(SimEvent(elapsed, "ball", a.id, other_id=c.id, normal=n, point=contact))
                # record post-collision velocities so the path shows the true
                # deflection of both balls at the contact point.
                paths[a.id].append(TrajectoryPoint(elapsed, a.position, a.velocity))
                paths[c.id].append(TrajectoryPoint(elapsed, c.position, c.velocity))
                if first_hit_ball is None and a.id == active_ids[0]:
                    first_hit_ball = c.id
            else:
                b, seg = best
                n = seg.normal
                resolve_cushion(b, seg, n,
                                normal_reflect=params.effective_cushion_reflect(),
                                radius=params.ball_radius)
                # Contact point on the rail: the inward normal points INTO the
                # table, so the cushion face is at position - normal * radius.
                contact = b.position - n * b.radius
                events.append(SimEvent(elapsed, "cushion", b.id, normal=n, point=contact))
                # record the post-collision velocity at the bounce point so the
                # rendered path and any validation sample reflect the actual
                # rebound direction rather than the pre-impact one.
                paths[b.id].append(TrajectoryPoint(elapsed, b.position, b.velocity))

        # --- once per tick: friction/spin (reference calls calcVelocity here) ---
        for i in active_ids:
            b = work[i]
            if b.pocket_state != POCKET_STATE_ON_TABLE:
                continue
            apply_friction(b, dt_tick, params)

        elapsed += dt_tick

    # final events: add a 'pocketed' marker only if the pocket routine did not
    # already emit one, and a 'stop' marker for balls that came to rest.
    already_pocketed = {e.ball_id for e in events if e.kind == "pocketed"}
    for i in active_ids:
        b = work[i]
        if b.pocket_state == POCKET_STATE_POCKETED:
            if i not in already_pocketed:
                events.append(SimEvent(elapsed, "pocketed", i, point=b.position))
        elif not _is_moving_or_spinning(b, params):
            events.append(SimEvent(elapsed, "stop", i, point=b.position))

    return SimulationResult(
        paths=paths,
        events=events,
        final_balls=[work[i] for i in active_ids],
        total_time=elapsed,
        stopped=not any(
            work[i].pocket_state == POCKET_STATE_FALLING or _is_moving_or_spinning(work[i], params)
            for i in active_ids),
        first_hit_ball=first_hit_ball,
    )


def _apply_pockets(work, active_ids, pockets, params, events, elapsed):
    """Pocket logic. CONFIRMED literals and state machine
    (Prediction.cpp findFirstCollision:465-497 and LABEL_61 at ~line 532).

    Reference behaviour, transcribed:

      * If the ball's predicted position leaves the playable box (table bounds
        shrunk by ballRadius) the routine does not take the LABEL_61 shortcut.
      * state == 2 (falling):
            velocity += (tableCenter - pos) * (1.5 * t)
        and, at LABEL_61, if state == 2 then immediately:
            state = 3 ; onTable = false ; velocity = 0 ; spin = 0
      * state == 1 (on table), for each pocket position:
            d2 = (pocket.x - pos.x)^2 + (pocket.y - pos.y)^2
            if d2 < pocketRadius^2:
                velocity += (pocket - pos) * (120.0 * t)
                if d2 < ballRadius^2:
                    state = 2 ; break

    So a ball becomes 'falling' once its centre is within a ball radius of a
    pocket centre, is pulled toward the table centre on that step, and is
    registered as pocketed (state 3) on the following step.

    The pocket POSITIONS and the table shape are read from game memory in the
    original; here they are supplied by the caller's calibration.
    """
    centre = Vec2(0.0, 0.0)   # table centre (world origin, CONFIRMED)

    for i in active_ids:
        b = work[i]
        if b.pocket_state == POCKET_STATE_POCKETED:
            continue

        if b.pocket_state == POCKET_STATE_FALLING:
            # state 2: pulled toward the table centre, then pocketed at LABEL_61
            v72 = params.pocket_fall_pull_coeff * params.tick
            b.velocity = b.velocity + (centre - b.position) * v72
            b.pocket_state = POCKET_STATE_POCKETED
            b.active = False
            b.velocity = Vec2(0.0, 0.0)
            b.spin = Vec2(0.0, 0.0)
            b.spin_z = 0.0
            events.append(SimEvent(elapsed, "pocketed", i, point=b.position))
            continue

        # state 1: look for a pocket whose radius contains the ball centre
        for p in pockets:
            dx = p.center.x - b.position.x
            dy = p.center.y - b.position.y
            d2 = dx * dx + dy * dy
            if d2 < p.radius * p.radius:
                v49 = params.pocket_attract_coeff * params.tick
                b.velocity = b.velocity + Vec2(dx * v49, dy * v49)
                if d2 < b.radius * b.radius:
                    b.pocket_state = POCKET_STATE_FALLING
                    events.append(SimEvent(elapsed, "pocket_enter", i,
                                           pocket_index=p.index, point=p.center))
                    break
