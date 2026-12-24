"""Collision detection and resolution.

Each function below transcribes a specific routine from the supplied reference
source (src/Prediction.cpp). Status tags follow Documentation/PHYSICS_AUDIT.md:
CONFIRMED = literal/formula read from the source, RECONSTRUCTED = algebra
recovered from decompiled code without a proof of equivalence.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import math

from .vector2 import Vec2
from .ball import Ball
from .cushion import CushionSegment
from .constants import (
    BALL_RESTITUTION_DEFAULT,
    CUSHION_NORMAL_REFLECT,
    CUSHION_SPIN_COUPLE_1,
    CUSHION_SPIN_COUPLE_2,
    CUSHION_NORMAL_SPEED_FACTOR,
    SPIN_VEL_COUPLE,
)


@dataclass
class Collision:
    kind: str  # "ball" | "cushion" | "pocket"
    t: float                       # time of impact within the current step
    ball_i: int
    ball_j: Optional[int] = None   # for ball-ball
    cushion: Optional[CushionSegment] = None  # for cushion
    pocket_index: Optional[int] = None
    normal: Vec2 = field(default_factory=lambda: Vec2(0, 0))
    point: Vec2 = field(default_factory=lambda: Vec2(0, 0))


# ---------------------------------------------------------------------------
# Time-of-impact solvers
# ---------------------------------------------------------------------------
def ball_ball_toi(a: Ball, b: Ball, dt: float) -> Optional[float]:
    """Earliest t in [0, dt] at which ball `a` and ball `b` touch. CONFIRMED.

    Transcribes sub_1BC1FEC (Prediction.cpp:235-263):

        d  = posB - posA ;  dv = velB - velA
        v10 = 2 * (d . dv)
        accept only approaching pairs: v10 < 0
        r  = 2 * ballRadius
        c  = |d|^2 - r^2
        disc = v10^2 - |dv|^2 * 4 * c        # reference: (c) * (v12 * 4.0)
        if v10^2 < disc_expr -> no hit
        t  = (-v10 - sqrt(disc)) / (2 * |dv|^2)
        reject if t < 0 or t - 1e-11 > dt
    """
    r = a.radius + b.radius
    dx = b.position.x - a.position.x
    dy = b.position.y - a.position.y
    dvx = b.velocity.x - a.velocity.x
    dvy = b.velocity.y - a.velocity.y

    v10 = 2.0 * (dx * dvx + dy * dvy)
    if v10 >= 0.0:
        return None                      # separating or stationary -> no hit
    v12 = dvx * dvx + dvy * dvy
    if v12 <= 0.0:
        return None
    c = dx * dx + dy * dy - r * r
    v13 = c * (v12 * 4.0)                # reference: (v8*v8+v6*v6-v11*v11)*(v12*4.0)
    if v10 * v10 < v13:
        return None
    disc = v10 * v10 - v13
    if disc < 0.0:
        return None
    t = (-v10 - math.sqrt(disc)) / (v12 * 2.0)
    if t < 0.0 or (t - 1e-11 > dt):
        return None
    return t


def ball_cushion_toi(ball: Ball, seg: CushionSegment, dt: float) -> Optional[float]:
    """Earliest t in [0, dt] at which `ball` hits cushion segment `seg`. CONFIRMED.

    Transcribes sub_1BC216C (Prediction.cpp:294-350). The reference works on an
    arbitrary line segment a3->a4 with the ball centre offset inward by the
    radius; our rails are axis-aligned so the same condition reduces to the
    clearance test below. The reference additionally requires:
      * a non-zero velocity component across the line,
      * the impact parameter strictly inside (0, 1),
      * a positive time within the remaining budget,
      * the velocity to be directed INTO the line.
    """
    n = seg.normal
    vn = ball.velocity.dot(n)
    if vn >= 0.0:
        return None                      # not moving into the cushion
    if ball.velocity.length_sq() <= 0.0:
        return None
    # `seg.line` is the signed coordinate of the wall on its own axis; the inward
    # normal points into the table, so the ball is inside while its coordinate is
    # on the origin side of the wall.
    if abs(n.x) > 0.5:
        clearance = (ball.position.x - seg.line) * (1.0 if n.x > 0 else -1.0)
    else:
        clearance = (ball.position.y - seg.line) * (1.0 if n.y > 0 else -1.0)
    if clearance < 0.0:
        return None                      # already beyond the wall
    t = clearance / (-vn)
    if t <= 0.0 or (t - 1e-11 > dt):
        return None
    # impact point must lie within the reflective extent and outside pocket gaps
    if abs(n.x) > 0.5:
        parallel = ball.position.y + ball.velocity.y * t
    else:
        parallel = ball.position.x + ball.velocity.x * t
    if parallel < seg.extent_min or parallel > seg.extent_max:
        return None
    if seg.in_gap(parallel):
        return None
    return t


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
def resolve_ball_ball(a: Ball, b: Ball, restitution: float = BALL_RESTITUTION_DEFAULT) -> Vec2:
    """Equal-mass elastic collision. CONFIRMED (handleBallBallCollision, 188-233).

    With d = posA - posB and n = d/|d| the reference computes:

        v15 = -(n.x * vA.x) - vA.y * n.y      # = -(vA . n)
        v16 =   vB.x * n.x + vB.y * n.y       # =  (vB . n)
        v17 = -(n.x * v15); v18 = -(n.y * v15) # =  n * (vA . n)
        v19 =   n.x * v16;  v20 =   n.y * v16  # =  n * (vB . n)
        vA' = v19 - (v17 - vA)
        vB' = v17 - (v19 - vB)

    which exchanges the normal components and preserves the tangential ones.
    `restitution` defaults to exactly 1.0 (the reference's implied value); any
    other value is an explicit user calibration, not reference behaviour.
    """
    d = a.position - b.position
    dist = d.length()
    if dist < 1e-12:
        n = Vec2(1.0, 0.0)
    else:
        n = d / dist
    n = n.normalized()

    v15 = -(n.x * a.velocity.x) - a.velocity.y * n.y     # -(vA . n)
    v16 = b.velocity.x * n.x + b.velocity.y * n.y       #  (vB . n)
    v17 = -(n.x * v15)                                  #  n.x * (vA . n)
    v18 = -(n.y * v15)                                  #  n.y * (vA . n)
    v19 = n.x * v16                                     #  n.x * (vB . n)
    v20 = n.y * v16                                     #  n.y * (vB . n)

    new_a = Vec2(v19 - (v17 - a.velocity.x), v20 - (v18 - a.velocity.y))
    new_b = Vec2(v17 - (v19 - b.velocity.x), v18 - (v20 - b.velocity.y))

    if abs(restitution - 1.0) > 1e-12:
        # Non-reference calibration: scale the exchanged normal impulse.
        # Centre-of-mass velocity is preserved for equal masses.
        com = (a.velocity + b.velocity) * 0.5
        new_a = com + (new_a - com) * restitution
        new_b = com + (new_b - com) * restitution

    a.velocity = new_a
    b.velocity = new_b

    # positional de-overlap (the reference re-searches for collisions instead;
    # this keeps the fixed-step solver free of persistent overlaps)
    rel = b.position - a.position
    dist = rel.length()
    mind = a.radius + b.radius
    if dist < mind and dist > 1e-9:
        push = (mind - dist) / 2.0
        n2 = rel / dist
        a.position = a.position - n2 * push
        b.position = b.position + n2 * push
    return n


def resolve_cushion(ball: Ball, seg: CushionSegment, normal: Vec2,
                    normal_reflect: float = CUSHION_NORMAL_REFLECT,
                    radius: float = None,
                    angle: float = None) -> None:
    """Cushion collision response. CONFIRMED literals, RECONSTRUCTED frame
    (calcVelocityPostCollision, Prediction.cpp:55-105, with the angle from
    findFirstCollision:506-510 and calcAngle:878-881).

    The reference derives the collision angle from the RAIL SEGMENT direction,
    not from the inward normal:

        calcAngle(delta) = atan2(delta.y, delta.x) + PI
        angle            = -calcAngle(nextPoint - point)

    and then, with (v4, v5) = (-cos(angle), -sin(angle)) and r = ball radius:

        v10 = v4*vx - v5*vy                      # tangential component
        v12 = v5*vx + v4*vy                      # normal component
        v11 = v10 - spin.z*r
        v14 = |v11| / 2.5
        v16 = min(2.0*0.2*|v12|, v14)
        v22 = sign(v11) * v16
        v25 = v5*spin.y + v4*spin.x
        v26 = v4*spin.x - v5*spin.y - v12 * 0.54 / r
        v28 = v10 - v22/2.5
        v29 = -(v12 * 0.804)
        vx' = v5*v29 + v4*v28 ;  vy' = v4*v29 - v5*v28
        spin.x' = v5*v25 + v4*v26 ; spin.y' = v4*v25 - v5*v26
        spin.z' = spin.z + 2.5*v22/r

    Verified numerically against the reference transcription (see
    PHYSICS_AUDIT.md section 5): for a ball hitting a vertical rail the normal
    component is reflected and scaled by 0.804, the tangential component is
    scaled by 0.84 when the vertical-spin term dominates, and spin couples into
    both velocity components.

    `normal_reflect` defaults to the CONFIRMED literal 0.804; any other value is
    an explicit user calibration rather than reference behaviour.
    """
    if radius is None:
        radius = ball.radius
    r = radius

    if angle is None:
        # Derive the reference's angle from the rail direction (point -> nextPoint)
        # exactly as findFirstCollision does, rather than from the inward normal.
        angle = seg.reference_angle()

    v4 = -math.cos(angle)
    v5 = -math.sin(angle)
    vx, vy = ball.velocity.x, ball.velocity.y

    v10 = v4 * vx - v5 * vy                 # tangential component in the frame
    v12 = v5 * vx + v4 * vy                 # normal component in the frame
    v11 = v10 - ball.spin_z * r

    v13 = abs(v11)
    v14 = v13 / 2.5
    v15 = abs(v12)
    v16 = CUSHION_NORMAL_SPEED_FACTOR * v15          # 2.0 * 0.2 * |vn|
    v17 = 1.0 if v11 > 0.0 else -1.0
    if v14 < v16:
        v16 = v14
    v22 = v17 * v16

    spx, spy = ball.spin.x, ball.spin.y
    v25 = v5 * spy + v4 * spx
    v26 = v4 * spx - v5 * spy - v12 * CUSHION_SPIN_COUPLE_1 / r

    v28 = v10 - v22 / 2.5
    v29 = -(v12 * normal_reflect)                     # 0.804 in the reference

    ball.velocity = Vec2(v5 * v29 + v4 * v28, v4 * v29 - v5 * v28)
    if ball.spin.length_sq() > 0.0 or abs(ball.spin_z) > 0.0:
        ball.spin = Vec2(v5 * v25 + v4 * v26, v4 * v25 - v5 * v26)
        ball.spin_z = ball.spin_z + CUSHION_SPIN_COUPLE_2 * v22 / r


def apply_friction(ball: Ball, dt: float, params) -> None:
    """Reference calcVelocity (Prediction.cpp:124-185). CONFIRMED literals,
    RECONSTRUCTED semantics (see PHYSICS_AUDIT.md section 2).

        v11 =  spin.x * r - vy
        v12 = -vx - spin.y * r
        v14 = sqrt(v12^2 + v11^2)                 # slip speed
        v15 = v14 * 0.00145772594752187
        if v15 > 1e-11:
            v17 = min(dt, v15)
            v18 = 196.0 * v17 / v14
            dvx = v12 * v18 ; dvy = v11 * v18
            velocity += (dvx, dvy)
            spin.y += 2.5 * dvx / r ;  spin.x -= 2.5 * dvy / r
        if v15 < dt:
            v21 = (dt - v15) * 10.878
            v23 = max(0, 1 - v21 / |velocity|)
            velocity *= v23
            spin.y = -(velocity.x * v23) / r
            spin.x =   velocity.y / r
        vz = 9.8 * dt                              # decay toward zero, clamped
    """
    if not ball.active or ball.pocket_state != 1:
        return
    r = ball.radius
    if r <= 0.0:
        return

    spin = ball.spin if params.enable_spin else Vec2(0.0, 0.0)
    temp_v = Vec2(ball.velocity.x, ball.velocity.y)
    temp_spin = Vec2(spin.x, spin.y)
    temp_spin_z = ball.spin_z if params.enable_spin else 0.0

    v11 = temp_spin.x * r - temp_v.y
    v12 = -temp_v.x - temp_spin.y * r
    v14 = math.sqrt(v12 * v12 + v11 * v11)
    v15 = v14 * params.slip_friction_linear

    if v15 > params.slip_time_epsilon and v14 > 0.0:
        v17 = dt
        if v15 < dt:
            v17 = v15
        v18 = params.slip_friction_coeff * v17 / v14
        v19 = v12 * v18
        v20 = v11 * v18
        temp_v = Vec2(temp_v.x + v19, temp_v.y + v20)
        if params.enable_spin:
            temp_spin = Vec2(
                temp_spin.x - SPIN_VEL_COUPLE * v20 / r,
                temp_spin.y + SPIN_VEL_COUPLE * v19 / r,
            )

    if v15 < dt:
        v21 = (dt - v15) * params.rolling_deceleration
        speed = temp_v.length()
        if speed > 1e-12:
            v23 = 1.0 - v21 / speed
            if v23 < 0.0:
                v23 = 0.0
            vx_before = temp_v.x
            temp_v = Vec2(temp_v.x * v23, temp_v.y * v23)
            if params.enable_spin:
                # reference assigns spin from the (already updated) velocity,
                # using the pre-scale x for spin.y
                temp_spin = Vec2(temp_v.y / r, -(vx_before * v23) / r)
        else:
            temp_v = Vec2(0.0, 0.0)
            if params.enable_spin:
                temp_spin = Vec2(0.0, 0.0)

    # vertical spin decays toward zero at 9.8 * dt, never crossing zero
    vz = params.vertical_spin_decay_rate * dt
    if temp_spin_z <= 0.0:
        temp_spin_z += vz
        if temp_spin_z > 0.0:
            temp_spin_z = 0.0
    else:
        temp_spin_z -= vz
        if temp_spin_z < 0.0:
            temp_spin_z = 0.0

    ball.velocity = temp_v
    if params.enable_spin:
        ball.spin = temp_spin
        ball.spin_z = temp_spin_z
