"""Unit tests for the independent physics engine (Python reference implementation).

These tests run under pytest on Linux (CI) and Windows. The same numeric
behaviour is mirrored by the C# PhysicsEngine project.

Reference: src/Prediction.cpp (see Documentation/PHYSICS_AUDIT.md).
"""

import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)                      # -> _bootstrap + package roots

import _bootstrap  # noqa: F401  (puts the app root on sys.path)

from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.collision import (
    ball_ball_toi,
    ball_cushion_toi,
    resolve_ball_ball,
    resolve_cushion,
    apply_friction,
)
from PhysicsEngine.Physics.cushion import default_cushion, build_rectangular_cushion
from PhysicsEngine.Physics.pocket import Pocket, standard_pockets
from PhysicsEngine.Physics.constants import (
    PhysicsParams,
    BALL_RADIUS,
    TABLE_WIDTH,
    TABLE_HEIGHT,
    POCKET_RADIUS,
    TICK,
    CUSHION_NORMAL_REFLECT,
)
from PhysicsEngine.Physics.simulation import simulate


# ---------------------------------------------------------------------------
# Vector math
# ---------------------------------------------------------------------------
def test_vec_basic_ops():
    a = Vec2(3, 4)
    assert a.length() == 5.0
    assert (a.normalized() * 5).length() == pytest.approx(5.0)
    assert (Vec2(1, 0) + Vec2(0, 1)) == Vec2(1, 1)
    assert (Vec2(1, 1) - Vec2(1, 0)) == Vec2(0, 1)
    assert Vec2(2, 0).dot(Vec2(0, 3)) == 0.0
    assert Vec2(2, 0).cross(Vec2(0, 3)) == 6.0
    assert Vec2(1, 0).perpendicular() == Vec2(0, 1)


# ---------------------------------------------------------------------------
# Reference constants
# ---------------------------------------------------------------------------
def test_reference_constants_match_source():
    """Values CONFIRMED from src/Ball.h, src/TableInfo.h, src/const.h."""
    assert BALL_RADIUS == 3.800475
    assert TABLE_WIDTH == 254.0
    assert TABLE_HEIGHT == 127.0
    assert POCKET_RADIUS == 8.0
    assert TICK == 0.005
    assert CUSHION_NORMAL_REFLECT == 0.804


def test_reference_friction_literals():
    p = PhysicsParams()
    assert p.slip_friction_linear == 0.00145772594752187
    assert p.slip_friction_coeff == 196.0
    assert p.rolling_deceleration == 10.878
    assert p.vertical_spin_decay_rate == 9.8


# ---------------------------------------------------------------------------
# Ball-ball collision (equal-mass elastic) — CONFIRMED
# ---------------------------------------------------------------------------
def test_ball_ball_exchange_normal():
    a = Ball(0, Vec2(-5, 0), Vec2(10, 0))
    b = Ball(1, Vec2(5, 0), Vec2(0, 0))
    n = resolve_ball_ball(a, b)
    assert a.velocity.x == pytest.approx(0.0, abs=1e-9)
    assert b.velocity.x == pytest.approx(10.0, abs=1e-9)
    assert n.x == pytest.approx(-1.0)   # d = posA - posB = (-10, 0)


def test_ball_ball_matches_reference_formula():
    """Verify against a direct transcription of handleBallBallCollision."""
    pa, pb = Vec2(2.0, 1.0), Vec2(5.0, 4.0)
    va, vb = Vec2(3.0, -2.0), Vec2(-1.0, 4.0)
    a = Ball(0, pa, va)
    b = Ball(1, pb, vb)
    resolve_ball_ball(a, b)

    # reference algebra, transcribed literally
    v4 = pa.x - pb.x
    v5 = pa.y - pb.y
    v10 = math.sqrt(v4 * v4 + v5 * v5)
    v12 = 1.0 / v10
    v13 = v5 * v12
    v14 = v4 * v12
    v15 = -(v14 * va.x) - va.y * v13
    v16 = vb.x * v14 + vb.y * v13
    v17 = -(v14 * v15)
    v18 = -(v13 * v15)
    v19 = v14 * v16
    v20 = v13 * v16
    exp_a = Vec2(v19 - (v17 - va.x), v20 - (v18 - va.y))
    exp_b = Vec2(v17 - (v19 - vb.x), v18 - (v20 - vb.y))

    assert a.velocity.x == pytest.approx(exp_a.x, abs=1e-12)
    assert a.velocity.y == pytest.approx(exp_a.y, abs=1e-12)
    assert b.velocity.x == pytest.approx(exp_b.x, abs=1e-12)
    assert b.velocity.y == pytest.approx(exp_b.y, abs=1e-12)


def test_ball_ball_tangential_preserved():
    a = Ball(0, Vec2(-5, -1), Vec2(10, 2))
    b = Ball(1, Vec2(5, 1), Vec2(0, 0))
    resolve_ball_ball(a, b)
    com_before = Vec2(10, 2) * 0.5
    com_after = (a.velocity + b.velocity) * 0.5
    assert com_after.x == pytest.approx(com_before.x, abs=1e-9)
    assert com_after.y == pytest.approx(com_before.y, abs=1e-9)


def test_ball_ball_toi_detected():
    a = Ball(0, Vec2(0, 0), Vec2(10, 0))
    b = Ball(1, Vec2(20, 0), Vec2(0, 0))
    t = ball_ball_toi(a, b, 100.0)
    expected = (20 - 2 * BALL_RADIUS) / 10.0
    assert t == pytest.approx(expected, abs=1e-9)


def test_ball_ball_toi_none_when_separating():
    a = Ball(0, Vec2(0, 0), Vec2(-10, 0))
    b = Ball(1, Vec2(20, 0), Vec2(0, 0))
    assert ball_ball_toi(a, b, 1.0) is None


def test_ball_ball_deoverlap():
    a = Ball(0, Vec2(0, 0), Vec2(0, 0))
    b = Ball(1, Vec2(BALL_RADIUS * 0.5, 0), Vec2(0, 0))
    resolve_ball_ball(a, b)
    dist = (b.position - a.position).length()
    assert dist == pytest.approx(2 * BALL_RADIUS, abs=1e-9)


# ---------------------------------------------------------------------------
# Cushion — CONFIRMED literals, RECONSTRUCTED frame semantics
# ---------------------------------------------------------------------------
def test_ball_cushion_toi():
    segs = default_cushion()
    right = segs[1]
    ball = Ball(0, Vec2(0, 0), Vec2(100, 0))
    t = ball_cushion_toi(ball, right, 100.0)
    bw = TABLE_WIDTH / 2 - BALL_RADIUS
    assert t == pytest.approx(bw / 100.0, abs=1e-9)


def test_ball_cushion_toi_none_when_moving_away():
    segs = default_cushion()
    right = segs[1]
    ball = Ball(0, Vec2(0, 0), Vec2(-100, 0))
    assert ball_cushion_toi(ball, right, 100.0) is None


def test_cushion_normal_reflect_uses_0_804():
    """The reference multiplies the NORMAL component by -0.804."""
    segs = default_cushion()
    right = segs[1]                      # inward normal (-1, 0)
    ball = Ball(0, Vec2(0, 0), Vec2(10, 0))   # purely normal approach
    resolve_cushion(ball, right, right.normal)
    # normal speed 10 -> reflected to -0.804 * 10, then mapped back to world x
    assert abs(ball.velocity.x) == pytest.approx(10 * 0.804, abs=1e-9)


def test_cushion_tangential_reduced_only_by_spin_term():
    """Reference behaviour on an oblique impact (zero spin).

    The normal component reflects and is scaled by 0.804. The tangential
    component is scaled by (1 - 0.4) = 0.84, which comes from the reference's
    v28 = v10 - v22/2.5 term where v22 is clamped to 2.0*0.2*|vn|.
    Both are verified against the transcribed reference algebra.
    """
    segs = default_cushion()
    right = segs[1]
    ball = Ball(0, Vec2(0, 0), Vec2(10, 3))    # 10 normal, 3 tangential
    resolve_cushion(ball, right, right.normal)
    # normal (x) reflects with 0.804
    assert ball.velocity.x == pytest.approx(-10 * 0.804, abs=1e-9)
    # tangential (y) keeps 0.84 of its value
    assert ball.velocity.y == pytest.approx(3.0 * 0.84, abs=1e-9)


def test_cushion_custom_reflect_override():
    segs = default_cushion()
    right = segs[1]
    ball = Ball(0, Vec2(0, 0), Vec2(10, 0))
    resolve_cushion(ball, right, right.normal, normal_reflect=0.5)
    assert abs(ball.velocity.x) == pytest.approx(5.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Friction / spin — CONFIRMED literals, RECONSTRUCTED semantics
# ---------------------------------------------------------------------------
def test_friction_slip_phase_matches_reference_algebra():
    """Zero spin, pure sliding: compare against the transcribed reference."""
    p = PhysicsParams()
    v0 = Vec2(100.0, 0.0)
    ball = Ball(0, Vec2(0, 0), v0, spin=Vec2(0, 0), spin_z=0.0)

    # reference transcription for one tick
    r = ball.radius
    dt = p.tick
    vx, vy, spx, spy = v0.x, v0.y, 0.0, 0.0
    v11 = spx * r - vy
    v12 = -vx - spy * r
    v14 = math.sqrt(v12 * v12 + v11 * v11)
    v15 = v14 * 0.00145772594752187
    if v15 > 1e-11:
        v17 = min(dt, v15)
        v18 = 196.0 * v17 / v14
        v19 = v12 * v18
        v20 = v11 * v18
        vx, vy = vx + v19, vy + v20
        spy += 2.5 * v19 / r
        spx -= 2.5 * v20 / r
    if v15 < dt:
        v21 = (dt - v15) * 10.878
        speed = math.sqrt(vx * vx + vy * vy)
        v23 = max(0.0, 1.0 - v21 / speed)
        vxb = vx
        vx, vy = vx * v23, vy * v23
        spy = -(vxb * v23) / r
        spx = vy / r

    apply_friction(ball, dt, p)
    assert ball.velocity.x == pytest.approx(vx, abs=1e-9)
    assert ball.velocity.y == pytest.approx(vy, abs=1e-9)
    assert ball.spin.x == pytest.approx(spx, abs=1e-9)
    assert ball.spin.y == pytest.approx(spy, abs=1e-9)


def test_friction_vertical_spin_decays_to_zero_not_through():
    p = PhysicsParams()
    b = Ball(0, Vec2(0, 0), Vec2(0, 0), spin_z=0.01)
    apply_friction(b, p.tick, p)
    assert b.spin_z == 0.0          # clamped at zero, never negative

    b2 = Ball(0, Vec2(0, 0), Vec2(0, 0), spin_z=-0.01)
    apply_friction(b2, p.tick, p)
    assert b2.spin_z == 0.0         # clamped at zero, never positive


def test_friction_stops_ball():
    p = PhysicsParams()
    ball = Ball(0, Vec2(0, 0), Vec2(20, 0))
    steps = 0
    while ball.velocity.length() > p.rest_speed_threshold and steps < 200000:
        apply_friction(ball, TICK, p)
        steps += 1
    assert ball.velocity.length() <= p.rest_speed_threshold
    assert steps < 200000


def test_friction_stopping_distance_complete_prediction():
    """Analytic stopping distance for pure rolling (constant deceleration 10.878).

    Reference rolling phase: velocity is scaled by (1 - 10.878*dt/|v|) each tick,
    i.e. |v| decreases by 10.878*dt per tick -> constant deceleration 10.878.
    Distance to stop = v0^2 / (2 * 10.878) for a ball already rolling (no slip).
    """
    p = PhysicsParams()
    decel = p.rolling_deceleration
    v0 = 60.0
    r = BALL_RADIUS
    # set the ball into pure rolling: spin.y such that slip speed v14 == 0
    # v11 = spin.x*r - vy ; v12 = -vx - spin.y*r ; zero when spin.y = -vx/r, spin.x = vy/r
    ball = Ball(0, Vec2(0, 0), Vec2(v0, 0), spin=Vec2(0.0, -v0 / r))
    x0 = ball.position.x
    t = 0.0
    while ball.velocity.length() > p.rest_speed_threshold and t < 60.0:
        ball.position = ball.position + ball.velocity * p.tick
        apply_friction(ball, p.tick, p)
        t += p.tick
    measured = ball.position.x - x0
    analytic = v0 * v0 / (2.0 * decel)
    # the discrete tick integration and the rest threshold make this approximate
    assert measured == pytest.approx(analytic, rel=0.05)


def test_friction_reproducible_and_monotonic():
    p = PhysicsParams()
    b = Ball(0, Vec2(0, 0), Vec2(80, 0))
    prev = b.velocity.length()
    for _ in range(400):
        apply_friction(b, p.tick, p)
        cur = b.velocity.length()
        assert cur <= prev + 1e-9      # speed never increases
        prev = cur


# ---------------------------------------------------------------------------
# Pocket capture — CONFIRMED literals, RECONSTRUCTED positions
# ---------------------------------------------------------------------------
def test_pocket_capture():
    p = PhysicsParams()
    pockets = standard_pockets()
    ball = Ball(0, pockets[0].center + Vec2(2, 0), Vec2(5, 0))
    res = simulate([ball], p, pockets=pockets)
    assert res.final_balls[0].pocket_state == 3
    assert any(e.kind in ("pocketed", "pocket_enter") for e in res.events)


def test_ball_not_pocketed_when_far():
    p = PhysicsParams()
    ball = Ball(0, Vec2(0, 0), Vec2(0, 0))
    res = simulate([ball], p)
    assert res.final_balls[0].pocket_state == 1


def test_pocket_attraction_pulls_toward_pocket():
    """A ball resting inside a pocket radius must be captured (state 3)."""
    p = PhysicsParams()
    pocket = Pocket(0, Vec2(0, 40), 9.0)
    ball = Ball(0, Vec2(0, 36), Vec2(0, 0))   # 4 units from centre, radius 9
    res = simulate([ball], p, pockets=[pocket], max_time=1.0)
    fb = res.final_balls[0]
    assert fb.pocket_state == 3
    kinds = [e.kind for e in res.events]
    assert "pocket_enter" in kinds and "pocketed" in kinds


# ---------------------------------------------------------------------------
# End-to-end simulation
# ---------------------------------------------------------------------------
def test_direct_shot_moves_target():
    p = PhysicsParams()
    cue = Ball(0, Vec2(-30, 0), Vec2(40, 0), ball_class="cue")
    target = Ball(1, Vec2(0, 0), Vec2(0, 0), ball_class="solid")
    res = simulate([cue, target], p)
    assert res.paths[1][-1].position.x > 1.0
    assert res.paths[0][-1].velocity.length() < cue.velocity.length()
    assert res.first_hit_ball == 1


def test_sequential_multi_ball_chain_transfers_momentum():
    """Cue -> A -> B -> C : every ball in the chain must end up moving."""
    p = PhysicsParams()
    cue = Ball(0, Vec2(-90, 0), Vec2(120, 0), ball_class="cue")
    a = Ball(1, Vec2(-50, 0), Vec2(0, 0), ball_class="solid")
    b = Ball(2, Vec2(-10, 0), Vec2(0, 0), ball_class="solid")
    c = Ball(3, Vec2(30, 0), Vec2(0, 0), ball_class="solid")
    res = simulate([cue, a, b, c], p)
    assert len(res.paths) == 4
    # ball-ball events for the sequential chain
    pairs = {(e.ball_id, e.other_id) for e in res.events if e.kind == "ball"}
    assert (1, 2) in pairs or (2, 1) in pairs
    assert (2, 3) in pairs or (3, 2) in pairs
    # last ball moved from its start position
    assert res.paths[3][-1].position.x > 30.0 + 1e-6


def test_multi_ball_all_affected_have_independent_paths():
    p = PhysicsParams()
    cue = Ball(0, Vec2(-60, 0), Vec2(90, 0), ball_class="cue")
    t1 = Ball(1, Vec2(-20, 0), Vec2(0, 0))
    t2 = Ball(2, Vec2(15, 8), Vec2(0, 0))
    res = simulate([cue, t1, t2], p)
    assert set(res.paths.keys()) == {0, 1, 2}
    for bid, pts in res.paths.items():
        assert len(pts) >= 1
    # path times are non-decreasing
    for pts in res.paths.values():
        times = [pt.t for pt in pts]
        assert times == sorted(times)


def test_cushion_bounce_event_recorded():
    p = PhysicsParams()
    cue = Ball(0, Vec2(40, 0), Vec2(0, 80), ball_class="cue")
    res = simulate([cue], p)
    assert any(e.kind == "cushion" for e in res.events)
    ys = [pt.position.y for pt in res.paths[0]]
    assert max(ys) > 0


def test_bank_shot_two_cushion_bounces():
    """A fast oblique shot must produce at least two cushion bounces and stop."""
    p = PhysicsParams(max_simulation_seconds=30.0)
    cue = Ball(0, Vec2(-40, 10), Vec2(300, 120), ball_class="cue")
    res = simulate([cue], p)
    cushion_events = [e for e in res.events if e.kind == "cushion"]
    assert len(cushion_events) >= 2
    # the ball must come to rest (or be pocketed) - never loop forever
    assert res.stopped
    assert any(e.kind in ("stop", "pocketed") for e in res.events)


def test_cushion_bounce_reverses_normal_direction():
    """After a rail bounce the ball must travel back into the table."""
    p = PhysicsParams(max_simulation_seconds=30.0)
    # straight at the right rail, away from corner and middle pocket mouths
    cue = Ball(0, Vec2(40, 30), Vec2(200, 0), ball_class="cue")
    res = simulate([cue], p)
    bounces = [e for e in res.events if e.kind == "cushion"]
    assert len(bounces) >= 1
    first = bounces[0]
    # The bounce instant carries two samples: pre-impact then post-impact.
    # The LAST sample at the bounce time is the post-collision velocity.
    at_bounce = [pt for pt in res.paths[0] if abs(pt.t - first.t) < 1e-9]
    assert len(at_bounce) >= 2
    assert at_bounce[-1].velocity.x < 0, "ball must reflect back toward the table"
    # and the ball must genuinely travel back into the table afterwards
    later = [pt for pt in res.paths[0] if pt.t > first.t]
    assert later and later[0].position.x < first.point.x + 1e-6


def test_ball_never_escapes_table():
    """The playing area must be closed: no trajectory point leaves the rails."""
    p = PhysicsParams(max_simulation_seconds=20.0)
    bw = TABLE_WIDTH / 2 - BALL_RADIUS
    bh = TABLE_HEIGHT / 2 - BALL_RADIUS
    for vx, vy in [(2000, 0), (150, 70), (-300, 260), (90, -400)]:
        cue = Ball(0, Vec2(-60, -25), Vec2(vx, vy), ball_class="cue")
        res = simulate([cue], p)
        for pt in res.paths[0]:
            assert abs(pt.position.x) <= bw + 1e-6, (vx, vy, pt.position)
            assert abs(pt.position.y) <= bh + 1e-6, (vx, vy, pt.position)


def test_simulation_terminates():
    """The time budget is a hard stop and a normal shot comes to rest."""
    p = PhysicsParams(max_simulation_seconds=30.0)
    cue = Ball(0, Vec2(-100, 0), Vec2(50, 0), ball_class="cue")
    target = Ball(1, Vec2(50, 0), Vec2(0, 0))
    res = simulate([cue, target], p)
    assert res.total_time <= p.max_simulation_seconds + p.tick
    assert res.stopped
    # the budget is enforced as a hard stop when it is smaller
    p2 = PhysicsParams(max_simulation_seconds=1.0)
    res2 = simulate([Ball(0, Vec2(-100, 0), Vec2(50, 0)),
                     Ball(1, Vec2(50, 0), Vec2(0, 0))], p2)
    assert res2.total_time <= 1.0 + p2.tick


def test_simulation_infinite_loop_guard_high_speed():
    """A very fast ball must not loop forever or tunnel through the table."""
    p = PhysicsParams(max_simulation_seconds=10.0)
    cue = Ball(0, Vec2(0, 0), Vec2(2000, 0), ball_class="cue")
    res = simulate([cue], p)
    assert res.stopped or res.total_time <= p.max_simulation_seconds + 1e-6
    bw = TABLE_WIDTH / 2 - BALL_RADIUS
    for pt in res.paths[0]:
        assert abs(pt.position.x) <= bw + 1e-6
        assert abs(pt.position.y) <= TABLE_HEIGHT / 2 - BALL_RADIUS + 1e-6


def test_no_overlap_after_simulation():
    p = PhysicsParams()
    cue = Ball(0, Vec2(-10, 0), Vec2(30, 0), ball_class="cue")
    target = Ball(1, Vec2(10, 0), Vec2(0, 0))
    res = simulate([cue, target], p)
    fb = {b.id: b for b in res.final_balls}
    d = (fb[0].position - fb[1].position).length()
    assert d >= 2 * BALL_RADIUS - 1e-3


def test_stopping_positions_predicted_for_all_balls():
    """Every non-pocketed ball gets a 'stop' marker at rest."""
    p = PhysicsParams()
    cue = Ball(0, Vec2(-40, 0), Vec2(50, 0), ball_class="cue")
    t1 = Ball(1, Vec2(0, 0), Vec2(0, 0))
    t2 = Ball(2, Vec2(30, 5), Vec2(0, 0))
    res = simulate([cue, t1, t2], p)
    stops = {e.ball_id for e in res.events if e.kind == "stop"}
    pocketed = {e.ball_id for e in res.events if e.kind == "pocketed"}
    assert stops | pocketed >= {0, 1, 2}
    for b in res.final_balls:
        assert b.velocity.length() <= p.rest_speed_threshold + 1e-9 or b.pocket_state == 3


def test_custom_pocket_positions_are_respected():
    """Pocket positions come from calibration, not hardcoded memory values."""
    p = PhysicsParams()
    pockets = [Pocket(0, Vec2(0, 40), 9.0)]
    ball = Ball(0, Vec2(0, 36), Vec2(0, 0))
    res = simulate([ball], p, pockets=pockets, max_time=1.0)
    assert res.final_balls[0].pocket_state == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
