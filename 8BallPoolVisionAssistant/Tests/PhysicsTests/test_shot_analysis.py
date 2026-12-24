"""Tests for shot analysis (direct / bank / combination / trick / automatic) and
cue-ball initialisation.

These verify the geometry solvers feed the physics engine correctly and that
each shot type produces a real, simulated prediction.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import _bootstrap  # noqa: F401

from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.pocket import Pocket, standard_pockets
from PhysicsEngine.Physics.constants import PhysicsParams, BALL_RADIUS
from PhysicsEngine.Physics.simulation import simulate
from TrajectoryEngine.shot_analysis import (
    direct_aim,
    bank_aims,
    combination_aims,
    trick_aims,
    auto_aims,
    build_candidates,
    make_cue_ball_for_shot,
    SHOT_DIRECT,
    SHOT_BANK,
    SHOT_COMBINATION,
    SHOT_TRICK,
    SHOT_AUTO,
)

P = PhysicsParams()
POCKETS = standard_pockets()


def _cue(pos=Vec2(-60, 0)):
    return Ball(0, pos, Vec2(0, 0), ball_class="cue")


def _target(pos=Vec2(0, 0), i=1):
    return Ball(i, pos, Vec2(0, 0), ball_class="solid")


# ---------------------------------------------------------------------------
# Direct
# ---------------------------------------------------------------------------
def test_direct_aim_points_at_ghost_ball():
    cue = _cue(Vec2(-60, 0))
    target = _target(Vec2(0, 0))
    pocket = Pocket(0, Vec2(60, 0), 8.0)
    c = direct_aim(cue, target, pocket)
    assert c is not None
    assert c.shot_type == SHOT_DIRECT
    # straight line: cue -> target -> pocket, aim must be +x
    assert c.cue_direction.x == pytest.approx(1.0, abs=1e-9)
    assert c.cue_direction.y == pytest.approx(0.0, abs=1e-9)


def test_direct_aim_is_unit_vector():
    cue = _cue(Vec2(-50, 20))
    target = _target(Vec2(10, -5))
    pocket = Pocket(3, Vec2(120, 50), 8.0)
    c = direct_aim(cue, target, pocket)
    assert c is not None
    assert c.cue_direction.length() == pytest.approx(1.0, abs=1e-9)


def test_direct_shot_pockets_target_in_simulation():
    """A correctly aimed direct shot must actually pocket the target ball."""
    cue = _cue(Vec2(-60, 0))
    target = _target(Vec2(0, 0))
    pocket = Pocket(0, Vec2(60, 0), 9.0)
    cand = direct_aim(cue, target, pocket)
    shot_cue = make_cue_ball_for_shot(cue, cand.cue_direction, 0.55, P)
    res = simulate([shot_cue, target], P, pockets=[pocket], max_time=15.0)
    assert res.final_balls[1].pocket_state == 3, "target should be pocketed"


# ---------------------------------------------------------------------------
# Bank
# ---------------------------------------------------------------------------
def test_bank_aims_produce_four_rails():
    cue = _cue()
    target = _target()
    pocket = Pocket(1, Vec2(120, -55), 8.0)
    aims = bank_aims(cue, target, pocket, P)
    assert len(aims) == 4
    assert all(a.shot_type == SHOT_BANK for a in aims)
    assert all(a.cue_direction.length() == pytest.approx(1.0, abs=1e-9) for a in aims)
    assert {a.bank_rail for a in aims} == {0, 1, 2, 3}


def test_bank_shot_involves_cushion():
    cue = _cue(Vec2(-40, 10))
    target = _target(Vec2(0, 10))
    pocket = Pocket(1, Vec2(120, -55), 8.0)
    aims = bank_aims(cue, target, pocket, P)
    assert aims
    cand = aims[0]
    shot_cue = make_cue_ball_for_shot(cue, cand.cue_direction, 0.8, P)
    res = simulate([shot_cue, target], P, pockets=POCKETS, max_time=20.0)
    assert any(e.kind == "cushion" for e in res.events), "a bank shot must hit a cushion"


# ---------------------------------------------------------------------------
# Combination
# ---------------------------------------------------------------------------
def test_combination_aim_connects_three_balls():
    cue = _cue(Vec2(-70, 0))
    ball_a = _target(Vec2(-30, 0), i=1)
    ball_b = _target(Vec2(20, 0), i=2)
    pocket = Pocket(0, Vec2(70, 0), 9.0)
    aims = combination_aims(cue, ball_a, ball_b, pocket)
    assert len(aims) == 1
    c = aims[0]
    assert c.shot_type == SHOT_COMBINATION
    assert c.via_ball_id == 1 and c.target_id == 2
    assert c.cue_direction.x == pytest.approx(1.0, abs=1e-9)


def test_combination_shot_simulates_chain():
    cue = _cue(Vec2(-70, 0))
    ball_a = _target(Vec2(-30, 0), i=1)
    ball_b = _target(Vec2(20, 0), i=2)
    pocket = Pocket(0, Vec2(70, 0), 9.0)
    c = combination_aims(cue, ball_a, ball_b, pocket)[0]
    shot_cue = make_cue_ball_for_shot(cue, c.cue_direction, 0.7, P)
    res = simulate([shot_cue, ball_a, ball_b], P, pockets=[pocket], max_time=20.0)
    pairs = {(e.ball_id, e.other_id) for e in res.events if e.kind == "ball"}
    assert pairs, "combination shot must produce ball-ball collisions"
    # every affected ball has its own trajectory
    assert set(res.paths.keys()) == {0, 1, 2}


# ---------------------------------------------------------------------------
# Trick
# ---------------------------------------------------------------------------
def test_trick_aims_cover_all_rails():
    cue = _cue()
    target = _target()
    pocket = Pocket(2, Vec2(-120, 55), 8.0)
    aims = trick_aims(cue, target, pocket, P)
    assert len(aims) == 4
    assert all(a.shot_type == SHOT_TRICK for a in aims)


# ---------------------------------------------------------------------------
# Automatic
# ---------------------------------------------------------------------------
def test_auto_aims_ranked_and_non_empty():
    cue = _cue()
    target = _target()
    other = _target(Vec2(-20, 15), i=2)
    pocket = Pocket(0, Vec2(120, 55), 8.0)
    aims = auto_aims(cue, [cue, target, other], target, pocket, P)
    assert aims
    scores = [a.score for a in aims]
    assert scores == sorted(scores, reverse=True)
    assert SHOT_DIRECT in {a.shot_type for a in aims}


def test_build_candidates_dispatch():
    cue = _cue()
    target = _target()
    pocket = Pocket(0, Vec2(60, 0), 8.0)
    assert len(build_candidates(SHOT_DIRECT, cue, [cue, target], target, pocket, P)) == 1
    assert len(build_candidates(SHOT_BANK, cue, [cue, target], target, pocket, P)) == 4
    assert len(build_candidates(SHOT_TRICK, cue, [cue, target], target, pocket, P)) == 4
    assert len(build_candidates(SHOT_AUTO, cue, [cue, target], target, pocket, P)) >= 1
    assert build_candidates("nonsense", cue, [cue, target], target, pocket, P) == []
    assert build_candidates(SHOT_DIRECT, None, [target], target, pocket, P) == []


def test_build_candidates_combination_uses_other_balls():
    cue = _cue(Vec2(-70, 0))
    a = _target(Vec2(-30, 0), i=1)
    b = _target(Vec2(20, 0), i=2)
    pocket = Pocket(0, Vec2(70, 0), 8.0)
    out = build_candidates(SHOT_COMBINATION, cue, [cue, a, b], b, pocket, P)
    assert any(c.via_ball_id == 1 for c in out)


# ---------------------------------------------------------------------------
# Cue ball initialisation (CONFIRMED formula shape, ESTIMATED magnitude)
# ---------------------------------------------------------------------------
def test_cue_velocity_follows_direction_and_power():
    cue = _cue()
    d = Vec2(0.6, 0.8)
    c = make_cue_ball_for_shot(cue, d, 0.5, P)
    assert c.velocity.length() == pytest.approx(0.5 * P.max_cue_speed, rel=1e-9)
    assert c.velocity.normalized().x == pytest.approx(d.x, abs=1e-9)
    assert c.velocity.normalized().y == pytest.approx(d.y, abs=1e-9)


def test_cue_power_clamped():
    cue = _cue()
    c = make_cue_ball_for_shot(cue, Vec2(1, 0), 5.0, P)     # above 1.0
    assert c.velocity.length() == pytest.approx(P.max_cue_speed, rel=1e-9)
    c2 = make_cue_ball_for_shot(cue, Vec2(1, 0), -1.0, P)   # below 0.0
    assert c2.velocity.length() == pytest.approx(0.0, abs=1e-12)


def test_cue_spin_matches_reference_formula():
    """spin.x/spin.y/spin.z follow Prediction.cpp:651-656."""
    cue = _cue()
    d = Vec2(1.0, 0.0)
    spin = Vec2(0.5, 0.25)          # spinAmount.x (top/back), spinAmount.y (side)
    c = make_cue_ball_for_shot(cue, d, 1.0, P, spin=spin)
    r = P.ball_radius
    power = P.max_cue_speed
    sa_x = spin.x * P.max_cue_spin
    sa_y = spin.y * P.max_cue_spin
    v29 = -(sa_y * power) / r
    assert c.spin.x == pytest.approx(-(d.y * v29), abs=1e-9)
    assert c.spin.y == pytest.approx(d.x * v29, abs=1e-9)
    assert c.spin_z == pytest.approx(sa_x * power / r, abs=1e-9)


def test_cue_ball_for_shot_does_not_mutate_original():
    cue = _cue()
    before = cue.velocity.length()
    make_cue_ball_for_shot(cue, Vec2(1, 0), 1.0, P)
    assert cue.velocity.length() == before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
