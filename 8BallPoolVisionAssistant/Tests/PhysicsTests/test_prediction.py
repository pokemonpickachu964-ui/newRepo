"""Tests for complete trajectory prediction (Phase 7/8/9).

Verifies that every affected ball receives its own complete trajectory, that
collision / bounce / pocket-entry / stopping markers are produced, and that
multi-ball collision sequences are simulated to completion.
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
from PhysicsEngine.Physics.constants import (
    PhysicsParams, TABLE_WIDTH, TABLE_HEIGHT, BALL_RADIUS,
)
from TrajectoryEngine.prediction import (
    predict_shot, predict_candidates, BallTrajectory, TrajectoryPrediction,
)
from TrajectoryEngine.shot_analysis import (
    direct_aim, SHOT_DIRECT, SHOT_BANK, SHOT_COMBINATION, SHOT_TRICK, SHOT_AUTO,
)

P = PhysicsParams()
POCKETS = standard_pockets()


def setup_simple():
    cue = Ball(0, Vec2(-60, 0), Vec2(0, 0), ball_class="cue")
    target = Ball(1, Vec2(0, 0), Vec2(0, 0), ball_class="solid")
    return [cue, target]


def test_prediction_returns_trajectory_for_every_ball():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.6, P, target_id=1, pockets=POCKETS)
    assert set(pred.trajectories.keys()) == {0, 1}
    for traj in pred.trajectories.values():
        assert len(traj.points) >= 1
        assert traj.is_cue or traj.is_target


def test_cue_and_target_flags():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.6, P, target_id=1, pockets=POCKETS)
    assert pred.trajectories[0].is_cue is True
    assert pred.trajectories[1].is_target is True
    assert pred.cue_id == 0 and pred.target_id == 1


def test_trajectory_continues_past_first_collision():
    """The prediction must not stop at the first contact."""
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.8, P, target_id=1, pockets=POCKETS)
    kinds = {m.kind for m in pred.markers}
    assert "collision" in kinds, "collision marker expected"
    # both balls keep moving after the collision -> multiple path points
    assert len(pred.trajectories[0].points) > 5
    assert len(pred.trajectories[1].points) > 5
    # a final resting marker is present for the non-pocketed ball
    assert "stop" in kinds or "pocketed" in kinds


def test_prediction_completes_when_balls_stop():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.5, P, target_id=1, pockets=POCKETS)
    assert pred.completed is True
    assert pred.total_time > 0


def test_unaffected_ball_still_reported_with_static_path():
    cue = Ball(0, Vec2(-60, 0), Vec2(0, 0), ball_class="cue")
    target = Ball(1, Vec2(0, 0), Vec2(0, 0), ball_class="solid")
    far = Ball(2, Vec2(50, 40), Vec2(0, 0), ball_class="stripe")
    pred = predict_shot([cue, target, far], 0, Vec2(1, 0), 0.4, P, target_id=1, pockets=POCKETS)
    assert 2 in pred.trajectories
    assert pred.trajectories[2].start == pred.trajectories[2].end


def test_sequential_chain_all_balls_get_trajectories():
    """Cue -> A -> B -> C -> pocket: four independent trajectories."""
    cue = Ball(0, Vec2(-100, 0), Vec2(0, 0), ball_class="cue")
    a = Ball(1, Vec2(-60, 0), Vec2(0, 0), ball_class="solid")
    b = Ball(2, Vec2(-20, 0), Vec2(0, 0), ball_class="solid")
    c = Ball(3, Vec2(20, 0), Vec2(0, 0), ball_class="solid")
    pred = predict_shot([cue, a, b, c], 0, Vec2(1, 0), 0.9, P, target_id=3, pockets=POCKETS)
    assert set(pred.trajectories.keys()) == {0, 1, 2, 3}
    # each of the four balls has moved or has a defined path
    for i in range(4):
        assert pred.trajectories[i].points
    # multiple collision markers for the chain
    collisions = [m for m in pred.markers if m.kind == "collision"]
    assert len(collisions) >= 2


def test_cushion_bounce_markers_present():
    cue = Ball(0, Vec2(-60, -25), Vec2(0, 0), ball_class="cue")
    pred = predict_shot([cue], 0, Vec2(0.9, 0.45), 0.9, P, pockets=POCKETS)
    bounces = [m for m in pred.markers if m.kind == "bounce"]
    assert len(bounces) >= 1
    assert all(m.direction is not None for m in bounces)


def test_pocket_entry_and_pocketed_markers():
    cue = Ball(0, Vec2(-60, 0), Vec2(0, 0), ball_class="cue")
    target = Ball(1, Vec2(40, 0), Vec2(0, 0), ball_class="solid")
    pocket = Pocket(3, Vec2(60, 0), 9.0)
    aim = direct_aim(cue, target, pocket)
    pred = predict_shot([cue, target], 0, aim.cue_direction, 0.7, P,
                        target_id=1, pocket_index=3, pockets=[pocket])
    kinds = {m.kind for m in pred.markers}
    assert "pocket_enter" in kinds or "pocketed" in kinds
    assert pred.trajectories[1].pocketed is True
    assert pred.trajectories[1].pocket_index == 3


def test_stopping_positions_reported():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.4, P, target_id=1, pockets=POCKETS)
    for traj in pred.trajectories.values():
        assert traj.end is not None
    stop_ids = {m.ball_id for m in pred.markers if m.kind == "stop"}
    pocketed_ids = {m.ball_id for m in pred.markers if m.kind == "pocketed"}
    assert stop_ids | pocketed_ids >= {0, 1}


def test_direction_arrows_generated():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.8, P, target_id=1, pockets=POCKETS)
    arrows = [m for t in pred.trajectories.values() for m in t.markers if m.kind == "direction"]
    assert arrows
    assert all(a.direction.length() == pytest.approx(1.0, abs=1e-6) for a in arrows)


def test_trajectory_stays_inside_table():
    cue = Ball(0, Vec2(-60, -25), Vec2(0, 0), ball_class="cue")
    pred = predict_shot([cue], 0, Vec2(0.8, 0.6), 1.0, P, pockets=POCKETS,
                        max_time=20.0)
    bw = TABLE_WIDTH / 2 - BALL_RADIUS
    bh = TABLE_HEIGHT / 2 - BALL_RADIUS
    for t, pos in pred.trajectories[0].points:
        assert abs(pos.x) <= bw + 1e-6
        assert abs(pos.y) <= bh + 1e-6


def test_missing_cue_returns_warning_not_crash():
    target = Ball(1, Vec2(0, 0), Vec2(0, 0))
    pred = predict_shot([target], 99, Vec2(1, 0), 0.5, P)
    assert pred.trajectories == {}
    assert pred.warnings and "cue" in pred.warnings[0].lower()


def test_warnings_when_time_budget_exhausted():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 1.0, P, target_id=1,
                        pockets=POCKETS, max_time=0.05)
    assert pred.completed is False
    assert any("time limit" in w.lower() for w in pred.warnings)


def test_serialisation_round_trip():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.6, P, target_id=1, pockets=POCKETS)
    d = pred.to_dict()
    assert set(d.keys()) >= {"trajectories", "markers", "total_time", "completed"}
    assert "0" in d["trajectories"] and "1" in d["trajectories"]
    assert isinstance(d["events"], list)


def test_estimated_parameters_flagged():
    balls = setup_simple()
    pred = predict_shot(balls, 0, Vec2(1, 0), 0.6, P, target_id=1, pockets=POCKETS)
    assert pred.estimated_parameters_used is True


# ---------------------------------------------------------------------------
# Candidate prediction per shot type
# ---------------------------------------------------------------------------
def test_predict_candidates_direct():
    balls = setup_simple()
    pocket = Pocket(3, Vec2(60, 0), 9.0)
    out = predict_candidates(balls, 0, SHOT_DIRECT, P, target_id=1, pocket_index=3,
                             pockets=[pocket], power_fraction=0.6)
    assert len(out) == 1
    cand, pred = out[0]
    assert cand.shot_type == SHOT_DIRECT
    assert pred.trajectories


def test_predict_candidates_bank():
    balls = setup_simple()
    out = predict_candidates(balls, 0, SHOT_BANK, P, target_id=1, pocket_index=3,
                             pockets=POCKETS, power_fraction=0.8)
    assert len(out) == 4
    assert all(p.trajectories for _, p in out)


def test_predict_candidates_combination():
    cue = Ball(0, Vec2(-80, 0), Vec2(0, 0), ball_class="cue")
    a = Ball(1, Vec2(-40, 0), Vec2(0, 0), ball_class="solid")
    b = Ball(2, Vec2(20, 0), Vec2(0, 0), ball_class="solid")
    pocket = Pocket(3, Vec2(60, 0), 9.0)
    out = predict_candidates([cue, a, b], 0, SHOT_COMBINATION, P, target_id=2,
                             pocket_index=3, pockets=[pocket], power_fraction=0.7)
    assert len(out) >= 1
    cand, pred = out[0]
    assert cand.via_ball_id == 1
    assert set(pred.trajectories.keys()) == {0, 1, 2}


def test_predict_candidates_trick():
    balls = setup_simple()
    out = predict_candidates(balls, 0, SHOT_TRICK, P, target_id=1, pocket_index=2,
                             pockets=POCKETS, power_fraction=0.8)
    assert len(out) == 4


def test_predict_candidates_automatic_ranks_results():
    balls = setup_simple()
    out = predict_candidates(balls, 0, SHOT_AUTO, P, target_id=1, pocket_index=3,
                             pockets=POCKETS, power_fraction=0.7, max_candidates=6)
    assert out
    assert len(out) <= 6
    scores = [c.score for c, _ in out]
    assert scores == sorted(scores, reverse=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
