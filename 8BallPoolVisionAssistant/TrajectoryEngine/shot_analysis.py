"""Shot analysis: aim-direction solvers for direct, bank, combination and trick shots.

Given the cue ball, a chosen target ball and a chosen pocket (all in table
world units, origin at table center), these solvers produce candidate aim
directions (unit vectors) and a name for the shot type. The actual physics
simulation is then run along each candidate to verify and visualise the result.

All geometry is derived from first principles + the extracted physics constants;
nothing here reads game memory.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math

from PhysicsEngine.Physics.vector2 import Vec2
from PhysicsEngine.Physics.ball import Ball
from PhysicsEngine.Physics.pocket import Pocket
from PhysicsEngine.Physics.constants import PhysicsParams
from PhysicsEngine.Physics.cushion import default_cushion, RAIL_LEFT, RAIL_RIGHT, RAIL_BOTTOM, RAIL_TOP

SHOT_DIRECT = "direct"
SHOT_BANK = "bank"
SHOT_COMBINATION = "combination"
SHOT_TRICK = "trick"
SHOT_AUTO = "automatic"


@dataclass
class AimCandidate:
    """A candidate shot: the cue-ball launch direction and its classification."""
    shot_type: str
    cue_direction: Vec2          # unit vector, cue-ball initial direction
    target_id: Optional[int]
    pocket_index: Optional[int]
    via_ball_id: Optional[int] = None   # for combination
    bank_rail: Optional[int] = None    # for bank shots
    score: float = 0.0                 # higher = better (auto ordering)
    description: str = ""


def _unit(v: Vec2) -> Vec2:
    n = v.length()
    return Vec2(0, 0) if n < 1e-12 else v / n


# ---------------------------------------------------------------------------
# Direct shot: aim cue so that, at the ghost-ball contact, the target leaves
# along the line to the pocket (for a ball-center to ball-center transfer).
# ---------------------------------------------------------------------------
def direct_aim(cue: Ball, target: Ball, pocket: Pocket) -> Optional[AimCandidate]:
    """Ghost-ball aim for a direct pot of `target` into `pocket`."""
    to_pocket = _unit(pocket.center - target.position)
    # ghost ball position: behind target along the pocket line, one diameter back
    ghost = target.position - to_pocket * (2.0 * target.radius)
    aim_vec = ghost - cue.position
    if aim_vec.length() < 1e-6:
        return None
    d = _unit(aim_vec)
    # score by alignment (how close cue->ghost is to a clean line) and distance
    score = 1.0 / (1.0 + aim_vec.length() * 0.01)
    return AimCandidate(
        shot_type=SHOT_DIRECT, cue_direction=d, target_id=target.id,
        pocket_index=pocket.index, score=score,
        description=f"Direct: pocket {pocket.index + 1} with ball {target.id}",
    )


# ---------------------------------------------------------------------------
# Bank shot: cue -> target -> cushion -> pocket. We reflect the pocket across
# each cushion to find the ghost-ball direction that sends the target off that
# rail and into the pocket. (Single-rail bank.)
# ---------------------------------------------------------------------------
def _reflect_point_across_rail(p: Vec2, rail: int, hw: float, hh: float) -> Optional[Vec2]:
    if rail == RAIL_LEFT:
        return Vec2(-hw - (p.x - (-hw)), p.y)
    if rail == RAIL_RIGHT:
        return Vec2(hw - (p.x - hw), p.y)
    if rail == RAIL_BOTTOM:
        return Vec2(p.x, -hh - (p.y - (-hh)))
    if rail == RAIL_TOP:
        return Vec2(p.x, hh - (p.y - hh))
    return None


def bank_aims(cue: Ball, target: Ball, pocket: Pocket, params: PhysicsParams,
              cushions=None) -> List[AimCandidate]:
    """Single-rail bank candidates: reflect the pocket over each rail."""
    hw = params.table_width / 2.0 - params.ball_radius
    hh = params.table_height / 2.0 - params.ball_radius
    out: List[AimCandidate] = []
    # rail coordinate mapping for reflection uses the ball-center limit plane
    rails = [RAIL_LEFT, RAIL_RIGHT, RAIL_BOTTOM, RAIL_TOP]
    for rail in rails:
        if rail in (RAIL_LEFT, RAIL_RIGHT):
            wall = hw if rail == RAIL_RIGHT else -hw
            if rail == RAIL_RIGHT:
                mirrored = Vec2(2 * wall - pocket.center.x, pocket.center.y)
            else:
                mirrored = Vec2(2 * wall - pocket.center.x, pocket.center.y)
        else:
            wall = hh if rail == RAIL_TOP else -hh
            mirrored = Vec2(pocket.center.x, 2 * wall - pocket.center.y)
        # target must travel toward the mirrored pocket; ghost ball for that line
        to_mirrored = _unit(mirrored - target.position)
        ghost = target.position - to_mirrored * (2.0 * target.radius)
        aim_vec = ghost - cue.position
        if aim_vec.length() < 1e-6:
            continue
        d = _unit(aim_vec)
        # the bank is only sensible if the reflection point lies on the rail
        out.append(AimCandidate(
            shot_type=SHOT_BANK, cue_direction=d, target_id=target.id,
            pocket_index=pocket.index, bank_rail=rail,
            score=0.5 / (1.0 + aim_vec.length() * 0.01),
            description=f"Bank off rail {rail + 1}: pocket {pocket.index + 1} with ball {target.id}",
        ))
    return out


# ---------------------------------------------------------------------------
# Combination shot: cue -> ball A -> ball B -> pocket.
# ---------------------------------------------------------------------------
def combination_aims(cue: Ball, ball_a: Ball, ball_b: Ball, pocket: Pocket) -> List[AimCandidate]:
    """Cue hits ball_a, ball_a drives ball_b into the pocket."""
    out: List[AimCandidate] = []
    # ball_b must travel to pocket: ghost behind ball_b
    to_pocket = _unit(pocket.center - ball_b.position)
    ghost_b = ball_b.position - to_pocket * (2.0 * ball_b.radius)
    # ball_a must travel to ghost_b: ghost behind ball_a
    a_to_ghostb = _unit(ghost_b - ball_a.position)
    if a_to_ghostb.length() < 1e-9:
        return out
    ghost_a = ball_a.position - a_to_ghostb * (2.0 * ball_a.radius)
    aim_vec = ghost_a - cue.position
    if aim_vec.length() < 1e-6:
        return out
    d = _unit(aim_vec)
    out.append(AimCandidate(
        shot_type=SHOT_COMBINATION, cue_direction=d, target_id=ball_b.id,
        pocket_index=pocket.index, via_ball_id=ball_a.id,
        score=0.4 / (1.0 + aim_vec.length() * 0.01),
        description=f"Combination: cue->{ball_a.id}->{ball_b.id}->pocket {pocket.index + 1}",
    ))
    return out


# ---------------------------------------------------------------------------
# Trick shot: cushion-first kick shots (cue -> rail -> target -> pocket).
# ---------------------------------------------------------------------------
def trick_aims(cue: Ball, target: Ball, pocket: Pocket, params: PhysicsParams) -> List[AimCandidate]:
    """Cue ball is played off one rail first, then into the target toward pocket."""
    hw = params.table_width / 2.0 - params.ball_radius
    hh = params.table_height / 2.0 - params.ball_radius
    out: List[AimCandidate] = []
    for rail in [RAIL_LEFT, RAIL_RIGHT, RAIL_BOTTOM, RAIL_TOP]:
        # mirror the TARGET across the rail, then mirror again concept:
        # We want: cue -> rail -> ghost(target toward pocket).
        to_pocket = _unit(pocket.center - target.position)
        ghost = target.position - to_pocket * (2.0 * target.radius)
        # reflect ghost across the rail -> cue should aim at the reflected ghost
        if rail in (RAIL_LEFT, RAIL_RIGHT):
            wall = hw if rail == RAIL_RIGHT else -hw
            refl = Vec2(2 * wall - ghost.x, ghost.y)
        else:
            wall = hh if rail == RAIL_TOP else -hh
            refl = Vec2(ghost.x, 2 * wall - ghost.y)
        aim_vec = refl - cue.position
        if aim_vec.length() < 1e-6:
            continue
        d = _unit(aim_vec)
        out.append(AimCandidate(
            shot_type=SHOT_TRICK, cue_direction=d, target_id=target.id,
            pocket_index=pocket.index, bank_rail=rail,
            score=0.3 / (1.0 + aim_vec.length() * 0.01),
            description=f"Trick (kick off rail {rail + 1}): pocket {pocket.index + 1} with ball {target.id}",
        ))
    return out


# ---------------------------------------------------------------------------
# Automatic: gather direct + bank + (best) combination and rank by score.
# ---------------------------------------------------------------------------
def auto_aims(cue: Ball, balls: List[Ball], target: Ball, pocket: Pocket,
              params: PhysicsParams) -> List[AimCandidate]:
    out: List[AimCandidate] = []
    d = direct_aim(cue, target, pocket)
    if d:
        out.append(d)
    out.extend(bank_aims(cue, target, pocket, params))
    # combination via each other object ball
    for b in balls:
        if b.id in (cue.id, target.id) or not b.active:
            continue
        out.extend(combination_aims(cue, b, target, pocket))
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def build_candidates(shot_type: str, cue: Ball, balls: List[Ball], target: Optional[Ball],
                     pocket: Optional[Pocket], params: PhysicsParams) -> List[AimCandidate]:
    """Dispatch used by the UI/wizard to obtain aim candidates for a shot type."""
    if cue is None:
        return []
    if shot_type == SHOT_AUTO:
        if target is not None and pocket is not None:
            return auto_aims(cue, balls, target, pocket, params)
        # try every target/pocket pair if unspecified
        out: List[AimCandidate] = []
        for t in balls:
            if t.id == cue.id or not t.active:
                continue
            for p in _default_pockets(params):
                out.extend(auto_aims(cue, balls, t, p, params))
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:12]
    if target is None or pocket is None:
        return []
    if shot_type == SHOT_DIRECT:
        d = direct_aim(cue, target, pocket)
        return [d] if d else []
    if shot_type == SHOT_BANK:
        return bank_aims(cue, target, pocket, params)
    if shot_type == SHOT_COMBINATION:
        out = []
        for b in balls:
            if b.id in (cue.id, target.id) or not b.active:
                continue
            out.extend(combination_aims(cue, b, target, pocket))
        return out
    if shot_type == SHOT_TRICK:
        return trick_aims(cue, target, pocket, params)
    return []


def _default_pockets(params: PhysicsParams) -> List[Pocket]:
    from PhysicsEngine.Physics.pocket import standard_pockets
    return standard_pockets(params.table_width, params.table_height, params.pocket_radius)


def make_cue_ball_for_shot(cue: Ball, direction: Vec2, power_fraction: float,
                           params: PhysicsParams, spin: Optional[Vec2] = None) -> Ball:
    """Return a cue ball with the initial velocity/spin for the given shot.

    Follows the reference initialisation (Prediction.cpp:649-656):

        v29 = -(spinAmount.y * power) / r
        velocity = (cos(angle) * power, sin(angle) * power)
        spin.x = -(sin(angle) * v29)
        spin.y =  (cos(angle) * v29)
        spin.z = spinAmount.x * power / r

    CONFIRMED formula shape; the magnitude mapping `power -> world speed` is
    ESTIMATED because the reference's `scalePower()` / `getSpinAmount()` bodies
    are not in the supplied source and the real values are read from game
    memory. `power_fraction` in [0, 1] is multiplied by the configurable
    `max_cue_speed`; `spin.x` (top/back) and `spin.y` (side) are scaled by the
    configurable `max_cue_spin`.
    """
    c = cue.clone()
    d = _unit(direction)
    power = max(0.0, min(1.0, power_fraction)) * params.max_cue_speed
    r = params.ball_radius
    c.velocity = Vec2(d.x * power, d.y * power)

    sa_x = 0.0
    sa_y = 0.0
    if spin is not None and params.enable_spin:
        sa_x = spin.x * params.max_cue_spin
        sa_y = spin.y * params.max_cue_spin

    v29 = -(sa_y * power) / r
    c.spin = Vec2(-(d.y * v29), (d.x * v29))
    c.spin_z = sa_x * power / r
    return c
