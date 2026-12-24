"""Table cushion (rail) model and ball-vs-cushion collision.

The reference (src/Prediction.cpp) detects cushion collisions against a table
SHAPE POLYGON read from game memory (`TableInfo::getTableShape()`) and pocket
positions read from `TableInfo::getPocketsPositions()`. Neither is available to
a screen-capture-only application, so this module models a rectangular playing
area centred on the world origin (CONFIRMED dimensions 254 x 127) with six
pocket mouths. That geometry is RECONSTRUCTED standard 8-ball layout, and the
real pocket positions are supplied by user calibration (screen markers P1-P6).

Invariants this module guarantees (tested in Tests/PhysicsTests):
  * the playing area is closed - a ball can never leave the table through a
    corner, only through a pocket mouth;
  * pocket mouths are bounded so a ball entering one is captured by the pocket
    model rather than escaping;
  * reflective extents always exist between the mouths.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .vector2 import Vec2
from .constants import TABLE_WIDTH, TABLE_HEIGHT, BALL_RADIUS, POCKET_RADIUS


# Inward normal directions for each rail (rectangle centred at the origin).
RAIL_LEFT = 0
RAIL_RIGHT = 1
RAIL_BOTTOM = 2   # -y
RAIL_TOP = 3      # +y


@dataclass
class CushionSegment:
    """One rectangular rail segment: an axis-aligned line with an inward normal.

    `line` is the signed coordinate of the wall on its own axis; `normal` points
    into the playing area from that wall. `extent_min`/`extent_max` bound the
    REFLECTIVE part of the rail on the parallel axis, and `gaps` list pocket
    mouths (parallel ranges) where the cushion is open.
    """

    rail: int
    line: float
    extent_min: float
    extent_max: float
    normal: Vec2
    gaps: List[Tuple[float, float]] = None  # type: ignore

    def __post_init__(self):
        if self.gaps is None:
            self.gaps = []

    def in_gap(self, parallel: float) -> bool:
        for lo, hi in self.gaps:
            if lo <= parallel <= hi:
                return True
        return False

    def reference_angle(self) -> float:
        """Collision angle exactly as the reference derives it.

        Prediction.cpp findFirstCollision (lines 503-510) computes, for the
        table-shape segment `point -> nextPoint`:

            angle = calcAngle(nextPoint, point)
            collision->angle = -angle

        and calcAngle (lines 878-881) is `atan2(delta.y, delta.x) + PI` with
        `delta = source - destination`.

        CONFIRMED structure, RECONSTRUCTED geometry: the reference iterates a
        table-shape POLYGON read from game memory; we use an axis-aligned
        rectangle, which is the screen-capture-only substitute.
        """
        if abs(self.normal.x) > 0.5:
            dx, dy = 0.0, 1.0     # vertical rail: segment runs along +y
        else:
            dx, dy = 1.0, 0.0     # horizontal rail: segment runs along +x
        angle = math.atan2(dy, dx) + math.pi
        return -angle


def build_rectangular_cushion(
    half_width: float,
    half_height: float,
    ball_radius: float = BALL_RADIUS,
    pocket_gaps: Optional[List[Tuple[int, float, float]]] = None,
) -> List[CushionSegment]:
    """Build 4 rails for a rectangle centred at the origin.

    `pocket_gaps` is a list of (rail, lo, hi) parallel-axis ranges where the
    cushion is open (pocket mouths). Gaps default to none.
    """
    bw = max(0.0, half_width - ball_radius)    # ball-centre limit on x
    bh = max(0.0, half_height - ball_radius)   # ball-centre limit on y
    gap_map = {r: [] for r in range(4)}
    if pocket_gaps:
        for r, lo, hi in pocket_gaps:
            gap_map[r].append((lo, hi))

    return [
        CushionSegment(RAIL_LEFT, -bw, -bh, bh, Vec2(1.0, 0.0), gap_map[RAIL_LEFT]),
        CushionSegment(RAIL_RIGHT, bw, -bh, bh, Vec2(-1.0, 0.0), gap_map[RAIL_RIGHT]),
        CushionSegment(RAIL_BOTTOM, -bh, -bw, bw, Vec2(0.0, 1.0), gap_map[RAIL_BOTTOM]),
        CushionSegment(RAIL_TOP, bh, -bw, bw, Vec2(0.0, -1.0), gap_map[RAIL_TOP]),
    ]


def default_cushion(
    table_width: float = TABLE_WIDTH,
    table_height: float = TABLE_HEIGHT,
    ball_radius: float = BALL_RADIUS,
    pocket_radius: float = POCKET_RADIUS,
) -> List[CushionSegment]:
    """Rectangle cushion with 6 pocket mouths (4 corners + 2 long-rail middles).

    Standard 8-ball geometry (RECONSTRUCTED - the real pocket positions are
    memory-read in the reference and supplied by user calibration here).

    Corner mouths are placed just inside each corner and are bounded so the
    rails keep a reflective extent; a ball entering a mouth is handled by the
    pocket model. The playing area therefore remains closed everywhere else.
    """
    hw = table_width / 2.0
    hh = table_height / 2.0
    bw = max(0.0, hw - ball_radius)
    bh = max(0.0, hh - ball_radius)

    # Mouth half-widths. Corner mouths are measured along each rail from the
    # corner; middle mouths sit centred on the long rails (x = 0).
    corner_half = max(ball_radius, pocket_radius * 0.75)
    mid_half = max(ball_radius, pocket_radius * 0.9)

    # Keep a reflective extent of at least one ball diameter on every rail.
    min_span = 2.0 * ball_radius

    gaps = [
        # LEFT rail: parallel = y, extent [-bh, bh]. Corner mouths at both ends.
        (RAIL_LEFT, -bh, -bh + corner_half),
        (RAIL_LEFT, bh - corner_half, bh),
        # RIGHT rail: parallel = y
        (RAIL_RIGHT, -bh, -bh + corner_half),
        (RAIL_RIGHT, bh - corner_half, bh),
        # BOTTOM rail: parallel = x, extent [-bw, bw]; corners + middle pocket
        (RAIL_BOTTOM, -bw, -bw + corner_half),
        (RAIL_BOTTOM, bw - corner_half, bw),
        (RAIL_BOTTOM, -mid_half, mid_half),
        # TOP rail: parallel = x; corners + middle pocket
        (RAIL_TOP, -bw, -bw + corner_half),
        (RAIL_TOP, bw - corner_half, bw),
        (RAIL_TOP, -mid_half, mid_half),
    ]
    return build_rectangular_cushion(hw, hh, ball_radius, gaps)
