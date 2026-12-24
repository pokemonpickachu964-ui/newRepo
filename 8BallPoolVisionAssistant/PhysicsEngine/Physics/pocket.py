"""Pocket model.

The reference reads pocket centers and radii from game memory (src/TableInfo.cpp
-> Offsets.h) and is therefore unavailable. We expose them as configurable
entities supplied by the calibration layer. Pocket capture behavior itself
(speed attraction + capture radius) is EXACT from src/Prediction.cpp.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List

from .vector2 import Vec2
from .constants import POCKET_RADIUS, POCKET_STATE_ON_TABLE, POCKET_STATE_FALLING


@dataclass
class Pocket:
    index: int
    center: Vec2
    radius: float = POCKET_RADIUS

    def to_dict(self) -> dict:
        return {"index": self.index, "center": self.center.to_tuple(), "radius": self.radius}

    @staticmethod
    def from_dict(d: dict) -> "Pocket":
        return Pocket(int(d["index"]), Vec2.from_tuple(d["center"]), float(d.get("radius", POCKET_RADIUS)))


def standard_pockets(
    table_width: float = 254.0,
    table_height: float = 127.0,
    radius: float = POCKET_RADIUS,
    ball_radius: float = None,
) -> List[Pocket]:
    """Default 6-pocket layout: 4 corners + 2 middle of the long rails.

    RECONSTRUCTED geometry. The reference reads the real pocket positions from
    game memory (`TableInfo::getPocketsPositions()`), which a screen-capture-only
    application must never do; the real positions come from user calibration
    (screen markers P1-P6).

    Corner pockets are placed just INSIDE the ball-centre limits so that a ball
    entering a corner mouth is reliably captured instead of escaping the table.
    This keeps the pocket model consistent with the cushion mouths in
    cushion.default_cushion.
    """
    from .constants import BALL_RADIUS as _BR
    if ball_radius is None:
        ball_radius = _BR
    hw = table_width / 2.0 - ball_radius    # ball-centre limit on x
    hh = table_height / 2.0 - ball_radius   # ball-centre limit on y
    # corner centres sit a little inside the ball-centre limit, on the diagonal
    inset = radius * 0.25
    return [
        Pocket(0, Vec2(-(hw - inset), -(hh - inset)), radius),  # bottom-left
        Pocket(1, Vec2(hw - inset, -(hh - inset)), radius),     # bottom-right
        Pocket(2, Vec2(-(hw - inset), hh - inset), radius),     # top-left
        Pocket(3, Vec2(hw - inset, hh - inset), radius),        # top-right
        Pocket(4, Vec2(0.0, -(hh - inset)), radius),            # bottom-middle
        Pocket(5, Vec2(0.0, hh - inset), radius),               # top-middle
    ]
