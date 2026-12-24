"""Ball and BallState used by the physics simulation.

Derived from src/Prediction.cpp / src/Ball.h. World units (see constants.py).
Spin is represented as a 2D vector (spin.x, spin.y) in the table plane plus a
vertical-axis spin component (spin.z) as in the reference.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import math

from .vector2 import Vec2
from .constants import BALL_RADIUS, POCKET_STATE_ON_TABLE


@dataclass
class Ball:
    """A physical ball with position, velocity and spin.

    Reference (src/Ball.h) fields we keep:
      position (world X/Y), velocity, spin {x,y,z}, radius, pocket state.
    We do NOT keep any memory offsets.
    """

    id: int
    position: Vec2
    velocity: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))
    # spin in the table plane (x,y) and about the vertical axis (z)
    spin: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))
    spin_z: float = 0.0
    radius: float = BALL_RADIUS
    pocket_state: int = POCKET_STATE_ON_TABLE  # 1 on table, 2 falling, 3 pocketed
    ball_class: str = "unknown"               # cue/solid/stripe/eight
    active: bool = True

    def is_moving(self, rest_speed: float, rest_spin: float) -> bool:
        return (self.velocity.length() > rest_speed or
                self.spin.length() > rest_spin or
                abs(self.spin_z) > rest_spin)

    def speed(self) -> float:
        return self.velocity.length()

    def clone(self) -> "Ball":
        return Ball(
            id=self.id,
            position=self.position,
            velocity=self.velocity,
            spin=self.spin,
            spin_z=self.spin_z,
            radius=self.radius,
            pocket_state=self.pocket_state,
            ball_class=self.ball_class,
            active=self.active,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "position": self.position.to_tuple(),
            "velocity": self.velocity.to_tuple(),
            "spin": self.spin.to_tuple(),
            "spin_z": self.spin_z,
            "radius": self.radius,
            "pocket_state": self.pocket_state,
            "ball_class": self.ball_class,
            "active": self.active,
        }

    @staticmethod
    def from_dict(d: dict) -> "Ball":
        b = Ball(
            id=int(d["id"]),
            position=Vec2.from_tuple(d["position"]),
            velocity=Vec2.from_tuple(d.get("velocity", (0, 0))),
            spin=Vec2.from_tuple(d.get("spin", (0, 0))),
            spin_z=float(d.get("spin_z", 0.0)),
            radius=float(d.get("radius", BALL_RADIUS)),
            pocket_state=int(d.get("pocket_state", POCKET_STATE_ON_TABLE)),
            ball_class=d.get("ball_class", "unknown"),
            active=bool(d.get("active", True)),
        )
        return b
