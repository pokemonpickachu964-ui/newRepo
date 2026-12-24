"""2D vector math used by the physics engine.

Pure-python, dependency-free implementation so it can run anywhere
(including the Linux CI sandbox) and be mirrored 1:1 in C#.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import math


@dataclass
class Vec2:
    x: float = 0.0
    y: float = 0.0

    # --- construction helpers -------------------------------------------------
    @staticmethod
    def of(x: float, y: float) -> "Vec2":
        return Vec2(x, y)

    # --- operators ------------------------------------------------------------
    def __add__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, s: float) -> "Vec2":
        return Vec2(self.x * s, self.y * s)

    def __rmul__(self, s: float) -> "Vec2":
        return Vec2(self.x * s, self.y * s)

    def __truediv__(self, s: float) -> "Vec2":
        return Vec2(self.x / s, self.y / s)

    def __neg__(self) -> "Vec2":
        return Vec2(-self.x, -self.y)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Vec2):
            return NotImplemented
        return self.x == o.x and self.y == o.y

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    # --- properties -----------------------------------------------------------
    def length_sq(self) -> float:
        return self.x * self.x + self.y * self.y

    def length(self) -> float:
        return math.sqrt(self.length_sq())

    def dot(self, o: "Vec2") -> float:
        return self.x * o.x + self.y * o.y

    def cross(self, o: "Vec2") -> float:
        """Z component of the 3D cross product (scalar)."""
        return self.x * o.y - self.y * o.x

    def normalized(self) -> "Vec2":
        l = self.length()
        if l < 1e-12:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / l, self.y / l)

    def perpendicular(self) -> "Vec2":
        """90 degrees counter-clockwise."""
        return Vec2(-self.y, self.x)

    def distance_to(self, o: "Vec2") -> float:
        return (self - o).length()

    def angle(self) -> float:
        return math.atan2(self.y, self.x)

    def rotated(self, rad: float) -> "Vec2":
        c = math.cos(rad)
        s = math.sin(rad)
        return Vec2(self.x * c - self.y * s, self.x * s + self.y * c)

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @staticmethod
    def from_tuple(t) -> "Vec2":
        return Vec2(float(t[0]), float(t[1]))

    def __repr__(self) -> str:
        return f"Vec2({self.x:.4f}, {self.y:.4f})"
