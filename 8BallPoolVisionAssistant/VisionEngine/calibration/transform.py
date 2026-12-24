"""Table coordinate system: screen pixels <-> table world units.

The physics engine works in reference world units where the table centre is the
origin and the playing area is TABLE_WIDTH x TABLE_HEIGHT (CONFIRMED from the
reference source: 254 x 127, origin at the centre). This module converts between
screen pixels and those world units for any screen resolution, window position,
DPI scaling and table perspective.

The mapping supports:
  * a rectangular playing area at an arbitrary screen position and size,
  * an optional full perspective transform (four arbitrary table corners),
  * DPI scale factors,
  * non-uniform scale (the fit is computed per axis).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import math

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a hard runtime dep of the vision layer
    np = None

TABLE_WIDTH = 254.0     # CONFIRMED (src/TableInfo.h)
TABLE_HEIGHT = 127.0    # CONFIRMED (src/TableInfo.h)


Point = Tuple[float, float]


@dataclass
class ScreenRect:
    """Axis-aligned rectangle in screen pixels (the captured playing area)."""
    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def centre(self) -> Point:
        return (self.left + self.width / 2.0, self.top + self.height / 2.0)

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x <= self.right and self.top <= y <= self.bottom

    def to_dict(self) -> dict:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}

    @staticmethod
    def from_dict(d: dict) -> "ScreenRect":
        return ScreenRect(float(d["left"]), float(d["top"]), float(d["width"]), float(d["height"]))


@dataclass
class TableTransform:
    """Converts between screen pixels and table world units.

    Two modes:
      * axis-aligned  - a ScreenRect for the playing area (fast path)
      * perspective   - four screen corners in order
                        [top-left, top-right, bottom-right, bottom-left]
                        mapped onto the world rectangle.

    `dpi_scale` is stored so the UI can display correct values; conversions here
    already operate in the same pixel space as the captured frame.
    """

    rect: ScreenRect
    world_width: float = TABLE_WIDTH
    world_height: float = TABLE_HEIGHT
    corners: Optional[List[Point]] = None      # TL, TR, BR, BL in screen px
    dpi_scale: float = 1.0
    _matrix: Optional[object] = field(default=None, repr=False, compare=False)
    _inverse: Optional[object] = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @staticmethod
    def from_rect(left: float, top: float, width: float, height: float,
                  dpi_scale: float = 1.0) -> "TableTransform":
        return TableTransform(ScreenRect(left, top, width, height), dpi_scale=dpi_scale)

    @staticmethod
    def from_corners(corners: Sequence[Point], world_width: float = TABLE_WIDTH,
                     world_height: float = TABLE_HEIGHT,
                     dpi_scale: float = 1.0) -> "TableTransform":
        if len(corners) != 4:
            raise ValueError("Exactly four table corners are required (TL, TR, BR, BL).")
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        rect = ScreenRect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        t = TableTransform(rect, world_width, world_height,
                           [(float(c[0]), float(c[1])) for c in corners], dpi_scale)
        t._build_perspective()
        return t

    def _build_perspective(self) -> None:
        """Pre-compute the homography between world rectangle and screen quad."""
        if np is None or not self.corners:
            return
        w2 = self.world_width / 2.0
        h2 = self.world_height / 2.0
        # world corners (y up) in the same order TL, TR, BR, BL
        world = np.array([[-w2, h2], [w2, h2], [w2, -h2], [-w2, -h2]], dtype=np.float64)
        screen = np.array(self.corners, dtype=np.float64)
        H = _homography(world, screen)          # world -> screen
        self._matrix = H
        try:
            self._inverse = np.linalg.inv(H) if H is not None else None
        except np.linalg.LinAlgError:
            self._inverse = None

    # ------------------------------------------------------------------
    # Scale factors
    # ------------------------------------------------------------------
    @property
    def scale_x(self) -> float:
        """Screen pixels per world unit on x."""
        if self.world_width <= 0:
            return 1.0
        return self.rect.width / self.world_width

    @property
    def scale_y(self) -> float:
        if self.world_height <= 0:
            return 1.0
        return self.rect.height / self.world_height

    @property
    def uniform_scale(self) -> float:
        """Average pixels-per-world-unit, used to convert radii."""
        return (self.scale_x + self.scale_y) / 2.0

    @property
    def has_perspective(self) -> bool:
        return self.corners is not None and self._matrix is not None

    @property
    def is_valid(self) -> bool:
        return (self.rect.width > 1 and self.rect.height > 1
                and self.world_width > 0 and self.world_height > 0)

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def screen_to_world(self, x: float, y: float) -> Point:
        """Screen pixel -> table world units (origin at table centre, y up)."""
        if self.has_perspective and self._inverse is not None:
            p = _apply_homography(self._inverse, (x, y))
            if p is not None:
                return p
        cx, cy = self.rect.centre
        wx = (x - cx) / self.scale_x
        wy = -(y - cy) / self.scale_y      # screen y grows downward, world y grows up
        return (wx, wy)

    def world_to_screen(self, wx: float, wy: float) -> Point:
        """Table world units -> screen pixel."""
        if self.has_perspective and self._matrix is not None:
            p = _apply_homography(self._matrix, (wx, wy))
            if p is not None:
                return p
        cx, cy = self.rect.centre
        x = cx + wx * self.scale_x
        y = cy - wy * self.scale_y
        return (x, y)

    def screen_radius_to_world(self, r_px: float) -> float:
        return r_px / self.uniform_scale if self.uniform_scale > 0 else r_px

    def world_radius_to_screen(self, r_world: float) -> float:
        return r_world * self.uniform_scale

    def screen_length_to_world(self, d_px: float) -> float:
        return d_px / self.uniform_scale if self.uniform_scale > 0 else d_px

    def world_length_to_screen(self, d_world: float) -> float:
        return d_world * self.uniform_scale

    def is_on_table(self, x: float, y: float, margin_px: float = 0.0) -> bool:
        if self.has_perspective:
            wx, wy = self.screen_to_world(x, y)
            return (abs(wx) <= self.world_width / 2.0 + self.screen_radius_to_world(margin_px)
                    and abs(wy) <= self.world_height / 2.0 + self.screen_radius_to_world(margin_px))
        return self.rect.contains(x, y) or (
            self.rect.left - margin_px <= x <= self.rect.right + margin_px
            and self.rect.top - margin_px <= y <= self.rect.bottom + margin_px)

    # ------------------------------------------------------------------
    # Serialisation (calibration profiles)
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "rect": self.rect.to_dict(),
            "world_width": self.world_width,
            "world_height": self.world_height,
            "corners": [list(c) for c in self.corners] if self.corners else None,
            "dpi_scale": self.dpi_scale,
        }

    @staticmethod
    def from_dict(d: dict) -> "TableTransform":
        corners = d.get("corners")
        if corners:
            return TableTransform.from_corners(
                [(float(c[0]), float(c[1])) for c in corners],
                float(d.get("world_width", TABLE_WIDTH)),
                float(d.get("world_height", TABLE_HEIGHT)),
                float(d.get("dpi_scale", 1.0)))
        rect = ScreenRect.from_dict(d["rect"])
        return TableTransform(rect,
                              float(d.get("world_width", TABLE_WIDTH)),
                              float(d.get("world_height", TABLE_HEIGHT)),
                              None, float(d.get("dpi_scale", 1.0)))


def _homography(src, dst):
    """DLT homography mapping src points to dst points (needs numpy)."""
    if np is None:
        return None
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    try:
        _, _, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    H = Vt[-1].reshape(3, 3)
    if abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def _apply_homography(H, p: Point) -> Optional[Point]:
    if np is None:
        return None
    v = np.array([p[0], p[1], 1.0], dtype=np.float64)
    r = H @ v
    if abs(r[2]) < 1e-12:
        return None
    return (float(r[0] / r[2]), float(r[1] / r[2]))


def table_aspect_ratio() -> float:
    """CONFIRMED playing-area aspect ratio (254 / 127 = 2.0)."""
    return TABLE_WIDTH / TABLE_HEIGHT
