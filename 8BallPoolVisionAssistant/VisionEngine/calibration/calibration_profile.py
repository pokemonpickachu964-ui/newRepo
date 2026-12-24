"""Table and pocket calibration profiles (manual calibration, saved locally).

Requirement 5: manual calibration must let the user place four corners, adjust
boundary lines, adjust cushion boundaries, place exactly six circular pocket
markers (P1-P6), drag each independently, resize them, reposition centres, and
reset / save / reload. Manual calibration must take priority over unreliable
automatic results.

Profiles are stored as JSON in the local application data folder.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

from VisionEngine.calibration.transform import ScreenRect, TableTransform

POCKET_LABELS = ["P1", "P2", "P3", "P4", "P5", "P6"]

# Canonical order, matching VisionEngine.detection.table_detector.POCKET_LABELS
POCKET_NAMES = {
    0: "bottom-left",
    1: "bottom-right",
    2: "top-left",
    3: "top-right",
    4: "bottom-middle",
    5: "top-middle",
}

SOURCE_AUTO = "automatic"
SOURCE_MANUAL = "manual"


@dataclass
class PocketMarker:
    """One draggable circular pocket marker, in screen pixels."""
    index: int                       # 0..5 -> P1..P6
    center: Tuple[float, float]
    radius: float
    label: str = ""
    source: str = SOURCE_MANUAL

    def __post_init__(self):
        if not self.label:
            self.label = POCKET_LABELS[self.index] if 0 <= self.index < 6 else f"P{self.index + 1}"

    def to_dict(self) -> dict:
        return {"index": self.index, "center": list(self.center), "radius": self.radius,
                "label": self.label, "source": self.source}

    @staticmethod
    def from_dict(d: dict) -> "PocketMarker":
        return PocketMarker(int(d["index"]),
                            (float(d["center"][0]), float(d["center"][1])),
                            float(d["radius"]), d.get("label", ""),
                            d.get("source", SOURCE_MANUAL))


@dataclass
class CushionLines:
    """Four draggable boundary lines in screen pixels."""
    top: float = 0.0
    bottom: float = 0.0
    left: float = 0.0
    right: float = 0.0
    # optional inset of the cushion face from the detected playing area (px)
    inset: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "CushionLines":
        return CushionLines(**{k: float(v) for k, v in d.items() if k in
                               ("top", "bottom", "left", "right", "inset")})


@dataclass
class CalibrationProfile:
    """A complete table calibration that can be saved and reloaded."""
    name: str = "default"
    source: str = SOURCE_MANUAL           # manual always wins when present
    rect: ScreenRect = field(default_factory=lambda: ScreenRect(0, 0, 0, 0))
    corners: Optional[List[Tuple[float, float]]] = None   # TL, TR, BR, BL
    cushion_lines: CushionLines = field(default_factory=CushionLines)
    pockets: List[PocketMarker] = field(default_factory=list)
    table_width: float = 254.0            # world units (CONFIRMED default)
    table_height: float = 127.0           # world units (CONFIRMED default)
    dpi_scale: float = 1.0
    screen_width: int = 0
    screen_height: int = 0
    created: float = 0.0
    modified: float = 0.0
    detection_confidence: float = 0.0
    notes: str = ""

    # ------------------------------------------------------------------
    @property
    def is_complete(self) -> bool:
        return (self.rect.width > 1 and self.rect.height > 1
                and len(self.pockets) == 6
                and self.table_width > 0 and self.table_height > 0)

    @property
    def has_manual_override(self) -> bool:
        return self.source == SOURCE_MANUAL

    def transform(self) -> Optional[TableTransform]:
        if self.corners:
            return TableTransform.from_corners(
                self.corners, self.table_width, self.table_height, self.dpi_scale)
        if self.rect.width > 1 and self.rect.height > 1:
            return TableTransform.from_rect(
                self.rect.left, self.rect.top, self.rect.width, self.rect.height, self.dpi_scale)
        return None

    def pockets_world(self) -> List[dict]:
        """Pocket markers converted to table world units for the physics engine."""
        tf = self.transform()
        if tf is None:
            return []
        out = []
        for p in sorted(self.pockets, key=lambda q: q.index):
            wx, wy = tf.screen_to_world(*p.center)
            out.append({"index": p.index, "label": p.label,
                        "world_center": [wx, wy],
                        "world_radius": tf.screen_radius_to_world(p.radius),
                        "screen_center": list(p.center), "screen_radius": p.radius})
        return out

    # ------------------------------------------------------------------
    # Editing operations used by the manual calibration UI
    # ------------------------------------------------------------------
    def set_corners(self, corners) -> None:
        if len(corners) != 4:
            raise ValueError("Exactly four corners are required.")
        self.corners = [(float(c[0]), float(c[1])) for c in corners]
        xs = [c[0] for c in self.corners]
        ys = [c[1] for c in self.corners]
        self.rect = ScreenRect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        self.cushion_lines = CushionLines(top=min(ys), bottom=max(ys),
                                          left=min(xs), right=max(xs),
                                          inset=self.cushion_lines.inset)
        self.source = SOURCE_MANUAL
        self._touch()

    def set_rect(self, left, top, width, height) -> None:
        self.rect = ScreenRect(float(left), float(top), float(width), float(height))
        self.corners = None
        self.cushion_lines = CushionLines(top=self.rect.top, bottom=self.rect.bottom,
                                          left=self.rect.left, right=self.rect.right,
                                          inset=self.cushion_lines.inset)
        self.source = SOURCE_MANUAL
        self._touch()

    def set_cushion_lines(self, top=None, bottom=None, left=None, right=None,
                          inset=None) -> None:
        c = self.cushion_lines
        if top is not None:
            c.top = float(top)
        if bottom is not None:
            c.bottom = float(bottom)
        if left is not None:
            c.left = float(left)
        if right is not None:
            c.right = float(right)
        if inset is not None:
            c.inset = float(inset)
        # keep the playing-area rectangle consistent with the dragged lines
        self.rect = ScreenRect(c.left, c.top, max(0.0, c.right - c.left),
                               max(0.0, c.bottom - c.top))
        self.source = SOURCE_MANUAL
        self._touch()

    def set_table_size(self, width_world: float, height_world: float) -> None:
        if width_world <= 0 or height_world <= 0:
            raise ValueError("Table width and height must be positive.")
        self.table_width = float(width_world)
        self.table_height = float(height_world)
        self.source = SOURCE_MANUAL
        self._touch()

    def place_pocket(self, index: int, center, radius: Optional[float] = None) -> PocketMarker:
        if not 0 <= index < 6:
            raise ValueError("Pocket index must be 0..5 (P1..P6).")
        existing = next((p for p in self.pockets if p.index == index), None)
        if existing is None:
            r = float(radius) if radius is not None else self.default_pocket_radius()
            existing = PocketMarker(index, (float(center[0]), float(center[1])), r)
            self.pockets.append(existing)
            self.pockets.sort(key=lambda p: p.index)
        else:
            existing.center = (float(center[0]), float(center[1]))
            if radius is not None:
                existing.radius = float(radius)
        existing.source = SOURCE_MANUAL
        self.source = SOURCE_MANUAL
        self._touch()
        return existing

    def move_pocket(self, index: int, center) -> bool:
        p = next((q for q in self.pockets if q.index == index), None)
        if p is None:
            return False
        p.center = (float(center[0]), float(center[1]))
        p.source = SOURCE_MANUAL
        self.source = SOURCE_MANUAL
        self._touch()
        return True

    def resize_pocket(self, index: int, radius: float) -> bool:
        p = next((q for q in self.pockets if q.index == index), None)
        if p is None or radius <= 0:
            return False
        p.radius = float(radius)
        p.source = SOURCE_MANUAL
        self.source = SOURCE_MANUAL
        self._touch()
        return True

    def remove_pocket(self, index: int) -> bool:
        n = len(self.pockets)
        self.pockets = [p for p in self.pockets if p.index != index]
        if len(self.pockets) != n:
            self.source = SOURCE_MANUAL
            self._touch()
            return True
        return False

    def default_pocket_radius(self) -> float:
        base = min(self.rect.width, self.rect.height)
        return max(4.0, base * 0.035) if base > 1 else 12.0

    def auto_place_pockets_from_rect(self) -> None:
        """Place the six canonical markers on the current rectangle."""
        l, t, r, b = self.rect.left, self.rect.top, self.rect.right, self.rect.bottom
        cx = (l + r) / 2.0
        rad = self.default_pocket_radius()
        positions = [(l, b), (r, b), (l, t), (r, t), (cx, b), (cx, t)]
        for i, pos in enumerate(positions):
            self.place_pocket(i, pos, rad)

    def reset(self) -> None:
        self.rect = ScreenRect(0, 0, 0, 0)
        self.corners = None
        self.cushion_lines = CushionLines()
        self.pockets = []
        self.source = SOURCE_MANUAL
        self.detection_confidence = 0.0
        self.notes = "reset"
        self._touch()

    def apply_automatic_detection(self, detection) -> bool:
        """Adopt an automatic detection only if there is no manual override.

        Requirement: manual calibration must take priority over unreliable
        automatic results. Returns True when the detection was applied.
        """
        if self.has_manual_override and self.is_complete:
            self.notes = "automatic detection ignored: manual calibration is active"
            return False
        if detection is None or not getattr(detection, "found", False):
            return False
        if getattr(detection, "confidence", 0.0) < 0.35:
            self.notes = ("automatic detection ignored: confidence "
                          f"{getattr(detection, 'confidence', 0.0):.2f} below threshold")
            return False
        self.rect = detection.rect
        self.corners = list(detection.corners) if detection.corners else None
        lines = detection.cushion_lines or {}
        self.cushion_lines = CushionLines(
            top=float(lines.get("top", self.rect.top)),
            bottom=float(lines.get("bottom", self.rect.bottom)),
            left=float(lines.get("left", self.rect.left)),
            right=float(lines.get("right", self.rect.right)),
            inset=self.cushion_lines.inset)
        self.pockets = [PocketMarker(p.index, p.center, p.radius,
                                      source=SOURCE_AUTO) for p in detection.pockets]
        self.pockets.sort(key=lambda p: p.index)
        self.source = SOURCE_AUTO
        self.detection_confidence = float(detection.confidence)
        self._touch()
        return True

    def _touch(self) -> None:
        now = time.time()
        if not self.created:
            self.created = now
        self.modified = now

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "rect": self.rect.to_dict(),
            "corners": [list(c) for c in self.corners] if self.corners else None,
            "cushion_lines": self.cushion_lines.to_dict(),
            "pockets": [p.to_dict() for p in self.pockets],
            "table_width": self.table_width,
            "table_height": self.table_height,
            "dpi_scale": self.dpi_scale,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "created": self.created,
            "modified": self.modified,
            "detection_confidence": self.detection_confidence,
            "notes": self.notes,
        }

    @staticmethod
    def from_dict(d: dict) -> "CalibrationProfile":
        corners = d.get("corners")
        prof = CalibrationProfile(
            name=d.get("name", "default"),
            source=d.get("source", SOURCE_MANUAL),
            rect=ScreenRect.from_dict(d["rect"]) if d.get("rect") else ScreenRect(0, 0, 0, 0),
            corners=[(float(c[0]), float(c[1])) for c in corners] if corners else None,
            cushion_lines=CushionLines.from_dict(d.get("cushion_lines", {})),
            pockets=[PocketMarker.from_dict(p) for p in d.get("pockets", [])],
            table_width=float(d.get("table_width", 254.0)),
            table_height=float(d.get("table_height", 127.0)),
            dpi_scale=float(d.get("dpi_scale", 1.0)),
            screen_width=int(d.get("screen_width", 0)),
            screen_height=int(d.get("screen_height", 0)),
            created=float(d.get("created", 0.0)),
            modified=float(d.get("modified", 0.0)),
            detection_confidence=float(d.get("detection_confidence", 0.0)),
            notes=d.get("notes", ""),
        )
        prof.pockets.sort(key=lambda p: p.index)
        return prof


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def default_profile_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "8BallPoolVisionAssistant", "calibration")


class CalibrationStore:
    """Save / reload named calibration profiles as local JSON files."""

    def __init__(self, directory: Optional[str] = None):
        self.directory = directory or default_profile_dir()
        os.makedirs(self.directory, exist_ok=True)

    def _path(self, name: str) -> str:
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", " ")).strip() or "default"
        return os.path.join(self.directory, f"{safe}.json")

    def save(self, profile: CalibrationProfile, name: Optional[str] = None) -> str:
        if name:
            profile.name = name
        profile._touch()
        path = self._path(profile.name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(profile.to_dict(), fh, indent=2)
        return path

    def load(self, name: str = "default") -> Optional[CalibrationProfile]:
        path = self._path(name)
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as fh:
            return CalibrationProfile.from_dict(json.load(fh))

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if os.path.isfile(path):
            os.remove(path)
            return True
        return False

    def list_profiles(self) -> List[str]:
        if not os.path.isdir(self.directory):
            return []
        out = []
        for fn in sorted(os.listdir(self.directory)):
            if fn.endswith(".json"):
                out.append(fn[:-5])
        return out
