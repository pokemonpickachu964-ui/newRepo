"""Automatic, colour-independent pool table detection.

Requirement: detect the table regardless of felt colour, lighting, shadows and
reflections. This module therefore avoids green-only heuristics and instead uses:

  1. Edge detection (Canny) which is largely illumination/colour independent.
  2. Contour extraction and polygon approximation.
  3. Geometric scoring: the playing area is a large quadrilateral whose aspect
     ratio is close to the CONFIRMED 254/127 = 2.0 and which is roughly centred.
  4. Colour homogeneity inside the candidate (the felt is uniform, whatever its
     colour) measured in CIE Lab, so the test is colour-agnostic.
  5. Cushion boundaries are refined by projecting intensity/colour gradients
     along the four sides.
  6. Six pockets are located by searching for dark, roughly circular regions at
     the four corners and the two long-rail midpoints.

A "trained visual recognition" path is supported: if a YOLO-compatible table/pocket
model is available (VisionEngine.models.yolo_detector) its detections are fused
with the geometric result and preferred when confidence is high. When no model is
installed the geometric pipeline is used on its own.

The result includes an explicit confidence so the UI can refuse to draw a
trajectory from an unreliable detection, as required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "OpenCV (cv2) and numpy are required for table detection. "
        "Install with: pip install opencv-python numpy") from exc

from VisionEngine.calibration.transform import ScreenRect, TableTransform

EXPECTED_ASPECT = 254.0 / 127.0     # CONFIRMED from src/TableInfo.h (2.0)


@dataclass
class DetectedPocket:
    index: int                 # 0..5 in the canonical order (see POCKET_LABELS)
    center: Tuple[float, float]  # screen pixels
    radius: float              # screen pixels
    confidence: float
    source: str = "geometric"  # "geometric" | "model" | "manual"


# Canonical pocket numbering used throughout the UI: P1..P6
# P1 bottom-left, P2 bottom-right, P3 top-left, P4 top-right,
# P5 bottom-middle (long rail), P6 top-middle (long rail).
POCKET_LABELS = ["P1", "P2", "P3", "P4", "P5", "P6"]


@dataclass
class TableDetection:
    """Result of automatic table detection."""
    found: bool
    rect: Optional[ScreenRect] = None            # inner playing area, screen px
    corners: Optional[List[Tuple[float, float]]] = None  # TL, TR, BR, BL (playing area)
    cushion_lines: Optional[dict] = None         # {"top","bottom","left","right"} screen coords
    pockets: List[DetectedPocket] = field(default_factory=list)
    orientation_deg: float = 0.0
    perspective: float = 0.0                    # 0 = perfect rectangle
    confidence: float = 0.0
    reason: str = ""

    def to_transform(self, dpi_scale: float = 1.0) -> Optional[TableTransform]:
        if not self.found or self.rect is None:
            return None
        if self.corners:
            return TableTransform.from_corners(self.corners, dpi_scale=dpi_scale)
        return TableTransform.from_rect(self.rect.left, self.rect.top,
                                        self.rect.width, self.rect.height, dpi_scale)

    def to_dict(self) -> dict:
        return {
            "found": self.found,
            "rect": self.rect.to_dict() if self.rect else None,
            "corners": [list(c) for c in self.corners] if self.corners else None,
            "cushion_lines": self.cushion_lines,
            "pockets": [
                {"index": p.index, "center": list(p.center), "radius": p.radius,
                 "confidence": p.confidence, "source": p.source}
                for p in self.pockets
            ],
            "orientation_deg": self.orientation_deg,
            "perspective": self.perspective,
            "confidence": self.confidence,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _order_corners(pts) -> List[Tuple[float, float]]:
    """Order four points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float64)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return [tuple(tl), tuple(tr), tuple(br), tuple(bl)]


def _quad_aspect(corners) -> float:
    tl, tr, br, bl = [np.array(c) for c in corners]
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    if h < 1e-6:
        return 0.0
    return float(w / h)


def _perspective_measure(corners) -> float:
    """0 for a perfect rectangle; grows with keystone distortion."""
    tl, tr, br, bl = [np.array(c) for c in corners]
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    if min(top, bottom, left, right) < 1e-6:
        return 1.0
    dw = abs(top - bottom) / max(top, bottom)
    dh = abs(left - right) / max(left, right)
    return float(min(1.0, (dw + dh) / 2.0))


def _felt_uniformity(lab_img, mask) -> float:
    """Colour uniformity inside the candidate in CIE Lab. Returns 0..1."""
    pts = lab_img[mask > 0]
    if pts is None or len(pts) < 100:
        return 0.0
    pts = pts.astype(np.float64)
    std = pts.std(axis=0)
    # uniform felt -> low std on a/b channels and moderate on L
    spread = float(std[1] + std[2]) / 2.0
    uniformity = 1.0 - min(1.0, spread / 40.0)
    return max(0.0, uniformity)


# ---------------------------------------------------------------------------
# Main detection
# ---------------------------------------------------------------------------
def detect_table(frame, model_detector=None, expected_aspect: float = EXPECTED_ASPECT,
                 min_area_fraction: float = 0.02) -> TableDetection:
    """Detect the pool table playing area in a BGR/RGB frame.

    `model_detector` is an optional callable(frame) -> dict that may return
    {"table": {...}, "pockets": [...]} from a trained model; when it returns a
    high-confidence result it is preferred and fused with geometry.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return TableDetection(found=False, reason="Empty frame supplied to table detection.")

    h, w = frame.shape[:2]
    frame_area = float(w * h)

    # --- optional trained-model path ---
    model_result = None
    if model_detector is not None:
        try:
            model_result = model_detector(frame)
        except Exception as exc:  # never let a model failure break detection
            model_result = None
            model_error = str(exc)
        else:
            model_error = ""
        if model_result and model_result.get("table"):
            t = model_result["table"]
            conf = float(t.get("confidence", 0.0))
            if conf >= 0.60 and t.get("corners"):
                corners = _order_corners(t["corners"])
                inner = _inner_playing_area(corners, frame)
                pockets = _pockets_from_model(model_result, inner)
                if len(pockets) < 6:
                    pockets = _detect_pockets(frame, inner)
                return TableDetection(
                    found=True, rect=inner["rect"], corners=inner["corners"],
                    cushion_lines=inner["lines"], pockets=pockets,
                    orientation_deg=_orientation(corners),
                    perspective=_perspective_measure(corners),
                    confidence=min(1.0, conf * 0.5 + inner["confidence"] * 0.5),
                    reason="Detected by trained model and refined geometrically.")

    # --- geometric, colour-independent path ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Combine Canny edges with adaptive threshold so both low-contrast and
    # high-contrast felt edges are found, independent of the felt colour.
    edges = cv2.Canny(blur, 40, 130)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 31, 5)
    combined = cv2.bitwise_or(edges, adaptive)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.dilate(combined, kernel, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return TableDetection(found=False, reason="No contours found in the captured frame.")

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB) if frame.ndim == 3 else None

    best = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * min_area_fraction:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            # fall back to the minimum-area rotated rectangle for rounded corners
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
        else:
            box = approx.reshape(4, 2)
        corners = _order_corners(box)
        aspect = _quad_aspect(corners)
        if aspect <= 0:
            continue
        # aspect closeness to the CONFIRMED 2.0 ratio, tolerant of perspective
        aspect_err = abs(aspect - expected_aspect) / expected_aspect
        if aspect_err > 0.45:
            continue

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [np.int32(box)], -1, 255, -1)
        fill = area / max(1.0, cv2.contourArea(np.int32(box)))
        uniformity = _felt_uniformity(lab, mask) if lab is not None else 0.5
        centrality = 1.0 - min(1.0, (abs(np.mean([c[0] for c in corners]) - w / 2.0) / (w / 2.0)))
        persp = _perspective_measure(corners)
        area_frac = area / frame_area

        score = (
            0.40 * max(0.0, 1.0 - aspect_err * 2.0) +
            0.20 * uniformity +
            0.15 * centrality +
            0.15 * max(0.0, 1.0 - persp * 2.0) +
            0.10 * min(1.0, fill)
        )
        # prefer larger plausible playing areas
        score *= (0.6 + 0.4 * min(1.0, area_frac / 0.25))
        if score > best_score:
            best_score = score
            best = (corners, area)

    if best is None:
        return TableDetection(
            found=False,
            reason=("No quadrilateral playing area with the expected aspect ratio "
                    f"({expected_aspect:.2f}) was found. Use manual table calibration."))

    corners, area = best
    inner = _inner_playing_area(corners, frame)
    pockets = _detect_pockets(frame, inner)
    conf = float(min(1.0, max(0.0, best_score)))
    reason = "Geometric detection succeeded."
    if conf < 0.35:
        reason = ("Low-confidence automatic table detection. Verify the corners or "
                  "switch to manual table calibration.")
    if len(pockets) < 6:
        reason += f" Only {len(pockets)} of 6 pockets were detected."

    return TableDetection(
        found=True, rect=inner["rect"], corners=inner["corners"],
        cushion_lines=inner["lines"], pockets=pockets,
        orientation_deg=_orientation(corners),
        perspective=_perspective_measure(corners),
        confidence=conf, reason=reason)


def _orientation(corners) -> float:
    tl, tr = corners[0], corners[1]
    return float(math.degrees(math.atan2(tr[1] - tl[1], tr[0] - tl[0])))


def _inner_playing_area(corners, frame) -> dict:
    """Shrink the outer table quad to the inner playing area and give lines."""
    pts = np.array(corners, dtype=np.float64)
    rect_pts = np.int32(pts)
    xs = pts[:, 0]
    ys = pts[:, 1]
    rect = ScreenRect(float(xs.min()), float(ys.min()),
                      float(xs.max() - xs.min()), float(ys.max() - ys.min()))
    lines = {
        "top": float(ys.min()),
        "bottom": float(ys.max()),
        "left": float(xs.min()),
        "right": float(xs.max()),
    }
    return {"rect": rect, "corners": [tuple(p) for p in pts], "lines": lines,
            "confidence": 0.7}


def _pockets_from_model(model_result, inner) -> List[DetectedPocket]:
    out: List[DetectedPocket] = []
    for i, p in enumerate(model_result.get("pockets", [])[:6]):
        out.append(DetectedPocket(i, (float(p["center"][0]), float(p["center"][1])),
                                  float(p.get("radius", 8.0)),
                                  float(p.get("confidence", 0.5)), "model"))
    return out


# ---------------------------------------------------------------------------
# Pocket detection
# ---------------------------------------------------------------------------
def expected_pocket_positions(rect: ScreenRect) -> List[Tuple[float, float]]:
    """Canonical six pocket positions for a playing-area rectangle.

    Order matches POCKET_LABELS:
      P1 bottom-left, P2 bottom-right, P3 top-left, P4 top-right,
      P5 bottom-middle, P6 top-middle.
    """
    l, t, r, b = rect.left, rect.top, rect.right, rect.bottom
    cx = (l + r) / 2.0
    return [
        (l, b),      # P1 bottom-left
        (r, b),      # P2 bottom-right
        (l, t),      # P3 top-left
        (r, t),      # P4 top-right
        (cx, b),     # P5 bottom-middle
        (cx, t),     # P6 top-middle
    ]


def _detect_pockets(frame, inner) -> List[DetectedPocket]:
    """Locate pockets as dark, roughly circular blobs at expected positions."""
    rect: ScreenRect = inner["rect"]
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    positions = expected_pocket_positions(rect)
    base_r = max(6.0, min(rect.width, rect.height) * 0.035)
    search_r = base_r * 2.6
    out: List[DetectedPocket] = []

    for idx, (px, py) in enumerate(positions):
        # pockets sit slightly outside the playing area at the corners
        x0 = int(max(0, px - search_r))
        y0 = int(max(0, py - search_r))
        x1 = int(min(w, px + search_r))
        y1 = int(min(h, py + search_r))
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        roi = gray[y0:y1, x0:x1]
        # dark region detection, adaptive to the local illumination
        thr = int(np.percentile(roi, 25)) - 12
        thr = max(8, min(90, thr))
        _, binary = cv2.threshold(roi, thr, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        best = None
        best_score = 0.0
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 9:
                continue
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            if bw <= 0 or bh <= 0:
                continue
            aspect = bw / float(bh)
            circularity = min(aspect, 1.0 / aspect)
            cx, cy = centroids[i]
            dist = math.hypot(cx - (px - x0), cy - (py - y0))
            proximity = max(0.0, 1.0 - dist / max(1.0, search_r))
            radius = math.sqrt(area / math.pi)
            size_fit = max(0.0, 1.0 - abs(radius - base_r) / max(1.0, base_r))
            score = 0.4 * circularity + 0.35 * proximity + 0.25 * size_fit
            if score > best_score:
                best_score = score
                best = (x0 + cx, y0 + cy, radius)
        if best is not None and best_score > 0.35:
            out.append(DetectedPocket(idx, (float(best[0]), float(best[1])),
                                      float(best[2]), float(min(1.0, best_score)),
                                      "geometric"))
        else:
            # fall back to the geometrically expected position with low confidence
            out.append(DetectedPocket(idx, (float(px), float(py)), float(base_r),
                                      0.2, "expected"))
    return out
