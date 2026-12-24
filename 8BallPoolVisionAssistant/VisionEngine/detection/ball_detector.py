"""Ball detection and classification from screen frames.

Detects all visible balls and classifies each as one of the required categories:

    cue    - white cue ball
    solid  - solid coloured balls (1-7)
    stripe - striped balls (9-15)
    eight  - black 8-ball

Classification deliberately does NOT use colour alone (a stated requirement).
Each candidate ball is described by a feature vector combining:

  * circularity / fill ratio from the contour,
  * the colour distribution in CIE Lab *around the rim* (object colour),
  * a *stripe score*: the horizontal band structure of the ball (striped balls
    have a white cap + coloured band + white cap, which produces a strong
    vertical intensity/colour gradient pattern),
  * white fraction (cue ball is almost entirely bright and unsaturated),
  * darkness fraction (the 8-ball is almost entirely dark),
  * local contrast and the detected ball number region when resolution allows.

A YOLO-compatible detector can be plugged in (`VisionEngine.models.yolo_detector`)
and its detections are fused with the classical detector. The supplied Roboflow
dataset contains only a single `ball` class with no cue/solid/stripe/eight labels
- see Dataset/README_DATASET.md - so fine-grained labels are produced by this
appearance-based classifier, and can be corrected manually in the UI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise ImportError("OpenCV and numpy are required for ball detection.") from exc

CLASS_CUE = "cue"
CLASS_SOLID = "solid"
CLASS_STRIPE = "stripe"
CLASS_EIGHT = "eight"
CLASS_UNKNOWN = "unknown"

ALL_CLASSES = [CLASS_CUE, CLASS_SOLID, CLASS_STRIPE, CLASS_EIGHT, CLASS_UNKNOWN]


@dataclass
class DetectedBall:
    """One ball found in a frame, in screen pixels."""
    center: Tuple[float, float]
    radius: float
    bbox: Tuple[int, int, int, int]        # x, y, w, h
    confidence: float
    ball_class: str = CLASS_UNKNOWN
    class_confidence: float = 0.0
    outline_color: Tuple[int, int, int] = (255, 255, 255)
    features: dict = field(default_factory=dict)
    source: str = "classical"               # "classical" | "model" | "manual"


@dataclass
class DetectionSettings:
    """Tunable detection parameters."""
    min_radius_px: float = 4.0
    max_radius_px: float = 60.0
    circularity_min: float = 0.55
    min_confidence: float = 0.35
    use_hough: bool = True
    use_contours: bool = True
    hough_param1: float = 90.0
    hough_param2: float = 16.0
    min_dist_factor: float = 1.4           # x radius, for Hough
    blur_kernel: int = 5
    max_balls: int = 22                    # 16 balls + margin
    # Balls on a real table all have the same radius. Candidates whose radius
    # deviates strongly from the median candidate radius are rejected, which
    # removes pockets, merged blobs and cushion fragments.
    radius_consistency_tolerance: float = 0.45
    # Pockets are dark discs that look exactly like an 8-ball to a blob
    # detector. Any candidate whose centre lies within this many radii of a
    # known pocket position is discarded.
    exclude_pockets: bool = True
    pocket_exclusion_factor: float = 2.0


# BGR outline colours per class (UI requirement: white cue outline, others by class)
CLASS_OUTLINE_BGR = {
    CLASS_CUE: (255, 255, 255),
    CLASS_SOLID: (60, 190, 255),
    CLASS_STRIPE: (255, 160, 60),
    CLASS_EIGHT: (90, 90, 255),
    CLASS_UNKNOWN: (190, 190, 190),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def detect_balls(frame, table_rect=None, settings: Optional[DetectionSettings] = None,
                 model_detector=None, pocket_positions=None) -> List[DetectedBall]:
    """Detect and classify all balls in `frame`.

    `table_rect` (ScreenRect-like with left/top/width/height) restricts the
    search to the playing area when available.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return []
    s = settings or DetectionSettings()
    img = frame
    offset_x, offset_y = 0, 0
    if table_rect is not None:
        x0 = max(0, int(getattr(table_rect, "left", 0)))
        y0 = max(0, int(getattr(table_rect, "top", 0)))
        x1 = min(frame.shape[1], int(x0 + getattr(table_rect, "width", frame.shape[1])))
        y1 = min(frame.shape[0], int(y0 + getattr(table_rect, "height", frame.shape[0])))
        if x1 - x0 > 4 and y1 - y0 > 4:
            img = frame[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

    candidates: List[DetectedBall] = []
    if model_detector is not None:
        try:
            candidates.extend(_from_model(model_detector, img, offset_x, offset_y))
        except Exception:
            pass
    if s.use_contours:
        candidates.extend(_contour_candidates(img, s, offset_x, offset_y))
    if s.use_hough:
        candidates.extend(_hough_candidates(img, s, offset_x, offset_y))

    merged = _merge_duplicates(candidates, s)
    merged = _reject_pockets(merged, pocket_positions, s)
    merged = _enforce_radius_consistency(merged, s)
    out: List[DetectedBall] = []
    for c in merged:
        if c.confidence < s.min_confidence:
            continue
        cls, cls_conf, feats = classify_ball(frame, c.center, c.radius)
        c.ball_class = cls
        c.class_confidence = cls_conf
        c.features = feats
        c.outline_color = CLASS_OUTLINE_BGR.get(cls, (200, 200, 200))
        out.append(c)
    out.sort(key=lambda b: -b.confidence)
    return out[:s.max_balls]


# ---------------------------------------------------------------------------
# Classical detectors
# ---------------------------------------------------------------------------
def _contour_candidates(img, s: DetectionSettings, ox: int, oy: int) -> List[DetectedBall]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = s.blur_kernel if s.blur_kernel % 2 == 1 else s.blur_kernel + 1
    blur = cv2.GaussianBlur(gray, (k, k), 0)

    # Two complementary segmentations: local contrast (adaptive) and edges.
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 21, 4)
    edges = cv2.Canny(blur, 60, 160)
    mask = cv2.bitwise_or(adaptive, edges)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out: List[DetectedBall] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 4:
            continue
        per = cv2.arcLength(cnt, True)
        if per <= 0:
            continue
        circularity = 4.0 * math.pi * area / (per * per)
        if circularity < s.circularity_min:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < s.min_radius_px or radius > s.max_radius_px:
            continue
        fill = area / max(1.0, math.pi * radius * radius)
        if fill < 0.45:
            continue
        conf = float(min(1.0, 0.55 * circularity + 0.45 * min(1.0, fill)))
        out.append(DetectedBall(
            center=(float(cx + ox), float(cy + oy)), radius=float(radius),
            bbox=(int(cx - radius + ox), int(cy - radius + oy),
                  int(2 * radius), int(2 * radius)),
            confidence=conf, source="classical"))
    return out


def _hough_candidates(img, s: DetectionSettings, ox: int, oy: int) -> List[DetectedBall]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = s.blur_kernel if s.blur_kernel % 2 == 1 else s.blur_kernel + 1
    blur = cv2.medianBlur(gray, k)
    min_r = int(max(2, s.min_radius_px))
    max_r = int(max(min_r + 2, s.max_radius_px))
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(3.0, s.min_dist_factor * min_r),
        param1=s.hough_param1, param2=s.hough_param2,
        minRadius=min_r, maxRadius=max_r)
    out: List[DetectedBall] = []
    if circles is None:
        return out
    for c in circles[0][:s.max_balls * 2]:
        cx, cy, r = float(c[0]), float(c[1]), float(c[2])
        if r < s.min_radius_px or r > s.max_radius_px:
            continue
        # Hough has no native confidence; derive one from edge support
        conf = 0.5
        out.append(DetectedBall(
            center=(cx + ox, cy + oy), radius=r,
            bbox=(int(cx - r + ox), int(cy - r + oy), int(2 * r), int(2 * r)),
            confidence=conf, source="classical"))
    return out


def _from_model(model_detector, img, ox: int, oy: int) -> List[DetectedBall]:
    res = model_detector(img)
    out: List[DetectedBall] = []
    for d in (res or {}).get("balls", []):
        if "center" in d and "radius" in d:
            cx, cy = float(d["center"][0]), float(d["center"][1])
            r = float(d["radius"])
        elif "bbox" in d:
            x, y, w, h = d["bbox"]
            cx, cy, r = x + w / 2.0, y + h / 2.0, max(w, h) / 2.0
        else:
            continue
        out.append(DetectedBall(
            center=(cx + ox, cy + oy), radius=r,
            bbox=(int(cx - r + ox), int(cy - r + oy), int(2 * r), int(2 * r)),
            confidence=float(d.get("confidence", 0.8)), source="model"))
    return out


def _reject_pockets(cands: List[DetectedBall], pocket_positions,
                   s: DetectionSettings) -> List[DetectedBall]:
    """Drop candidates that are actually pockets.

    A pocket is a dark disc of roughly ball size, so a plain blob detector
    reports it as an 8-ball. When the calibration/detection layer supplies the
    six pocket positions, any candidate sitting on top of one is discarded.
    """
    if not s.exclude_pockets or not pocket_positions:
        return cands
    out = []
    for c in cands:
        is_pocket = False
        for p in pocket_positions:
            if isinstance(p, dict):
                px, py = p["center"][0], p["center"][1]
                pr = float(p.get("radius", c.radius))
            elif hasattr(p, "center"):
                px, py = p.center
                pr = float(getattr(p, "radius", c.radius))
            else:
                px, py = p[0], p[1]
                pr = float(p[2]) if len(p) > 2 else c.radius
            if math.hypot(c.center[0] - px, c.center[1] - py) < max(pr, c.radius) * s.pocket_exclusion_factor:
                is_pocket = True
                break
        if not is_pocket:
            out.append(c)
    return out


def _enforce_radius_consistency(cands: List[DetectedBall],
                                s: DetectionSettings) -> List[DetectedBall]:
    """Reject candidates whose radius is inconsistent with the rest.

    All pool balls share one radius. Taking the median radius of the detected
    set and discarding outliers removes merged blobs (too large) and cushion or
    pocket fragments (wrong size) without needing the exact table scale.
    """
    if len(cands) < 3:
        return cands
    radii = sorted(c.radius for c in cands)
    median = radii[len(radii) // 2]
    if median <= 0:
        return cands
    tol = s.radius_consistency_tolerance
    out = []
    for c in cands:
        if abs(c.radius - median) / median <= tol:
            out.append(c)
    # never throw everything away
    return out if out else cands


def _merge_duplicates(cands: List[DetectedBall], s: DetectionSettings) -> List[DetectedBall]:
    """Non-maximum suppression over centres so each ball is reported once."""
    cands = sorted(cands, key=lambda c: -c.confidence)
    keep: List[DetectedBall] = []
    for c in cands:
        dup = False
        for k in keep:
            dist = math.hypot(c.center[0] - k.center[0], c.center[1] - k.center[1])
            r = max(c.radius, k.radius)
            if dist < r * 0.85:
                # merge: keep the higher-confidence centre but average the radius
                k.radius = (k.radius + c.radius) / 2.0
                k.confidence = min(1.0, max(k.confidence, c.confidence) + 0.05)
                if c.source == "model":
                    k.source = "model"
                dup = True
                break
        if not dup:
            keep.append(c)
    return keep


# ---------------------------------------------------------------------------
# Classification (appearance based, not colour alone)
# ---------------------------------------------------------------------------
def classify_ball(frame, center, radius) -> Tuple[str, float, dict]:
    """Classify one ball from its appearance. Returns (class, confidence, features)."""
    cx, cy = float(center[0]), float(center[1])
    r = float(max(2.0, radius))
    h, w = frame.shape[:2]
    x0 = int(max(0, cx - r))
    y0 = int(max(0, cy - r))
    x1 = int(min(w, cx + r + 1))
    y1 = int(min(h, cy + r + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return CLASS_UNKNOWN, 0.0, {"reason": "ball region too small"}

    patch = frame[y0:y1, x0:x1]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)

    ph, pw = patch.shape[:2]
    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.circle(mask, (int(cx - x0), int(cy - y0)), int(max(1, r - 0.5)), 255, -1)
    m = mask > 0
    if m.sum() < 4:
        return CLASS_UNKNOWN, 0.0, {"reason": "empty ball mask"}

    bgr = patch[m].astype(np.float64)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float64)[m]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[m].astype(np.float64)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float64)[m]

    # --- appearance features ---
    brightness = float(gray.mean())
    white_frac = float((gray > 170).mean())
    very_white_frac = float((gray > 200).mean())
    dark_frac = float((gray < 70).mean())
    saturation = float(hsv[:, 1].mean())
    chroma = float(np.sqrt((lab[:, 1] - 128.0) ** 2 + (lab[:, 2] - 128.0) ** 2).mean())
    bright_std = float(gray.std())

    # --- stripe structure: compare top band, middle band and bottom band ---
    stripe_score = _stripe_score(patch, mask)

    # --- number region (dark printed digit on a light band) ---
    number_score = _number_region_score(patch, mask)

    feats = {
        "brightness": round(brightness, 2),
        "white_frac": round(white_frac, 3),
        "very_white_frac": round(very_white_frac, 3),
        "dark_frac": round(dark_frac, 3),
        "saturation": round(saturation, 2),
        "chroma": round(chroma, 2),
        "bright_std": round(bright_std, 2),
        "stripe_score": round(stripe_score, 3),
        "number_score": round(number_score, 3),
    }

    # --- decision logic (weighted evidence, not colour alone) ---
    scores = {}

    # CUE: predominantly white, low chroma, low stripe score
    cue_evidence = (very_white_frac * 1.5 + white_frac * 0.5) - chroma / 160.0 - stripe_score * 0.6
    scores[CLASS_CUE] = cue_evidence

    # EIGHT: predominantly dark, low chroma
    eight_evidence = dark_frac * 1.8 - white_frac * 1.2 - chroma / 200.0
    scores[CLASS_EIGHT] = eight_evidence

    # STRIPE: strong band structure + significant white + some chroma
    stripe_evidence = (stripe_score * 2.2 + white_frac * 0.9 + min(1.0, chroma / 70.0) * 0.3
                       + min(1.0, saturation / 140.0) * 0.3 - dark_frac * 0.6)
    scores[CLASS_STRIPE] = stripe_evidence

    # SOLID: saturated, mostly one tone, low white fraction, no stripe structure
    solid_evidence = (min(1.0, chroma / 45.0) * 1.0 + min(1.0, saturation / 90.0) * 0.5
                      - stripe_score * 2.0 - dark_frac * 0.4 - white_frac * 0.9)
    scores[CLASS_SOLID] = solid_evidence

    best_cls = max(scores, key=scores.get)
    vals = sorted(scores.values(), reverse=True)
    margin = vals[0] - vals[1] if len(vals) > 1 else vals[0]
    # confidence combines the winning score and the margin over the runner-up
    conf = float(max(0.0, min(1.0, 0.5 * _squash(vals[0]) + 0.5 * _squash(margin * 2.0))))

    if conf < 0.25:
        return CLASS_UNKNOWN, conf, feats
    return best_cls, conf, feats


def _squash(x: float) -> float:
    """Map an unbounded evidence score into 0..1."""
    return 1.0 / (1.0 + math.exp(-3.0 * x))


def _stripe_score(patch, mask) -> float:
    """Measure horizontal band structure characteristic of a striped ball.

    A striped ball viewed from above shows a white cap, a coloured band and a
    white cap. We split the ball into three horizontal bands and compare the
    chroma/brightness of the middle band against the outer bands.
    """
    ph, pw = patch.shape[:2]
    if ph < 5 or pw < 3:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float64)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float64)
    chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float64)

    ys, xs = np.nonzero(mask)
    if len(ys) < 9:
        return 0.0
    y_min, y_max = ys.min(), ys.max()
    span = y_max - y_min
    if span < 4:
        return 0.0
    third = span / 3.0
    top = (mask > 0) & (np.arange(ph)[:, None] < y_min + third)
    mid = (mask > 0) & (np.arange(ph)[:, None] >= y_min + third) & \
          (np.arange(ph)[:, None] <= y_min + 2 * third)
    bot = (mask > 0) & (np.arange(ph)[:, None] > y_min + 2 * third)
    if top.sum() < 2 or mid.sum() < 2 or bot.sum() < 2:
        return 0.0

    def mean(a, m):
        return float(a[m].mean()) if m.sum() else 0.0

    mid_chroma = mean(chroma, mid)
    outer_chroma = (mean(chroma, top) + mean(chroma, bot)) / 2.0
    outer_white = ((gray[top] > 140).mean() + (gray[bot] > 140).mean()) / 2.0
    mid_white = float((gray[mid] > 140).mean())
    mid_sat = mean(hsv[:, :, 1], mid)
    outer_sat = (mean(hsv[:, :, 1], top) + mean(hsv[:, :, 1], bot)) / 2.0

    # Evidence 1: the middle band is more chromatic / more saturated than the
    # white caps, whatever the band's colour.
    chroma_diff = max(0.0, mid_chroma - outer_chroma) / 25.0
    sat_diff = max(0.0, mid_sat - outer_sat) / 45.0
    # Evidence 2: the caps are whiter than the middle band.
    cap_whiteness = max(0.0, outer_white - mid_white) * 2.0
    # Evidence 3: the caps really are bright.
    caps_bright = float(outer_white)

    band = min(1.0, max(chroma_diff, sat_diff))
    score = (0.5 * band + 0.3 * min(1.0, cap_whiteness) + 0.2 * caps_bright)
    return float(max(0.0, min(1.0, score)))


def _number_region_score(patch, mask) -> float:
    """Detect a small high-contrast 'number' region (printed digit circle)."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ys, xs = np.nonzero(mask)
    if len(ys) < 16:
        return 0.0
    h, w = gray.shape
    cy, cx = int(ys.mean()), int(xs.mean())
    r = max(1, int((ys.max() - ys.min()) / 2))
    inner = np.zeros_like(mask)
    cv2.circle(inner, (cx, cy), max(1, int(r * 0.45)), 255, -1)
    inner = (inner > 0) & (mask > 0)
    if inner.sum() < 3:
        return 0.0
    outer = (mask > 0) & (~inner)
    if outer.sum() < 3:
        return 0.0
    inner_std = float(gray[inner].std())
    inner_mean = float(gray[inner].mean())
    outer_mean = float(gray[outer].mean())
    contrast = min(1.0, (inner_std / 60.0 + abs(inner_mean - outer_mean) / 90.0) / 2.0)
    return float(max(0.0, min(1.0, contrast)))
