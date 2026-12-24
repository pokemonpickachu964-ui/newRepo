"""Synthetic pool table renderer.

Used by the automated tests and as a development-time capture source on
non-Windows machines, so table/pocket/ball detection and tracking can be
exercised end to end without a game running.

The renderer deliberately supports several felt colours, lighting variation,
shadows, reflections and scaling so the colour-independent detection path can be
tested against the stated requirements.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

FELT_PRESETS = {
    "green": (34, 110, 52),
    "blue": (140, 90, 30),
    "red": (40, 40, 150),
    "purple": (130, 40, 110),
    "grey": (90, 90, 95),
    "teal": (120, 120, 40),
}


def ball_layout(width: int, height: int, t: float = 0.0,
                felt_rect: Optional[Tuple[int, int, int, int]] = None):
    """Return a deterministic list of synthetic balls as dicts."""
    if felt_rect is None:
        fw, fh = int(width * 0.72), int(height * 0.62)
        fx, fy = (width - fw) // 2, (height - fh) // 2
    else:
        fx, fy, fw, fh = felt_rect
    r = max(6, int(min(fw, fh) * 0.022))

    def at(nx: float, ny: float):
        return (fx + nx * fw, fy + ny * fh)

    balls = [
        # cue ball, slowly moving so tracking has to follow it
        {"center": at(0.28 + 0.05 * math.sin(t * 1.1), 0.5), "radius": r,
         "class": "cue", "color": (245, 245, 245)},
        {"center": at(0.62, 0.42), "radius": r, "class": "solid", "color": (40, 60, 220)},
        {"center": at(0.66, 0.46), "radius": r, "class": "solid", "color": (30, 160, 240)},
        {"center": at(0.62, 0.54), "radius": r, "class": "stripe", "color": (220, 200, 60)},
        {"center": at(0.70, 0.50), "radius": r, "class": "stripe", "color": (60, 200, 90)},
        {"center": at(0.55, 0.50), "radius": r, "class": "eight", "color": (25, 25, 25)},
        {"center": at(0.75, 0.60), "radius": r, "class": "solid", "color": (200, 80, 40)},
    ]
    return balls


def render_synthetic_table(width: int = 1280, height: int = 720, t: float = 0.0,
                           felt: str = "green", lighting: float = 1.0,
                           shadow: bool = False, reflection: bool = False,
                           scale: float = 1.0, noise: float = 3.0,
                           balls: Optional[List[dict]] = None):
    """Render a synthetic 8-ball table. Returns a BGR uint8 image."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required to render the synthetic table.")
    w = max(64, int(width * scale))
    h = max(48, int(height * scale))
    img = np.full((h, w, 3), (30, 28, 26), dtype=np.uint8)   # dark surround

    fw, fh = int(w * 0.72), int(h * 0.62)
    fx, fy = (w - fw) // 2, (h - fh) // 2

    felt_bgr = FELT_PRESETS.get(felt, FELT_PRESETS["green"])
    felt_bgr = tuple(int(min(255, c * lighting)) for c in felt_bgr)

    # wooden/dark rail frame around the playing surface
    cv2.rectangle(img, (fx - int(fw * 0.06), fy - int(fh * 0.10)),
                  (fx + fw + int(fw * 0.06), fy + fh + int(fh * 0.10)), (92, 66, 40), -1)
    # cushion band (darker felt colour)
    cushion = tuple(int(c * 0.62) for c in felt_bgr)
    cv2.rectangle(img, (fx - int(fw * 0.03), fy - int(fh * 0.05)),
                  (fx + fw + int(fw * 0.03), fy + fh + int(fh * 0.05)), cushion, -1)
    # playing surface
    cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), felt_bgr, -1)

    if shadow:
        grad = np.linspace(0.72, 1.0, fw, dtype=np.float32)[None, :, None]
        img[fy:fy + fh, fx:fx + fw] = np.clip(
            img[fy:fy + fh, fx:fx + fw].astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if reflection:
        cv2.ellipse(img, (fx + int(fw * 0.3), fy + int(fh * 0.18)),
                    (int(fw * 0.22), int(fh * 0.08)), 0, 0, 360,
                    tuple(min(255, int(c * 1.35)) for c in felt_bgr), -1)

    # six pockets: four corners + two long-rail middles
    pr = max(8, int(min(fw, fh) * 0.045))
    pockets = [(fx, fy), (fx + fw, fy), (fx, fy + fh), (fx + fw, fy + fh),
               (fx + fw // 2, fy), (fx + fw // 2, fy + fh)]
    for px, py in pockets:
        cv2.circle(img, (px, py), pr, (8, 8, 8), -1)
        cv2.circle(img, (px, py), max(2, pr // 2), (2, 2, 2), -1)

    # balls
    if balls is None:
        balls = ball_layout(w, h, t, (fx, fy, fw, fh))
    for b in balls:
        cx, cy = int(b["center"][0]), int(b["center"][1])
        r = int(b["radius"])
        col = b["color"]
        cv2.circle(img, (cx + 2, cy + 2), r, (12, 12, 12), -1)         # drop shadow
        if b["class"] == "stripe":
            cv2.circle(img, (cx, cy), r, (242, 242, 242), -1)          # white caps
            cv2.rectangle(img, (cx - r, cy - r // 2), (cx + r, cy + r // 2), col, -1)
            cv2.circle(img, (cx, cy), r, (242, 242, 242), 2)
        else:
            cv2.circle(img, (cx, cy), r, col, -1)
        # highlight so the ball reads as a sphere rather than a flat disc
        cv2.circle(img, (cx - r // 3, cy - r // 3), max(1, r // 3),
                   tuple(min(255, int(c * 1.5) + 40) for c in col), -1)
        cv2.circle(img, (cx, cy), r, (20, 20, 20), 1)
        if b["class"] in ("solid", "stripe", "eight"):
            cv2.circle(img, (cx, cy), max(2, r // 3), (250, 250, 250), -1)

    if noise > 0:
        n = np.random.default_rng(int(t * 1000) % (2 ** 31)).normal(0, noise, img.shape)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def render_blank(width: int = 640, height: int = 480):
    """A frame with no table at all, used to test error handling."""
    return np.full((height, width, 3), (18, 16, 14), dtype=np.uint8)
