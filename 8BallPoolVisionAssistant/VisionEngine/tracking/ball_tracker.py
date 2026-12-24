"""Temporal multi-ball tracking and cue-ball identification.

Responsibilities (per the requirements):
  * give every ball a unique, stable tracking ID,
  * maintain class, screen position, table-relative position, centre, radius,
    bounding box, confidence, estimated velocity and tracking state,
  * avoid ID swaps between nearby balls by using constant-velocity prediction
    plus appearance similarity (not just nearest-neighbour),
  * always track the cue ball and keep it selected by default,
  * survive brief occlusions (a ball keeps its ID for a number of missed frames),
  * support manual correction (reclassify / add / remove / set target).

Pure numpy so it can be unit-tested without OpenCV and used by the C# service
through JSON. No game access of any kind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

TRACK_NEW = "new"
TRACK_TRACKING = "tracking"
TRACK_MOVING = "moving"
TRACK_STATIONARY = "stationary"
TRACK_LOST = "lost"

CLASS_CUE = "cue"
CLASS_SOLID = "solid"
CLASS_STRIPE = "stripe"
CLASS_EIGHT = "eight"
CLASS_UNKNOWN = "unknown"


@dataclass
class TrackedBall:
    """A ball being tracked across frames."""
    id: int
    center: Tuple[float, float]                  # screen px (smoothed)
    radius: float                                # screen px (smoothed)
    ball_class: str = CLASS_UNKNOWN
    class_confidence: float = 0.0
    confidence: float = 0.0
    velocity: Tuple[float, float] = (0.0, 0.0)  # px / second (screen space)
    world_position: Tuple[float, float] = (0.0, 0.0)   # table world units
    world_velocity: Tuple[float, float] = (0.0, 0.0)
    state: str = TRACK_NEW
    missed: int = 0
    hits: int = 1
    is_cue: bool = False
    is_target: bool = False
    outline_visible: bool = True                 # user may hide an outline
    colour_signature: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # Lab appearance
    last_t: float = 0.0
    manual: bool = False

    @property
    def speed_px(self) -> float:
        return math.hypot(self.velocity[0], self.velocity[1])

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.center[0] - self.radius, self.center[1] - self.radius,
                2 * self.radius, 2 * self.radius)

    def predicted_center(self, dt: float) -> Tuple[float, float]:
        return (self.center[0] + self.velocity[0] * dt,
                self.center[1] + self.velocity[1] * dt)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "center": [self.center[0], self.center[1]],
            "radius": self.radius,
            "bbox": list(self.bbox),
            "ball_class": self.ball_class,
            "class_confidence": self.class_confidence,
            "confidence": self.confidence,
            "velocity": [self.velocity[0], self.velocity[1]],
            "world_position": [self.world_position[0], self.world_position[1]],
            "world_velocity": [self.world_velocity[0], self.world_velocity[1]],
            "state": self.state,
            "is_cue": self.is_cue,
            "is_target": self.is_target,
            "outline_visible": self.outline_visible,
            "hits": self.hits,
            "missed": self.missed,
            "manual": self.manual,
        }


@dataclass
class Detection:
    """A single-frame detection handed to the tracker (screen pixels)."""
    center: Tuple[float, float]
    radius: float
    confidence: float = 0.8
    ball_class: str = CLASS_UNKNOWN
    class_confidence: float = 0.0
    colour_signature: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    manual: bool = False


class BallTracker:
    """Nearest-neighbour tracker with constant-velocity prediction and appearance
    gating, plus cue-ball identification."""

    def __init__(self,
                 max_missed_frames: int = 8,
                 max_match_distance_factor: float = 2.2,
                 velocity_smoothing: float = 0.45,
                 position_smoothing: float = 0.65,
                 stationary_speed_px: float = 3.0,
                 appearance_weight: float = 0.35):
        self.max_missed_frames = max_missed_frames
        self.max_match_distance_factor = max_match_distance_factor
        self.velocity_smoothing = velocity_smoothing
        self.position_smoothing = position_smoothing
        self.stationary_speed_px = stationary_speed_px
        self.appearance_weight = appearance_weight

        self.tracks: Dict[int, TrackedBall] = {}
        self._next_id = 0
        self.cue_id: Optional[int] = None
        self.target_id: Optional[int] = None
        self.last_time: Optional[float] = None
        self.frame_index = 0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, detections: Sequence[Detection], t: float,
               transform=None) -> List[TrackedBall]:
        """Advance the tracker by one frame at time `t` (seconds)."""
        dt = 0.0 if self.last_time is None else max(1e-6, t - self.last_time)
        self.last_time = t
        self.frame_index += 1

        track_ids = list(self.tracks.keys())
        pairs = self._associate(track_ids, detections, dt)

        matched_tracks = set()
        matched_dets = set()
        for tid, di in pairs:
            self._update_track(self.tracks[tid], detections[di], t, dt)
            matched_tracks.add(tid)
            matched_dets.add(di)

        # unmatched tracks -> missed
        for tid in track_ids:
            if tid not in matched_tracks:
                tr = self.tracks[tid]
                tr.missed += 1
                if tr.missed > self.max_missed_frames:
                    tr.state = TRACK_LOST
                else:
                    tr.state = TRACK_LOST if tr.missed > 2 else tr.state
                    # keep coasting on the predicted position so outlines follow
                    tr.center = tr.predicted_center(dt)
                    tr.velocity = (tr.velocity[0] * 0.6, tr.velocity[1] * 0.6)

        # unmatched detections -> new tracks
        for di, d in enumerate(detections):
            if di in matched_dets:
                continue
            tr = self._create_track(d, t)
            self.tracks[tr.id] = tr

        # drop long-lost tracks
        for tid in [tid for tid, tr in self.tracks.items()
                    if tr.missed > self.max_missed_frames]:
            del self.tracks[tid]
            if self.cue_id == tid:
                self.cue_id = None
            if self.target_id == tid:
                self.target_id = None

        # world coordinates + cue selection
        for tr in self.tracks.values():
            if transform is not None:
                tr.world_position = transform.screen_to_world(*tr.center)
                # velocity in world units/second
                wx1, wy1 = tr.world_position
                wx0, wy0 = transform.screen_to_world(
                    tr.center[0] - tr.velocity[0], tr.center[1] - tr.velocity[1])
                tr.world_velocity = (wx1 - wx0, wy1 - wy0)
        self._select_cue_ball()
        return self.visible_tracks()

    # ------------------------------------------------------------------
    # Association
    # ------------------------------------------------------------------
    def _associate(self, track_ids, detections: Sequence[Detection], dt):
        """Greedy association on a cost matrix combining predicted distance and
        appearance, which prevents IDs swapping between nearby balls."""
        if not track_ids or not detections:
            return []
        cost = []
        for ti, tid in enumerate(track_ids):
            tr = self.tracks[tid]
            px, py = tr.predicted_center(dt)
            # The gate must tolerate a fast ball: allow the radius-based gate plus
            # the distance the ball could plausibly travel in this frame, so a
            # rapidly moving cue ball keeps its ID instead of being re-detected
            # as a brand new track.
            speed_px = tr.speed_px
            motion_allowance = speed_px * dt * 1.5
            for di, d in enumerate(detections):
                dist = math.hypot(d.center[0] - px, d.center[1] - py)
                gate = max(tr.radius, d.radius, 4.0) * self.max_match_distance_factor + motion_allowance
                # a cue ball is the most important track to keep, so it also gets
                # a wider unconditional gate
                if tr.is_cue or tr.ball_class == CLASS_CUE:
                    gate = max(gate, max(tr.radius, d.radius, 4.0) * 6.0)
                if dist > gate:
                    continue
                dcost = dist / max(1.0, gate)
                acost = self._appearance_cost(tr, d)
                # small bonus for a matching class
                class_pen = 0.0
                if tr.ball_class != CLASS_UNKNOWN and d.ball_class != CLASS_UNKNOWN \
                        and tr.ball_class != d.ball_class:
                    class_pen = 0.25
                total = (1.0 - self.appearance_weight) * dcost + self.appearance_weight * acost + class_pen
                cost.append((total, tid, di))
        cost.sort(key=lambda c: c[0])
        used_t, used_d, out = set(), set(), []
        for total, tid, di in cost:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            out.append((tid, di))
        return out

    def _appearance_cost(self, tr: TrackedBall, d: Detection) -> float:
        a = tr.colour_signature
        b = d.colour_signature
        if a == (0.0, 0.0, 0.0) or b == (0.0, 0.0, 0.0):
            return 0.5   # unknown appearance -> neutral cost
        diff = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        return min(1.0, diff / 60.0)

    # ------------------------------------------------------------------
    # Track maintenance
    # ------------------------------------------------------------------
    def _create_track(self, d: Detection, t: float) -> TrackedBall:
        tid = self._next_id
        self._next_id += 1
        tr = TrackedBall(
            id=tid, center=(float(d.center[0]), float(d.center[1])),
            radius=float(d.radius), ball_class=d.ball_class,
            class_confidence=d.class_confidence, confidence=d.confidence,
            state=TRACK_NEW, colour_signature=tuple(d.colour_signature),
            last_t=t, manual=d.manual)
        if d.ball_class == CLASS_CUE:
            tr.is_cue = True
        if d.manual:
            tr.state = TRACK_TRACKING
        return tr

    def _update_track(self, tr: TrackedBall, d: Detection, t: float, dt: float) -> None:
        px, py = tr.center
        # velocity from the raw displacement, then smoothed
        raw_vx = (d.center[0] - px) / dt if dt > 0 else 0.0
        raw_vy = (d.center[1] - py) / dt if dt > 0 else 0.0
        a = self.velocity_smoothing
        if tr.hits <= 1:
            tr.velocity = (raw_vx, raw_vy)
        else:
            tr.velocity = (a * raw_vx + (1 - a) * tr.velocity[0],
                           a * raw_vy + (1 - a) * tr.velocity[1])
        p = self.position_smoothing
        tr.center = (p * d.center[0] + (1 - p) * (px + tr.velocity[0] * dt),
                     p * d.center[1] + (1 - p) * (py + tr.velocity[1] * dt))
        tr.radius = 0.6 * d.radius + 0.4 * tr.radius
        tr.confidence = d.confidence
        tr.missed = 0
        tr.hits += 1
        tr.last_t = t
        if d.colour_signature != (0.0, 0.0, 0.0):
            tr.colour_signature = tuple(
                0.5 * x + 0.5 * y for x, y in zip(tr.colour_signature, d.colour_signature)) \
                if tr.colour_signature != (0.0, 0.0, 0.0) else tuple(d.colour_signature)
        # classification: adopt new labels when confident, otherwise keep stable
        if d.ball_class != CLASS_UNKNOWN and d.class_confidence >= tr.class_confidence - 0.05:
            tr.ball_class = d.ball_class
            tr.class_confidence = d.class_confidence
        elif tr.ball_class == CLASS_UNKNOWN and d.ball_class != CLASS_UNKNOWN:
            tr.ball_class = d.ball_class
            tr.class_confidence = d.class_confidence
        tr.is_cue = (tr.ball_class == CLASS_CUE)
        if tr.hits >= 2:
            tr.state = TRACK_MOVING if tr.speed_px > self.stationary_speed_px else TRACK_STATIONARY
        else:
            tr.state = TRACK_TRACKING

    # ------------------------------------------------------------------
    # Cue ball selection
    # ------------------------------------------------------------------
    def _select_cue_ball(self) -> Optional[int]:
        """Keep the cue ball selected. The cue ball is identified by class; when
        several candidates exist the most confident one is chosen, and when none
        is classified the brightest ball is used as a fallback. Never silently
        drops tracking just because the outline is hidden."""
        cue_candidates = [t for t in self.tracks.values()
                          if t.ball_class == CLASS_CUE and t.missed <= self.max_missed_frames]
        chosen: Optional[TrackedBall] = None

        # keep the existing cue if it is still valid
        if self.cue_id is not None and self.cue_id in self.tracks:
            cur = self.tracks[self.cue_id]
            if cur.ball_class == CLASS_CUE and cur.missed <= self.max_missed_frames:
                chosen = cur

        if chosen is None and cue_candidates:
            chosen = max(cue_candidates, key=lambda t: (t.class_confidence, t.confidence))

        if chosen is None:
            # fallback: brightest signature (lowest L* distance to white)
            cands = [t for t in self.tracks.values() if t.missed <= self.max_missed_frames]
            if cands:
                def whiteness(t: TrackedBall) -> float:
                    L = t.colour_signature[0]
                    return L if L else 0.0
                best = max(cands, key=whiteness)
                if whiteness(best) > 0:
                    chosen = best

        for t in self.tracks.values():
            t.is_cue = (chosen is not None and t.id == chosen.id)
        self.cue_id = chosen.id if chosen is not None else None
        return self.cue_id

    # ------------------------------------------------------------------
    # Manual correction / selection (UI)
    # ------------------------------------------------------------------
    def set_cue(self, track_id: int) -> bool:
        if track_id not in self.tracks:
            return False
        for t in self.tracks.values():
            t.is_cue = (t.id == track_id)
        tr = self.tracks[track_id]
        tr.ball_class = CLASS_CUE
        tr.is_cue = True
        tr.manual = True
        tr.class_confidence = 1.0
        self.cue_id = track_id
        return True

    def set_class(self, track_id: int, ball_class: str) -> bool:
        if track_id not in self.tracks:
            return False
        tr = self.tracks[track_id]
        tr.ball_class = ball_class
        tr.class_confidence = 1.0
        tr.manual = True
        tr.is_cue = (ball_class == CLASS_CUE)
        if tr.is_cue:
            self.cue_id = track_id
        elif self.cue_id == track_id:
            self.cue_id = None
        return True

    def set_target(self, track_id: Optional[int]) -> bool:
        if track_id is None:
            for t in self.tracks.values():
                t.is_target = False
            self.target_id = None
            return True
        if track_id not in self.tracks:
            return False
        for t in self.tracks.values():
            t.is_target = (t.id == track_id)
        self.target_id = track_id
        return True

    def set_outline_visible(self, track_id: int, visible: bool) -> bool:
        """Hide/show an outline. Hiding the cue-ball outline must NOT disable
        cue-ball tracking, so is_cue is left untouched."""
        if track_id not in self.tracks:
            return False
        self.tracks[track_id].outline_visible = bool(visible)
        return True

    def add_manual_ball(self, center, radius, ball_class: str = CLASS_UNKNOWN) -> TrackedBall:
        d = Detection((float(center[0]), float(center[1])), float(radius),
                      confidence=1.0, ball_class=ball_class, class_confidence=1.0,
                      manual=True)
        tr = self._create_track(d, self.last_time or 0.0)
        tr.state = TRACK_STATIONARY
        tr.manual = True
        self.tracks[tr.id] = tr
        if ball_class == CLASS_CUE:
            self.set_cue(tr.id)
        return tr

    def remove_track(self, track_id: int) -> bool:
        if track_id not in self.tracks:
            return False
        del self.tracks[track_id]
        if self.cue_id == track_id:
            self.cue_id = None
        if self.target_id == track_id:
            self.target_id = None
        return True

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 0
        self.cue_id = None
        self.target_id = None
        self.last_time = None
        self.frame_index = 0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def visible_tracks(self) -> List[TrackedBall]:
        return [t for t in self.tracks.values() if t.missed <= self.max_missed_frames]

    def cue_ball(self) -> Optional[TrackedBall]:
        if self.cue_id is None:
            return None
        return self.tracks.get(self.cue_id)

    def target_ball(self) -> Optional[TrackedBall]:
        if self.target_id is None:
            return None
        return self.tracks.get(self.target_id)

    def ball_count(self) -> int:
        return len(self.visible_tracks())

    def low_confidence_tracks(self, threshold: float = 0.4) -> List[TrackedBall]:
        return [t for t in self.visible_tracks() if t.confidence < threshold]
