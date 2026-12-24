"""Vision tests: table detection, pocket detection, ball detection/classification,
cue-ball detection, tracking, manual calibration and screen scaling.

These are executed against the synthetic renderer, which lets us verify the
pipeline end to end (including several felt colours and lighting conditions)
without a game running.
"""

import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import _bootstrap  # noqa: F401

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from VisionEngine.models.synthetic_table import (
    render_synthetic_table, render_blank, ball_layout, FELT_PRESETS)
from VisionEngine.detection.table_detector import (
    detect_table, expected_pocket_positions, POCKET_LABELS, EXPECTED_ASPECT)
from VisionEngine.detection.ball_detector import (
    detect_balls, classify_ball, DetectionSettings,
    CLASS_CUE, CLASS_SOLID, CLASS_STRIPE, CLASS_EIGHT)
from VisionEngine.tracking.ball_tracker import (
    BallTracker, Detection, TRACK_STATIONARY, TRACK_MOVING)
from VisionEngine.calibration.transform import (
    TableTransform, ScreenRect, TABLE_WIDTH, TABLE_HEIGHT)
from VisionEngine.calibration.calibration_profile import (
    CalibrationProfile, CalibrationStore, PocketMarker, SOURCE_MANUAL, SOURCE_AUTO)


# ---------------------------------------------------------------------------
# Table detection (colour independent)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("felt", sorted(FELT_PRESETS.keys()))
def test_table_detected_for_every_felt_colour(felt):
    """Requirement: detection must not rely on the table being green."""
    img = render_synthetic_table(1280, 720, felt=felt)
    det = detect_table(img)
    assert det.found, f"table not detected for felt colour '{felt}'"
    assert det.rect is not None
    assert det.confidence > 0.3
    aspect = det.rect.width / det.rect.height
    assert abs(aspect - EXPECTED_ASPECT) < 0.5, f"aspect {aspect:.2f} for {felt}"


def test_table_detection_under_different_lighting():
    for lighting in (0.6, 1.0, 1.35):
        img = render_synthetic_table(1280, 720, felt="green", lighting=lighting)
        det = detect_table(img)
        assert det.found, f"table not detected at lighting {lighting}"


def test_table_detection_with_shadow_and_reflection():
    img = render_synthetic_table(1280, 720, felt="blue", shadow=True, reflection=True)
    det = detect_table(img)
    assert det.found


def test_table_detection_at_different_scales():
    for scale in (0.5, 0.75, 1.0, 1.25):
        img = render_synthetic_table(1280, 720, felt="red", scale=scale)
        det = detect_table(img)
        assert det.found, f"table not detected at scale {scale}"


def test_table_detection_reports_corners_and_boundaries():
    img = render_synthetic_table(1280, 720, felt="green")
    det = detect_table(img)
    assert det.corners is not None and len(det.corners) == 4
    assert det.cushion_lines is not None
    assert set(det.cushion_lines) >= {"top", "bottom", "left", "right"}


def test_table_detection_fails_gracefully_without_table():
    """Requirement: handle 'no table detected' with a useful message."""
    det = detect_table(render_blank())
    assert det.found is False
    assert det.reason
    assert "manual" in det.reason.lower() or "no" in det.reason.lower()


def test_table_detection_handles_empty_frame():
    det = detect_table(np.zeros((0, 0, 3), dtype=np.uint8))
    assert det.found is False
    assert det.reason


def test_table_detection_to_transform():
    img = render_synthetic_table(1280, 720, felt="green")
    det = detect_table(img)
    tf = det.to_transform()
    assert tf is not None and tf.is_valid
    assert tf.world_width == TABLE_WIDTH and tf.world_height == TABLE_HEIGHT


# ---------------------------------------------------------------------------
# Pocket detection
# ---------------------------------------------------------------------------
def test_six_pockets_detected():
    img = render_synthetic_table(1280, 720, felt="green")
    det = detect_table(img)
    assert len(det.pockets) == 6


def test_pocket_labels_are_p1_to_p6():
    assert POCKET_LABELS == ["P1", "P2", "P3", "P4", "P5", "P6"]
    p = PocketMarker(0, (10, 10), 5.0)
    assert p.label == "P1"
    assert PocketMarker(5, (1, 1), 2.0).label == "P6"


def test_pocket_positions_match_canonical_layout():
    rect = ScreenRect(100, 100, 400, 200)
    pos = expected_pocket_positions(rect)
    assert len(pos) == 6
    assert pos[0] == (100, 300)     # P1 bottom-left
    assert pos[1] == (500, 300)     # P2 bottom-right
    assert pos[2] == (100, 100)     # P3 top-left
    assert pos[3] == (500, 100)     # P4 top-right
    assert pos[4] == (300, 300)     # P5 bottom-middle
    assert pos[5] == (300, 100)     # P6 top-middle


def test_detected_pockets_near_expected_positions():
    img = render_synthetic_table(1280, 720, felt="green")
    det = detect_table(img)
    expected = expected_pocket_positions(det.rect)
    for p, e in zip(sorted(det.pockets, key=lambda q: q.index), expected):
        d = math.hypot(p.center[0] - e[0], p.center[1] - e[1])
        assert d < max(30.0, det.rect.width * 0.05), f"pocket {p.index} off by {d:.1f}px"


# ---------------------------------------------------------------------------
# Ball detection and classification
# ---------------------------------------------------------------------------
def _detect(img):
    det = detect_table(img)
    pockets = [(p.center[0], p.center[1], p.radius) for p in det.pockets] if det.found else None
    return det, detect_balls(img, det.rect if det.found else None, DetectionSettings(),
                             pocket_positions=pockets)


def test_balls_detected_on_table():
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    truth = ball_layout(1280, 720, 0.0)
    assert len(balls) >= len(truth) - 1, f"only {len(balls)} of {len(truth)} balls found"


def test_ball_positions_accurate():
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    truth = ball_layout(1280, 720, 0.0)
    for tb in truth:
        best = min(balls, key=lambda b: math.hypot(b.center[0] - tb["center"][0],
                                                   b.center[1] - tb["center"][1]))
        d = math.hypot(best.center[0] - tb["center"][0], best.center[1] - tb["center"][1])
        assert d < 6.0, f"{tb['class']} ball located {d:.1f}px from its true centre"


def test_cue_ball_detected_as_cue():
    """Requirement: the cue ball must be detectable and identified."""
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    truth_cue = next(b for b in ball_layout(1280, 720, 0.0) if b["class"] == "cue")
    best = min(balls, key=lambda b: math.hypot(b.center[0] - truth_cue["center"][0],
                                               b.center[1] - truth_cue["center"][1]))
    assert best.ball_class == CLASS_CUE
    assert best.class_confidence > 0.3


def test_all_four_ball_categories_detected():
    """cue, solid, stripe and eight must all be produced by the classifier."""
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    classes = {b.ball_class for b in balls}
    for required in (CLASS_CUE, CLASS_SOLID, CLASS_STRIPE, CLASS_EIGHT):
        assert required in classes, f"{required} not detected (got {classes})"


def test_classifier_uses_more_than_colour():
    """Classification must expose stripe/structure features, not colour alone."""
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    for b in balls:
        assert "stripe_score" in b.features
        assert "white_frac" in b.features
        assert "chroma" in b.features


def test_balls_not_confused_with_pockets():
    img = render_synthetic_table(1280, 720, felt="green")
    det, balls = _detect(img)
    for p in det.pockets:
        for b in balls:
            d = math.hypot(b.center[0] - p.center[0], b.center[1] - p.center[1])
            assert d > p.radius * 0.8, "a pocket was reported as a ball"


def test_ball_detection_empty_frame_is_safe():
    assert detect_balls(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    assert detect_balls(render_blank(), None, DetectionSettings()) == []


def test_classify_ball_directly():
    img = render_synthetic_table(1280, 720, felt="green")
    cue = next(b for b in ball_layout(1280, 720, 0.0) if b["class"] == "cue")
    cls, conf, feats = classify_ball(img, cue["center"], cue["radius"])
    assert cls == CLASS_CUE
    assert conf > 0.2


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
def test_tracker_assigns_unique_stable_ids():
    tr = BallTracker()
    dets = [Detection((100, 100), 10, 0.9, CLASS_SOLID, 0.8, (50, 140, 150)),
            Detection((200, 100), 10, 0.9, CLASS_CUE, 0.9, (200, 128, 128))]
    out1 = tr.update(dets, 0.0)
    ids1 = {t.id for t in out1}
    assert len(ids1) == 2
    out2 = tr.update(dets, 0.033)
    ids2 = {t.id for t in out2}
    assert ids1 == ids2, "IDs must stay stable across frames"


def test_tracker_follows_moving_cue_ball():
    """Requirement: if the cue ball moves its outline/position must update."""
    tr = BallTracker()
    tr.update([Detection((100, 100), 10, 0.9, CLASS_CUE, 0.95, (200, 128, 128))], 0.0)
    start = tr.cue_ball().center
    for i in range(1, 8):
        tr.update([Detection((100 + i * 6, 100), 10, 0.9, CLASS_CUE, 0.95, (200, 128, 128))],
                  i * 0.033)
    cue = tr.cue_ball()
    assert cue is not None
    assert cue.center[0] > start[0] + 20
    assert cue.state in (TRACK_MOVING, TRACK_STATIONARY)
    assert cue.velocity[0] > 0


def test_tracker_keeps_ids_for_nearby_balls():
    """Requirement: temporal tracking must avoid switching IDs between nearby balls."""
    tr = BallTracker()
    a = Detection((100, 100), 10, 0.9, CLASS_SOLID, 0.8, (40, 150, 200))   # blue-ish
    b = Detection((118, 100), 10, 0.9, CLASS_SOLID, 0.8, (60, 200, 90))    # green-ish
    tr.update([a, b], 0.0)
    id_a = min(tr.tracks.values(), key=lambda t: t.center[0]).id
    for i in range(1, 6):
        tr.update([Detection((100 + i * 0.5, 100), 10, 0.9, CLASS_SOLID, 0.8, (40, 150, 200)),
                   Detection((118 + i * 0.5, 100), 10, 0.9, CLASS_SOLID, 0.8, (60, 200, 90))],
                  i * 0.033)
    still_left = min(tr.tracks.values(), key=lambda t: t.center[0]).id
    assert still_left == id_a, "IDs swapped between nearby balls"


def test_cue_ball_selected_automatically():
    tr = BallTracker()
    tr.update([Detection((100, 100), 10, 0.8, CLASS_SOLID, 0.8, (40, 150, 200)),
               Detection((200, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.0)
    assert tr.cue_id is not None
    assert tr.cue_ball().ball_class == CLASS_CUE
    assert sum(1 for t in tr.tracks.values() if t.is_cue) == 1


def test_hiding_cue_outline_does_not_disable_tracking():
    """Requirement: hiding the cue-ball outline must not disable cue tracking."""
    tr = BallTracker()
    tr.update([Detection((100, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.0)
    cid = tr.cue_id
    assert tr.set_outline_visible(cid, False) is True
    assert tr.tracks[cid].outline_visible is False
    # tracking continues
    tr.update([Detection((140, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.033)
    assert tr.cue_id == cid
    assert tr.cue_ball().center[0] > 110


def test_manual_class_correction_and_target_selection():
    tr = BallTracker()
    tr.update([Detection((100, 100), 10, 0.5, CLASS_SOLID, 0.3, (40, 150, 200)),
               Detection((200, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.0)
    other = next(t for t in tr.tracks.values() if t.ball_class == CLASS_SOLID)
    assert tr.set_class(other.id, CLASS_STRIPE) is True
    assert tr.tracks[other.id].ball_class == CLASS_STRIPE
    assert tr.set_target(other.id) is True
    assert tr.target_id == other.id
    assert tr.tracks[other.id].is_target is True
    assert tr.set_target(None) is True
    assert tr.target_id is None


def test_manual_ball_added_when_detection_fails():
    tr = BallTracker()
    tr.update([], 0.0)
    assert tr.ball_count() == 0
    added = tr.add_manual_ball((150, 150), 11, CLASS_SOLID)
    assert tr.ball_count() == 1
    assert added.manual is True
    assert tr.remove_track(added.id) is True
    assert tr.ball_count() == 0


def test_tracker_survives_brief_occlusion():
    tr = BallTracker(max_missed_frames=5)
    tr.update([Detection((100, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.0)
    cid = tr.cue_id
    for i in range(1, 4):          # ball disappears for 3 frames
        tr.update([], i * 0.033)
    assert tr.cue_id == cid, "cue ball ID lost during a brief occlusion"


def test_tracker_estimates_velocity():
    tr = BallTracker()
    tr.update([Detection((100, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))], 0.0)
    for i in range(1, 10):
        tr.update([Detection((100 + i * 10, 100), 10, 0.9, CLASS_CUE, 0.95, (210, 128, 128))],
                  i * 0.1)          # 10 px per 0.1 s = 100 px/s
    v = tr.cue_ball().velocity[0]
    assert v == pytest.approx(100.0, rel=0.2)


# ---------------------------------------------------------------------------
# Manual calibration
# ---------------------------------------------------------------------------
def test_manual_calibration_corners_and_six_pockets(tmp_path):
    prof = CalibrationProfile(name="t1")
    prof.set_corners([(100, 100), (500, 100), (500, 300), (100, 300)])
    for i in range(6):
        prof.place_pocket(i, (100 + i * 40, 300 - i * 20), 12.0)
    assert prof.is_complete
    assert len(prof.pockets) == 6
    assert [p.label for p in prof.pockets] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert prof.has_manual_override


def test_pockets_can_be_moved_and_resized_independently():
    prof = CalibrationProfile()
    prof.set_rect(0, 0, 400, 200)
    prof.auto_place_pockets_from_rect()
    before = [p.center for p in prof.pockets]
    assert prof.move_pocket(2, (55.0, 66.0)) is True
    assert prof.resize_pocket(2, 25.0) is True
    after = [p.center for p in prof.pockets]
    assert after[2] == (55.0, 66.0)
    assert after[0] == before[0] and after[1] == before[1]     # others unchanged
    assert prof.pockets[2].radius == 25.0
    assert prof.pockets[0].radius != 25.0


def test_pocket_index_bounds_enforced():
    prof = CalibrationProfile()
    with pytest.raises(ValueError):
        prof.place_pocket(6, (0, 0))
    with pytest.raises(ValueError):
        prof.place_pocket(-1, (0, 0))


def test_calibration_save_and_reload(tmp_path):
    store = CalibrationStore(str(tmp_path))
    prof = CalibrationProfile(name="mytab")
    prof.set_rect(50, 60, 800, 400)
    prof.auto_place_pockets_from_rect()
    prof.set_table_size(254.0, 127.0)
    path = store.save(prof)
    assert os.path.isfile(path)
    loaded = store.load("mytab")
    assert loaded is not None
    assert loaded.rect.left == 50 and loaded.rect.width == 800
    assert len(loaded.pockets) == 6
    assert loaded.table_width == 254.0
    assert "mytab" in store.list_profiles()
    assert store.delete("mytab") is True
    assert store.load("mytab") is None


def test_calibration_reset():
    prof = CalibrationProfile()
    prof.set_rect(10, 10, 100, 50)
    prof.auto_place_pockets_from_rect()
    prof.reset()
    assert prof.rect.width == 0
    assert prof.pockets == []
    assert prof.is_complete is False


def test_manual_calibration_overrides_automatic_detection():
    """Requirement: manual calibration must take priority over unreliable auto results."""
    img = render_synthetic_table(1280, 720, felt="green")
    det = detect_table(img)
    prof = CalibrationProfile()
    prof.set_rect(11, 22, 333, 111)      # deliberate manual calibration
    prof.auto_place_pockets_from_rect()
    assert prof.source == SOURCE_MANUAL
    applied = prof.apply_automatic_detection(det)
    assert applied is False
    assert prof.rect.left == 11 and prof.rect.width == 333


def test_unreliable_automatic_detection_is_rejected():
    prof = CalibrationProfile()

    class FakeDet:
        found = True
        rect = ScreenRect(0, 0, 100, 50)
        corners = None
        cushion_lines = None
        pockets = []
        confidence = 0.05               # unreliable

    assert prof.apply_automatic_detection(FakeDet()) is False
    assert "below threshold" in prof.notes


def test_automatic_detection_applied_when_no_manual_override():
    img = render_synthetic_table(1280, 720, felt="blue")
    det = detect_table(img)
    prof = CalibrationProfile()
    assert prof.apply_automatic_detection(det) is True
    assert prof.source == SOURCE_AUTO
    assert len(prof.pockets) >= 1


def test_cushion_line_dragging_updates_rect():
    prof = CalibrationProfile()
    prof.set_rect(100, 100, 400, 200)
    prof.set_cushion_lines(left=110, right=480, top=105, bottom=290)
    assert prof.rect.left == 110
    assert prof.rect.width == 370
    assert prof.rect.height == 185


# ---------------------------------------------------------------------------
# Screen scaling / coordinate system
# ---------------------------------------------------------------------------
def test_transform_round_trip_axis_aligned():
    tf = TableTransform.from_rect(100, 50, 800, 400)
    for wx, wy in [(0, 0), (50, 20), (-127, -63.5), (127, 63.5)]:
        sx, sy = tf.world_to_screen(wx, wy)
        rx, ry = tf.screen_to_world(sx, sy)
        assert rx == pytest.approx(wx, abs=1e-6)
        assert ry == pytest.approx(wy, abs=1e-6)


def test_transform_centre_maps_to_world_origin():
    tf = TableTransform.from_rect(200, 100, 600, 300)
    cx, cy = tf.rect.centre
    assert tf.screen_to_world(cx, cy) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_transform_scales_correctly_across_resolutions():
    """Requirement: physics must be independent of screen resolution."""
    for w, h in [(640, 320), (1280, 640), (1920, 960), (2560, 1280), (3840, 1920)]:
        tf = TableTransform.from_rect(0, 0, w, h)
        # a point at 25% of the width maps to the same world x regardless of size
        wx, wy = tf.screen_to_world(w * 0.25, h * 0.75)
        assert wx == pytest.approx(-TABLE_WIDTH * 0.25, rel=1e-6)
        assert wy == pytest.approx(-TABLE_HEIGHT * 0.25, rel=1e-6)


def test_transform_handles_dpi_scaling():
    tf = TableTransform.from_rect(0, 0, 960, 480, dpi_scale=2.0)
    assert tf.dpi_scale == 2.0
    assert tf.world_length_to_screen(10.0) == pytest.approx(tf.uniform_scale * 10.0)


def test_transform_perspective_round_trip():
    corners = [(110, 95), (690, 105), (700, 400), (100, 390)]   # keystone quad
    tf = TableTransform.from_corners(corners)
    assert tf.has_perspective
    for wx, wy in [(0, 0), (40, 20), (-60, -30)]:
        sx, sy = tf.world_to_screen(wx, wy)
        rx, ry = tf.screen_to_world(sx, sy)
        assert rx == pytest.approx(wx, abs=1e-3)
        assert ry == pytest.approx(wy, abs=1e-3)


def test_transform_radius_conversion():
    tf = TableTransform.from_rect(0, 0, 1016, 508)   # exactly 4 px per world unit
    assert tf.scale_x == pytest.approx(4.0)
    assert tf.world_radius_to_screen(3.800475) == pytest.approx(3.800475 * 4.0, rel=1e-6)
    assert tf.screen_radius_to_world(40.0) == pytest.approx(10.0, rel=1e-6)


def test_transform_serialisation():
    tf = TableTransform.from_rect(10, 20, 300, 150, dpi_scale=1.5)
    d = tf.to_dict()
    tf2 = TableTransform.from_dict(d)
    assert tf2.rect.left == 10 and tf2.rect.width == 300
    assert tf2.dpi_scale == 1.5


def test_calibration_profile_world_pockets():
    prof = CalibrationProfile()
    prof.set_rect(0, 0, 1016, 508)      # 4 px per world unit
    prof.auto_place_pockets_from_rect()
    pw = prof.pockets_world()
    assert len(pw) == 6
    # P5 is the bottom-middle pocket -> world (0, -63.5)
    p5 = next(p for p in pw if p["label"] == "P5")
    assert p5["world_center"][0] == pytest.approx(0.0, abs=1e-6)
    assert p5["world_center"][1] == pytest.approx(-TABLE_HEIGHT / 2, abs=1e-6)


def test_end_to_end_detect_track_world_positions():
    """Detect a table, detect balls, track them and get world positions."""
    tr = BallTracker()
    t = 0.0
    for felt in ("green", "blue"):
        tr.reset()
        img = render_synthetic_table(1280, 720, t=0.0, felt=felt)
        det, balls = _detect(img)
        tf = det.to_transform()
        dets = [Detection(b.center, b.radius, b.confidence, b.ball_class,
                          b.class_confidence) for b in balls]
        tracks = tr.update(dets, t, transform=tf)
        assert len(tracks) >= 5
        assert tr.cue_ball() is not None
        for tk in tracks:
            wx, wy = tk.world_position
            assert abs(wx) <= TABLE_WIDTH / 2 + 5
            assert abs(wy) <= TABLE_HEIGHT / 2 + 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
