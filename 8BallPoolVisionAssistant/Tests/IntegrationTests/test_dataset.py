"""Dataset integration tests (Phase 8).

These run against the ACTUAL supplied dataset in the repository root, so they
verify the claims made in the documentation rather than trusting them.
"""

import os
import sys
import csv

import pytest

APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))          # app root
REPO_ROOT = os.path.dirname(ROOT)                              # supplied dataset
sys.path.insert(0, ROOT)
import _bootstrap  # noqa: F401

from Dataset.prepare_dataset import (
    inspect_dataset, check_leakage, analyse_split, read_annotations,
    source_video_of, convert_split_to_yolo, resplit_by_video,
    write_data_yaml, CLASS_NAMES, CLASS_TO_ID, Box)
from Dataset.annotate_pockets import (
    AnnotationStore, ImageAnnotation, POCKET_LABELS, BALL_SUBCLASSES)

HAVE_DATASET = os.path.isdir(os.path.join(REPO_ROOT, "train"))
requires_dataset = pytest.mark.skipif(not HAVE_DATASET,
                                       reason="supplied dataset not present")


# ---------------------------------------------------------------------------
# Real dataset facts (inspected, not assumed)
# ---------------------------------------------------------------------------
@requires_dataset
def test_dataset_contains_only_ball_and_collision_classes():
    """The dataset must NOT be assumed to contain pocket/table/boundary labels."""
    info = inspect_dataset(REPO_ROOT)
    assert set(info["classes_present"]) == {"ball", "collision"}
    assert info["has_pocket_annotations"] is False
    assert info["has_table_annotations"] is False
    assert info["has_boundary_annotations"] is False
    assert info["has_ball_subclasses"] is False


@requires_dataset
def test_dataset_split_counts_match_reality():
    info = inspect_dataset(REPO_ROOT)
    assert info["splits"]["train"]["images"] == 1263
    assert info["splits"]["valid"]["images"] == 122
    assert info["splits"]["test"]["images"] == 60
    assert info["totals"]["class_counts"]["ball"] == 25301
    assert info["totals"]["class_counts"]["collision"] == 785


@requires_dataset
def test_dataset_leakage_is_detected_and_reported():
    """All three source videos appear in every supplied split -> leakage."""
    leak = check_leakage(REPO_ROOT)
    assert leak["leaky"] is True
    assert leak["warnings"]
    for key, videos in leak["shared_videos"].items():
        assert len(videos) == 3, f"expected 3 shared videos for {key}"


@requires_dataset
def test_source_video_extraction():
    name = ("Screen-Recording-2024-07-07-at-2_13_48-AM_mov-0075_jpg.rf."
            "4500abe15bd346869d19e08d76f461b3.jpg")
    assert source_video_of(name) == "Screen-Recording-2024-07-07-at-2_13_48-AM_mov"


@requires_dataset
def test_annotations_are_well_formed_and_boxes_valid():
    rep = analyse_split(os.path.join(REPO_ROOT, "test"))
    assert rep.images > 0 and rep.boxes > 0
    assert rep.invalid_boxes == 0
    assert rep.missing_files == []


@requires_dataset
def test_boxes_are_roughly_square_like_balls():
    boxes = [b for b in read_annotations(os.path.join(REPO_ROOT, "test", "_annotations.csv"))
             if b.cls == "ball"]
    assert boxes
    ratios = [(b.xmax - b.xmin) / max(1e-6, (b.ymax - b.ymin)) for b in boxes]
    inside = [r for r in ratios if 0.75 <= r <= 1.33]
    assert len(inside) / len(ratios) > 0.85, "ball boxes should be roughly square"


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def test_box_to_yolo_normalisation():
    b = Box("f.jpg", 100, 200, "ball", 10, 20, 30, 60)
    y = b.to_yolo()
    assert y[0] == CLASS_TO_ID["ball"]
    assert y[1] == pytest.approx(20 / 100)
    assert y[2] == pytest.approx(40 / 200)
    assert y[3] == pytest.approx(20 / 100)
    assert y[4] == pytest.approx(40 / 200)


def test_box_to_yolo_rejects_invalid():
    assert Box("f.jpg", 0, 100, "ball", 1, 1, 2, 2).to_yolo() is None
    assert Box("f.jpg", 100, 100, "ball", 50, 50, 40, 60).to_yolo() is None
    assert Box("f.jpg", 100, 100, "unknown-class", 1, 1, 2, 2).to_yolo() is None


def test_class_mapping_is_preserved():
    assert CLASS_NAMES == ["ball", "collision"]
    assert CLASS_TO_ID == {"ball": 0, "collision": 1}


@requires_dataset
def test_convert_split_to_yolo_writes_labels(tmp_path):
    out_img = str(tmp_path / "images")
    out_lbl = str(tmp_path / "labels")
    rep = convert_split_to_yolo(os.path.join(REPO_ROOT, "test"), out_img, out_lbl)
    labels = os.listdir(out_lbl)
    assert len(labels) == rep.images
    assert labels, "no label files written"
    # label content is normalised YOLO format
    with open(os.path.join(out_lbl, labels[0])) as fh:
        line = fh.readline().strip().split()
    assert len(line) == 5
    assert int(line[0]) in (0, 1)
    for v in line[1:]:
        assert 0.0 <= float(v) <= 1.0


@requires_dataset
def test_resplit_by_video_has_no_leakage(tmp_path):
    out = str(tmp_path / "yolo")
    rep = resplit_by_video(REPO_ROOT, out, classes=CLASS_NAMES)
    assert rep["warning"]
    tv = set(rep["train_videos"])
    vv = set(rep["val_videos"])
    sv = set(rep["test_videos"])
    assert not (tv & vv), "a video appears in both train and val"
    assert not (tv & sv), "a video appears in both train and test"
    assert not (vv & sv), "a video appears in both val and test"
    assert rep["written"].get("train", 0) > 0
    assert rep["written"].get("val", 0) > 0
    assert os.path.isfile(rep["data_yaml"])


def test_write_data_yaml(tmp_path):
    p = write_data_yaml(str(tmp_path), CLASS_NAMES)
    text = open(p).read()
    assert "nc: 2" in text
    assert "0: ball" in text and "1: collision" in text


# ---------------------------------------------------------------------------
# Missing-annotation workflow (pockets / table / ball subclasses)
# ---------------------------------------------------------------------------
def test_annotation_store_creates_table_and_six_pockets(tmp_path):
    store = AnnotationStore(str(tmp_path / "ann.json"))
    store.set_table("img1.jpg", 1280, 720, [(100, 100), (900, 100), (900, 500), (100, 500)])
    for i in range(6):
        store.set_pocket("img1.jpg", 1280, 720, i, (100 + i * 100, 300), 14.0)
    assert store.mark_complete("img1.jpg") is True
    st = store.stats()
    assert st["images_annotated"] == 1
    assert st["with_table"] == 1 and st["with_six_pockets"] == 1 and st["complete"] == 1


def test_annotation_store_persists(tmp_path):
    path = str(tmp_path / "ann.json")
    store = AnnotationStore(path)
    store.set_table("a.jpg", 640, 480, [(0, 0), (600, 0), (600, 300), (0, 300)])
    for i in range(6):
        store.set_pocket("a.jpg", 640, 480, i, (i * 50, 10), 9.0)
    store.save()
    reloaded = AnnotationStore(path)
    assert "a.jpg" in reloaded.annotations
    assert len(reloaded.annotations["a.jpg"].pockets) == 6
    assert reloaded.annotations["a.jpg"].table_corners[1] == (600.0, 0.0)


def test_annotation_validates_inputs(tmp_path):
    store = AnnotationStore(str(tmp_path / "ann.json"))
    with pytest.raises(ValueError):
        store.set_table("x.jpg", 10, 10, [(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        store.set_pocket("x.jpg", 10, 10, 6, (0, 0), 5.0)
    with pytest.raises(ValueError):
        store.set_pocket("x.jpg", 10, 10, 0, (0, 0), 0.0)
    with pytest.raises(ValueError):
        store.set_ball_subclass("x.jpg", 10, 10, 0, "not-a-class")


def test_pocket_labels_and_ball_subclasses():
    assert POCKET_LABELS == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert BALL_SUBCLASSES == ["cue", "solid", "stripe", "eight"]


def test_ball_subclass_manifest(tmp_path):
    store = AnnotationStore(str(tmp_path / "ann.json"))
    store.set_ball_subclass("a.jpg", 640, 480, 0, "cue")
    store.set_ball_subclass("a.jpg", 640, 480, 1, "stripe")
    res = store.export_ball_subclass_manifest([])
    assert res["rows"] == 2
    st = store.stats()
    assert st["ball_subclass_counts"]["cue"] == 1
    assert st["ball_subclass_counts"]["stripe"] == 1


def test_export_yolo_table_pockets(tmp_path):
    store = AnnotationStore(str(tmp_path / "ann.json"))
    store.set_table("a.jpg", 1000, 500, [(100, 100), (900, 100), (900, 400), (100, 400)])
    for i in range(6):
        store.set_pocket("a.jpg", 1000, 500, i, (150 + i * 100, 250), 20.0)
    out = str(tmp_path / "export")
    res = store.export_yolo_table_pockets(out)
    assert res["exported_images"] == 1
    label = open(os.path.join(out, "labels", "a.txt")).read().strip().splitlines()
    assert len(label) == 7           # 1 table + 6 pockets
    assert label[0].startswith("0 ") # table class id
    assert label[1].startswith("1 ") # pocket class id


def test_image_annotation_round_trip():
    a = ImageAnnotation("x.jpg", 100, 200,
                        table_corners=[(1, 2), (3, 4), (5, 6), (7, 8)],
                        playing_area=(1, 2, 6, 6), complete=True)
    d = a.to_dict()
    b = ImageAnnotation.from_dict(d)
    assert b.image == "x.jpg" and b.width == 100
    assert b.table_corners[0] == (1.0, 2.0)
    assert b.complete is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# --------------------------------------------------------------------------
# CLI behaviour used by the WPF "Dataset and Model" page and the PowerShell scripts
# --------------------------------------------------------------------------
def _run(args, cwd=APP_ROOT):
    import subprocess, sys
    return subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True,
                          text=True, timeout=180)


def test_prepare_dataset_cli_prints_parseable_json():
    """The WPF app runs `prepare_dataset.py <root>` and parses stdout as JSON."""
    import json, os
    if not os.path.isdir(os.path.join(REPO_ROOT, "train")):
        pytest.skip("supplied dataset not present")
    r = _run([os.path.join(APP_ROOT, "Dataset", "prepare_dataset.py"), REPO_ROOT])
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    for key in ("totals", "classes_present", "splits", "leakage",
                "has_pocket_annotations", "has_table_annotations",
                "has_boundary_annotations", "has_ball_subclasses"):
        assert key in doc
    assert "leaky" in doc["leakage"] and "warnings" in doc["leakage"]
    assert set(doc["totals"]) >= {"images", "boxes"}


def test_train_model_dry_run_writes_nothing():
    import os, tempfile
    if not os.path.isdir(os.path.join(REPO_ROOT, "train")):
        pytest.skip("supplied dataset not present")
    out = os.path.join(tempfile.mkdtemp(), "should_not_exist")
    r = _run([os.path.join(APP_ROOT, "scripts", "train_model.py"),
              "--dataset-root", REPO_ROOT, "--out", out, "--dry-run"])
    assert r.returncode == 0, r.stderr
    assert not os.path.exists(out), "--dry-run must not create the output folder"
    assert "nothing was written" in r.stdout.lower()


def test_train_model_has_convert_only_flag():
    """The PowerShell scripts call --convert-only; it must exist."""
    import os
    r = _run([os.path.join(APP_ROOT, "scripts", "train_model.py"), "--help"])
    assert r.returncode == 0, r.stderr
    assert "--convert-only" in r.stdout
    assert "--dry-run" in r.stdout
