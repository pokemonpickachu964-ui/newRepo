"""Convert the supplied Roboflow TFOD-style CSV annotations to YOLO format.

The reference repository ships `train/`, `valid/` and `test/` folders containing
images plus `_annotations.csv` in Roboflow's CSV format:

    filename,width,height,class,xmin,ymin,xmax,ymax

Verified contents of the supplied dataset (inspected, not assumed):
  * classes present: `ball` and `collision`  -- there are NO pocket, table or
    boundary annotations in this dataset,
  * 1,263 train / 122 valid / 60 test annotated images (25,301 `ball` boxes and
    785 `collision` boxes in total),
  * images come from only THREE source videos, and every video appears in all
    three supplied splits, so the supplied split LEAKS video frames between
    train/valid/test (see `check_leakage()`).

This module:
  * converts CSV -> YOLO `class cx cy w h` (normalised),
  * preserves the class mapping explicitly,
  * supports a leakage-safe re-split grouped by source video,
  * reports the class distribution so the imbalance is visible.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Class mapping is preserved from the supplied dataset. `collision` is kept as a
# second class so no information is lost; the application's ball detector uses
# the `ball` class and derives cue/solid/stripe/eight from appearance, because
# the dataset does not contain those labels.
CLASS_NAMES = ["ball", "collision"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

VIDEO_SUFFIX = re.compile(r"-\d+_jpg\.rf\.[0-9a-f]+\.\w+$")


@dataclass
class Box:
    filename: str
    width: int
    height: int
    cls: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def to_yolo(self) -> Optional[Tuple[int, float, float, float, float]]:
        """Return (class_id, cx, cy, w, h) normalised to 0..1, or None if invalid."""
        if self.width <= 0 or self.height <= 0:
            return None
        bw = self.xmax - self.xmin
        bh = self.ymax - self.ymin
        if bw <= 0 or bh <= 0:
            return None
        cx = (self.xmin + self.xmax) / 2.0 / self.width
        cy = (self.ymin + self.ymax) / 2.0 / self.height
        w = bw / self.width
        h = bh / self.height
        cid = CLASS_TO_ID.get(self.cls)
        if cid is None:
            return None
        clamp = lambda v: max(0.0, min(1.0, v))
        return (cid, clamp(cx), clamp(cy), clamp(w), clamp(h))


@dataclass
class DatasetReport:
    images: int = 0
    boxes: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    images_per_class: Dict[str, int] = field(default_factory=dict)
    source_videos: Dict[str, int] = field(default_factory=dict)
    missing_files: List[str] = field(default_factory=list)
    invalid_boxes: int = 0

    def to_dict(self) -> dict:
        return {
            "images": self.images, "boxes": self.boxes,
            "class_counts": self.class_counts,
            "images_per_class": self.images_per_class,
            "source_videos": self.source_videos,
            "missing_files": self.missing_files[:20],
            "missing_file_count": len(self.missing_files),
            "invalid_boxes": self.invalid_boxes,
        }


def source_video_of(filename: str) -> str:
    """Strip the frame index and Roboflow hash to recover the source video name."""
    return VIDEO_SUFFIX.sub("", filename)


def read_annotations(csv_path: str) -> List[Box]:
    boxes: List[Box] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                boxes.append(Box(
                    filename=row["filename"].strip(),
                    width=int(float(row["width"])),
                    height=int(float(row["height"])),
                    cls=row["class"].strip(),
                    xmin=float(row["xmin"]), ymin=float(row["ymin"]),
                    xmax=float(row["xmax"]), ymax=float(row["ymax"]),
                ))
            except (KeyError, ValueError):
                continue
    return boxes


def analyse_split(split_dir: str) -> DatasetReport:
    """Inspect one split directory and report what it actually contains."""
    rep = DatasetReport()
    csv_path = os.path.join(split_dir, "_annotations.csv")
    if not os.path.isfile(csv_path):
        return rep
    boxes = read_annotations(csv_path)
    rep.boxes = len(boxes)
    per_class = Counter(b.cls for b in boxes)
    rep.class_counts = dict(per_class)
    images = {b.filename for b in boxes}
    rep.images = len(images)
    img_per_class: Dict[str, set] = defaultdict(set)
    for b in boxes:
        img_per_class[b.cls].add(b.filename)
    rep.images_per_class = {k: len(v) for k, v in img_per_class.items()}
    rep.source_videos = dict(Counter(source_video_of(f) for f in images))
    for f in images:
        if not os.path.isfile(os.path.join(split_dir, f)):
            rep.missing_files.append(f)
    for b in boxes:
        if b.to_yolo() is None:
            rep.invalid_boxes += 1
    return rep


def check_leakage(dataset_root: str) -> dict:
    """Detect train/valid/test leakage.

    Reports shared filenames and shared SOURCE VIDEOS across splits. Consecutive
    frames of the same video in different splits leak scene, lighting and ball
    positions, which inflates any measured detection accuracy.
    """
    splits = {}
    for name in ("train", "valid", "test"):
        d = os.path.join(dataset_root, name)
        csv_path = os.path.join(d, "_annotations.csv")
        if not os.path.isfile(csv_path):
            continue
        imgs = {b.filename for b in read_annotations(csv_path)}
        splits[name] = {"images": imgs, "videos": {source_video_of(i) for i in imgs}}

    out = {"splits": {k: {"images": len(v["images"]), "videos": sorted(v["videos"])}
                      for k, v in splits.items()},
           "shared_filenames": {}, "shared_videos": {}, "leaky": False, "warnings": []}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            key = f"{a}&{b}"
            shared_f = splits[a]["images"] & splits[b]["images"]
            shared_v = splits[a]["videos"] & splits[b]["videos"]
            out["shared_filenames"][key] = len(shared_f)
            out["shared_videos"][key] = sorted(shared_v)
            if shared_f:
                out["leaky"] = True
                out["warnings"].append(
                    f"{len(shared_f)} identical images appear in both {a} and {b}.")
            if shared_v:
                out["leaky"] = True
                out["warnings"].append(
                    f"{len(shared_v)} source video(s) appear in both {a} and {b}: "
                    + ", ".join(sorted(shared_v)))
    if out["leaky"]:
        out["warnings"].append(
            "Consecutive frames from the same video in different splits leak scene and "
            "ball positions. Accuracy measured on this split will be optimistic; use "
            "resplit_by_video() for an honest evaluation.")
    return out


def convert_split_to_yolo(split_dir: str, out_images: str, out_labels: str,
                          classes: Sequence[str] = tuple(CLASS_NAMES),
                          copy_images: bool = True) -> DatasetReport:
    """Convert one CSV split into YOLO `images/` + `labels/` layout."""
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)
    rep = analyse_split(split_dir)
    csv_path = os.path.join(split_dir, "_annotations.csv")
    if not os.path.isfile(csv_path):
        return rep

    allowed = set(classes)
    by_file: Dict[str, List[Box]] = defaultdict(list)
    for b in read_annotations(csv_path):
        if b.cls in allowed:
            by_file[b.filename].append(b)

    for filename, boxes in by_file.items():
        src = os.path.join(split_dir, filename)
        if not os.path.isfile(src):
            rep.missing_files.append(filename)
            continue
        base = os.path.splitext(filename)[0]
        label_path = os.path.join(out_labels, base + ".txt")
        lines = []
        for b in boxes:
            y = b.to_yolo()
            if y is None:
                rep.invalid_boxes += 1
                continue
            lines.append(f"{y[0]} {y[1]:.6f} {y[2]:.6f} {y[3]:.6f} {y[4]:.6f}")
        with open(label_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        if copy_images:
            dst = os.path.join(out_images, filename)
            if not os.path.isfile(dst):
                shutil.copy2(src, dst)
    return rep


def write_data_yaml(out_root: str, classes: Sequence[str] = tuple(CLASS_NAMES)) -> str:
    """Write the YOLO `data.yaml` describing the converted dataset."""
    path = os.path.join(out_root, "data.yaml")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    content = (
        "# Generated by Dataset/prepare_dataset.py\n"
        f"path: {os.path.abspath(out_root).replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(classes)}\n"
        "names:\n"
        f"{names}\n"
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


def resplit_by_video(dataset_root: str, out_root: str,
                     train_frac: float = 0.7, val_frac: float = 0.15,
                     classes: Sequence[str] = tuple(CLASS_NAMES),
                     seed: int = 1234) -> dict:
    """Leakage-safe re-split grouped by source video.

    Because the supplied splits all contain frames from the same three videos,
    this rebuilds the split so that each source video's frames go into exactly
    one split. With only three source videos the result is necessarily coarse --
    this is reported explicitly rather than hidden.
    """
    import random
    rng = random.Random(seed)

    all_boxes: List[Box] = []
    for name in ("train", "valid", "test"):
        d = os.path.join(dataset_root, name)
        csv_path = os.path.join(d, "_annotations.csv")
        if os.path.isfile(csv_path):
            for b in read_annotations(csv_path):
                src_dir = d
                b._src_dir = src_dir  # type: ignore[attr-defined]
                all_boxes.append(b)

    images = {}
    for b in all_boxes:
        images.setdefault(b.filename, getattr(b, "_src_dir", None))

    videos = sorted({source_video_of(f) for f in images})
    rng.shuffle(videos)
    n = len(videos)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 1
    train_v = set(videos[:n_train])
    val_v = set(videos[n_train:n_train + n_val])
    test_v = set(videos[n_train + n_val:])
    if not test_v and len(videos) > 1:
        # guarantee a test split by moving the last validation video
        last = sorted(val_v)[-1] if val_v else None
        if last:
            val_v.discard(last)
            test_v.add(last)
    if not val_v and len(videos) > 2:
        # YOLO requires a non-empty validation split; take one video from train.
        # With only three source videos each split holds whole videos, which is
        # reported in the returned warning rather than hidden.
        donor = sorted(train_v)[-1]
        train_v.discard(donor)
        val_v.add(donor)

    split_of = {}
    for f in images:
        v = source_video_of(f)
        split_of[f] = "train" if v in train_v else ("val" if v in val_v else "test")

    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(out_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_root, "labels", split), exist_ok=True)

    written = Counter()
    per_file: Dict[str, List[Box]] = defaultdict(list)
    for b in all_boxes:
        if b.cls in set(classes):
            per_file[b.filename].append(b)

    for filename, boxes in per_file.items():
        split = split_of[filename]
        src_dir = images[filename]
        src = os.path.join(src_dir, filename) if src_dir else filename
        if not os.path.isfile(src):
            continue
        base = os.path.splitext(filename)[0]
        lines = []
        for b in boxes:
            y = b.to_yolo()
            if y is None:
                continue
            lines.append(f"{y[0]} {y[1]:.6f} {y[2]:.6f} {y[3]:.6f} {y[4]:.6f}")
        with open(os.path.join(out_root, "labels", split, base + ".txt"), "w",
                  encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        dst = os.path.join(out_root, "images", split, filename)
        if not os.path.isfile(dst):
            shutil.copy2(src, dst)
        written[split] += 1

    yaml_path = write_data_yaml(out_root, classes)
    return {
        "written": dict(written),
        "train_videos": sorted(train_v),
        "val_videos": sorted(val_v),
        "test_videos": sorted(test_v),
        "data_yaml": yaml_path,
        "warning": (f"Only {n} source video(s) exist in this dataset, so a video-grouped "
                    f"split is necessarily coarse: each split contains whole videos. "
                    f"Metrics on such a split measure generalisation to an unseen video, "
                    f"which is the honest target, but expect high variance."),
    }


def inspect_dataset(dataset_root: str) -> dict:
    """Full factual inspection of the supplied dataset."""
    out = {"root": os.path.abspath(dataset_root), "splits": {}, "totals": {}}
    total_imgs = total_boxes = 0
    cls_total = Counter()
    for name in ("train", "valid", "test"):
        d = os.path.join(dataset_root, name)
        if not os.path.isdir(d):
            continue
        rep = analyse_split(d)
        out["splits"][name] = rep.to_dict()
        total_imgs += rep.images
        total_boxes += rep.boxes
        cls_total.update(rep.class_counts)
    out["totals"] = {"images": total_imgs, "boxes": total_boxes,
                     "class_counts": dict(cls_total)}
    out["classes_present"] = sorted(cls_total.keys())
    out["has_pocket_annotations"] = any("pocket" in c.lower() for c in cls_total)
    out["has_table_annotations"] = any("table" in c.lower() for c in cls_total)
    out["has_boundary_annotations"] = any("bound" in c.lower() or "cushion" in c.lower()
                                          for c in cls_total)
    out["has_ball_subclasses"] = any(c.lower() in ("cue", "solid", "stripe", "eight", "8")
                                     for c in cls_total)
    out["leakage"] = check_leakage(dataset_root)
    return out


if __name__ == "__main__":  # pragma: no cover
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    import json
    print(json.dumps(inspect_dataset(root), indent=2))
