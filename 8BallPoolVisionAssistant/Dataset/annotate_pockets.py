"""Annotation workflow for the labels the supplied dataset does NOT contain.

Verified fact: the supplied Roboflow dataset contains only `ball` and `collision`
boxes. It has NO pocket, table-surface, cushion/boundary annotations and no
cue/solid/stripe/eight sub-classes (see prepare_dataset.inspect_dataset).

This tool lets the user create those missing annotations locally:

  * table quad (four corners) per image,
  * six pocket circles (P1-P6) per image,
  * optional cue/solid/stripe/eight sub-labels for existing ball boxes.

Annotations are written to `annotations/pockets_tables.json` in this project and
can be exported to YOLO-detection format for training a table/pocket model, and
to a classification manifest for training a ball-subclass classifier.

The interactive part needs a display; a fully scriptable API is provided so the
workflow is also usable headless (and it is covered by automated tests).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

POCKET_LABELS = ["P1", "P2", "P3", "P4", "P5", "P6"]
BALL_SUBCLASSES = ["cue", "solid", "stripe", "eight"]

ANN_FORMAT_VERSION = 1


@dataclass
class PocketAnnotation:
    index: int                    # 0..5
    label: str
    center: Tuple[float, float]
    radius: float


@dataclass
class ImageAnnotation:
    image: str
    width: int
    height: int
    table_corners: Optional[List[Tuple[float, float]]] = None   # TL, TR, BR, BL
    playing_area: Optional[Tuple[float, float, float, float]] = None  # x,y,w,h
    pockets: List[PocketAnnotation] = field(default_factory=list)
    ball_subclasses: Dict[int, str] = field(default_factory=dict)  # ball box idx -> subclass
    complete: bool = False
    source: str = "manual"

    def to_dict(self) -> dict:
        return {
            "image": self.image, "width": self.width, "height": self.height,
            "table_corners": [list(c) for c in self.table_corners] if self.table_corners else None,
            "playing_area": list(self.playing_area) if self.playing_area else None,
            "pockets": [{"index": p.index, "label": p.label,
                         "center": list(p.center), "radius": p.radius} for p in self.pockets],
            "ball_subclasses": {str(k): v for k, v in self.ball_subclasses.items()},
            "complete": self.complete,
            "source": self.source,
        }

    @staticmethod
    def from_dict(d: dict) -> "ImageAnnotation":
        corners = d.get("table_corners")
        pa = d.get("playing_area")
        return ImageAnnotation(
            image=d["image"], width=int(d["width"]), height=int(d["height"]),
            table_corners=[(float(c[0]), float(c[1])) for c in corners] if corners else None,
            playing_area=tuple(float(v) for v in pa) if pa else None,
            pockets=[PocketAnnotation(int(p["index"]), p.get("label", f"P{int(p['index']) + 1}"),
                                      (float(p["center"][0]), float(p["center"][1])),
                                      float(p["radius"])) for p in d.get("pockets", [])],
            ball_subclasses={int(k): v for k, v in d.get("ball_subclasses", {}).items()},
            complete=bool(d.get("complete", False)),
            source=d.get("source", "manual"))


class AnnotationStore:
    """Read/write the missing table/pocket/ball-subclass annotations."""

    def __init__(self, path: Optional[str] = None):
        here = os.path.dirname(os.path.abspath(__file__))
        self.path = path or os.path.join(here, "annotations", "pockets_tables.json")
        self.annotations: Dict[str, ImageAnnotation] = {}
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> None:
        if not os.path.isfile(self.path):
            self.annotations = {}
            return
        with open(self.path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.annotations = {a["image"]: ImageAnnotation.from_dict(a)
                            for a in data.get("annotations", [])}

    def save(self) -> str:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = {
            "format_version": ANN_FORMAT_VERSION,
            "note": ("Annotations created locally because the supplied dataset contains "
                     "only 'ball' and 'collision' boxes and has no table, pocket or "
                     "ball-subclass labels."),
            "pocket_labels": POCKET_LABELS,
            "ball_subclasses": BALL_SUBCLASSES,
            "annotations": [a.to_dict() for a in self.annotations.values()],
        }
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return self.path

    # ------------------------------------------------------------------
    def get_or_create(self, image: str, width: int, height: int) -> ImageAnnotation:
        if image not in self.annotations:
            self.annotations[image] = ImageAnnotation(image, width, height)
        return self.annotations[image]

    def set_table(self, image: str, width: int, height: int, corners) -> ImageAnnotation:
        if len(corners) != 4:
            raise ValueError("Four table corners are required (TL, TR, BR, BL).")
        a = self.get_or_create(image, width, height)
        a.table_corners = [(float(c[0]), float(c[1])) for c in corners]
        xs = [c[0] for c in a.table_corners]
        ys = [c[1] for c in a.table_corners]
        a.playing_area = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        return a

    def set_pocket(self, image: str, width: int, height: int, index: int,
                   center, radius: float) -> PocketAnnotation:
        if not 0 <= index < 6:
            raise ValueError("Pocket index must be 0..5 (P1..P6).")
        if radius <= 0:
            raise ValueError("Pocket radius must be positive.")
        a = self.get_or_create(image, width, height)
        existing = next((p for p in a.pockets if p.index == index), None)
        if existing is None:
            existing = PocketAnnotation(index, POCKET_LABELS[index],
                                        (float(center[0]), float(center[1])), float(radius))
            a.pockets.append(existing)
            a.pockets.sort(key=lambda p: p.index)
        else:
            existing.center = (float(center[0]), float(center[1]))
            existing.radius = float(radius)
        return existing

    def set_ball_subclass(self, image: str, width: int, height: int,
                          box_index: int, subclass: str) -> None:
        if subclass not in BALL_SUBCLASSES:
            raise ValueError(f"Ball subclass must be one of {BALL_SUBCLASSES}.")
        a = self.get_or_create(image, width, height)
        a.ball_subclasses[int(box_index)] = subclass

    def mark_complete(self, image: str) -> bool:
        a = self.annotations.get(image)
        if a is None:
            return False
        a.complete = (a.table_corners is not None and len(a.pockets) == 6)
        return a.complete

    def stats(self) -> dict:
        n = len(self.annotations)
        with_table = sum(1 for a in self.annotations.values() if a.table_corners)
        with_pockets = sum(1 for a in self.annotations.values() if len(a.pockets) == 6)
        with_sub = sum(1 for a in self.annotations.values() if a.ball_subclasses)
        complete = sum(1 for a in self.annotations.values() if a.complete)
        sub_counts: Dict[str, int] = {c: 0 for c in BALL_SUBCLASSES}
        for a in self.annotations.values():
            for v in a.ball_subclasses.values():
                if v in sub_counts:
                    sub_counts[v] += 1
        return {"images_annotated": n, "with_table": with_table,
                "with_six_pockets": with_pockets, "with_ball_subclasses": with_sub,
                "complete": complete, "ball_subclass_counts": sub_counts}

    # ------------------------------------------------------------------
    def export_yolo_table_pockets(self, out_dir: str) -> dict:
        """Export table + pocket annotations in YOLO detection format.

        Classes: 0 = table, 1 = pocket. The table is exported as its bounding box
        (YOLO has no quadrilateral class) and each pocket as its bounding box.
        """
        os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
        count = 0
        for a in self.annotations.values():
            if not a.table_corners and not a.pockets:
                continue
            lines: List[str] = []
            if a.playing_area:
                x, y, w, h = a.playing_area
                lines.append(_yolo_line(0, x, y, w, h, a.width, a.height))
            for p in a.pockets:
                r = p.radius
                lines.append(_yolo_line(1, p.center[0] - r, p.center[1] - r, 2 * r, 2 * r,
                                        a.width, a.height))
            base = os.path.splitext(os.path.basename(a.image))[0]
            with open(os.path.join(out_dir, "labels", base + ".txt"), "w",
                      encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            count += 1
        yaml_path = os.path.join(out_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as fh:
            fh.write(f"path: {os.path.abspath(out_dir).replace(os.sep, '/')}\n"
                     "train: images/train\nval: images/val\n"
                     "nc: 2\nnames:\n  0: table\n  1: pocket\n")
        return {"exported_images": count, "data_yaml": yaml_path}

    def export_ball_subclass_manifest(self, split_dirs: Sequence[str]) -> dict:
        """Build a classification manifest (image, box, subclass) for training a
        cue/solid/stripe/eight classifier on cropped ball patches."""
        rows = []
        for a in self.annotations.values():
            for box_idx, sub in a.ball_subclasses.items():
                rows.append({"image": a.image, "box_index": box_idx, "subclass": sub})
        out = os.path.join(os.path.dirname(self.path), "ball_subclasses.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"subclasses": BALL_SUBCLASSES, "rows": rows}, fh, indent=2)
        return {"rows": len(rows), "manifest": out}


def _yolo_line(cls_id: int, x: float, y: float, w: float, h: float,
               img_w: int, img_h: int) -> str:
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    cl = lambda v: max(0.0, min(1.0, v))
    return f"{cls_id} {cl(cx):.6f} {cl(cy):.6f} {cl(nw):.6f} {cl(nh):.6f}"


def annotate_interactively(image_dir: str, out_path: Optional[str] = None) -> dict:
    """Simple OpenCV annotation UI (requires a display).

    Controls: click 4 table corners, then 6 pocket centres; 'n' next image,
    's' save, 'r' reset this image, 'q' quit. Resizing a pocket is done with
    the mouse wheel while hovering near it.
    """
    import cv2
    store = AnnotationStore(out_path)
    images = [f for f in sorted(os.listdir(image_dir))
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    state = {"corners": [], "pockets": [], "radius": 18.0, "image": None, "idx": 0}

    def redraw():
        img = cv2.imread(os.path.join(image_dir, images[state["idx"]]))
        if img is None:
            return None
        for i, c in enumerate(state["corners"]):
            cv2.circle(img, (int(c[0]), int(c[1])), 5, (0, 255, 255), -1)
            cv2.putText(img, f"C{i + 1}", (int(c[0]) + 6, int(c[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if len(state["corners"]) == 4:
            import numpy as np
            pts = np.int32(state["corners"])
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        for i, c in enumerate(state["pockets"]):
            cv2.circle(img, (int(c[0]), int(c[1])), int(state["radius"]), (255, 0, 255), 2)
            cv2.putText(img, POCKET_LABELS[i], (int(c[0]) - 10, int(c[1]) - int(state["radius"]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        cv2.putText(img, f"{images[state['idx']]}  corners {len(state['corners'])}/4 "
                         f"pockets {len(state['pockets'])}/6", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(state["corners"]) < 4:
                state["corners"].append((float(x), float(y)))
            elif len(state["pockets"]) < 6:
                state["pockets"].append((float(x), float(y)))
        elif event == cv2.EVENT_MOUSEWHEEL:
            state["radius"] = max(4.0, state["radius"] + (2.0 if flags > 0 else -2.0))

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_mouse)
    while True:
        img = redraw()
        if img is None:
            break
        cv2.imshow("annotate", img)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            state["corners"], state["pockets"] = [], []
        if k == ord("s") or k == ord("n"):
            h, w = img.shape[:2]
            name = images[state["idx"]]
            if len(state["corners"]) == 4:
                store.set_table(name, w, h, state["corners"])
            for i, c in enumerate(state["pockets"][:6]):
                store.set_pocket(name, w, h, i, c, state["radius"])
            store.mark_complete(name)
            store.save()
            if k == ord("n"):
                state["idx"] = (state["idx"] + 1) % len(images)
                state["corners"], state["pockets"] = [], []
    cv2.destroyAllWindows()
    return store.stats()
