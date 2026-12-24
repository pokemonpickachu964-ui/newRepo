"""Train the YOLO ball detector on the supplied dataset.

Steps performed (all local, no cloud services):
  1. inspect the supplied Roboflow CSV splits and report what they contain,
  2. check for train/valid/test leakage (shared source videos),
  3. convert to YOLO format, either keeping the supplied splits or creating a
     leakage-safe split grouped by source video,
  4. train with ultralytics YOLO,
  5. export the best weights into VisionEngine/models/weights/.

Note the dataset's actual labels are only `ball` and `collision`; there are no
pocket, table or cue/solid/stripe/eight labels. Ball sub-classes are produced at
inference time by the appearance classifier in
VisionEngine/detection/ball_detector.py, and missing table/pocket annotations can
be created with Dataset/annotate_pockets.py.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_ROOT)
import _bootstrap  # noqa: F401

from Dataset.prepare_dataset import (
    inspect_dataset, convert_split_to_yolo, resplit_by_video, write_data_yaml,
    CLASS_NAMES)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the 8 Ball Pool ball detector")
    ap.add_argument("--dataset-root", default=os.path.dirname(APP_ROOT),
                    help="Directory containing train/, valid/, test/ (default: repo root)")
    ap.add_argument("--out", default=os.path.join(APP_ROOT, "Dataset", "yolo"),
                    help="Output directory for the converted dataset")
    ap.add_argument("--resplit", choices=("supplied", "by-video"), default="by-video",
                    help="Use the supplied splits, or rebuild a leakage-safe split "
                         "grouped by source video (recommended)")
    ap.add_argument("--model", default="yolov8n.pt", help="Base YOLO checkpoint")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | 0")
    ap.add_argument("--dry-run", action="store_true",
                    help="Inspect and report only - write nothing and do not train")
    ap.add_argument("--convert-only", action="store_true",
                    help="Inspect and write the YOLO dataset, but do not train")
    args = ap.parse_args()

    print("=" * 78)
    print("1. Inspecting the supplied dataset")
    print("=" * 78)
    info = inspect_dataset(args.dataset_root)
    print(json.dumps({"totals": info["totals"], "classes_present": info["classes_present"],
                      "has_pocket_annotations": info["has_pocket_annotations"],
                      "has_table_annotations": info["has_table_annotations"],
                      "has_ball_subclasses": info["has_ball_subclasses"]}, indent=2))
    leak = info["leakage"]
    print("\nLeakage check: leaky =", leak["leaky"])
    for w in leak["warnings"]:
        print("  !", w)

    if args.dry_run:
        print("\n" + "=" * 78)
        print(f"2. Dry run - planned conversion ({args.resplit})")
        print("=" * 78)
        planned = os.path.join(args.out, "data.yaml")
        print("Would write a YOLO dataset to:", args.out)
        print("Would write:", planned)
        if args.resplit == "by-video":
            print("Split strategy: group every frame by its source video so no video "
                  "appears in more than one split.")
        else:
            print("Split strategy: keep the supplied train/valid/test folders. "
                  "WARNING: these share source videos, so reported metrics will be "
                  "optimistic.")
        print("Classes:", CLASS_NAMES)
        print("\n--dry-run requested; nothing was written and no training was started.")
        return 0

    print("\n" + "=" * 78)
    print(f"2. Converting annotations to YOLO format ({args.resplit})")
    print("=" * 78)
    os.makedirs(args.out, exist_ok=True)
    if args.resplit == "by-video":
        rep = resplit_by_video(args.dataset_root, args.out, classes=CLASS_NAMES)
        print(json.dumps({k: v for k, v in rep.items() if k != "warning"}, indent=2))
        print("  !", rep["warning"])
        data_yaml = rep["data_yaml"]
    else:
        for split_src, split_dst in (("train", "train"), ("valid", "val"), ("test", "test")):
            src = os.path.join(args.dataset_root, split_src)
            if not os.path.isdir(src):
                print(f"  (missing split: {src})")
                continue
            r = convert_split_to_yolo(src,
                                      os.path.join(args.out, "images", split_dst),
                                      os.path.join(args.out, "labels", split_dst))
            print(f"  {split_src}: {r.images} images, {r.boxes} boxes, "
                  f"classes={r.class_counts}, invalid={r.invalid_boxes}, "
                  f"missing_files={len(r.missing_files)}")
        data_yaml = write_data_yaml(args.out, CLASS_NAMES)
        print("  ! The supplied split LEAKS source videos between train/valid/test; "
              "reported metrics will be optimistic. Re-run with --resplit by-video "
              "for an honest evaluation.")

    print("\ndata.yaml:", data_yaml)
    if args.convert_only:
        print("\n--convert-only requested; the YOLO dataset is ready and no training was started.")
        print("Train later with:  python scripts/train_model.py --dataset-root <root> --out " + args.out)
        return 0

    print("\n" + "=" * 78)
    print("3. Training")
    print("=" * 78)
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: the 'ultralytics' package is not installed.")
        print("Install it with:  pip install ultralytics")
        print("The classical OpenCV detector is used by the app when no model exists.")
        return 2

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    print(f"device: {device}")

    model = YOLO(args.model)
    results = model.train(data=data_yaml, epochs=args.epochs, imgsz=args.imgsz,
                          batch=args.batch, device=device,
                          project=os.path.join(APP_ROOT, "Dataset", "runs"),
                          name="ball_detector", exist_ok=True)

    best = os.path.join(str(results.save_dir), "weights", "best.pt")
    weights_dir = os.path.join(APP_ROOT, "VisionEngine", "models", "weights")
    os.makedirs(weights_dir, exist_ok=True)
    if os.path.isfile(best):
        dst = os.path.join(weights_dir, "ball_detector_best.pt")
        shutil.copy2(best, dst)
        print("\nBest weights copied to:", dst)
        print("The vision service will load this model automatically.")
    else:
        print("\nWARNING: best.pt was not produced; training may have failed.")
        return 1

    metrics = getattr(results, "results_dict", None)
    if metrics:
        print("\nTraining metrics (on the validation split):")
        print(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2))
        print("\nNOTE: these are validation metrics on frames from the same three "
              "source videos. They do not guarantee accuracy on your own screen "
              "recordings - use the Validation page to measure that.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
