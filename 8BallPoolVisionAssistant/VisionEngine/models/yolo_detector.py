"""YOLO-compatible object detection wrapper.

Loads a trained YOLO model (ultralytics) when one is available and exposes a
simple `detect(frame)` API returning balls/table/pockets. The application works
without any model installed: the classical detector in
VisionEngine.detection.ball_detector is used instead, and the UI reports which
backend is active.

Requirements honoured here:
  * no internet access is required at inference time,
  * CPU and CUDA inference are both supported, and missing GPU support degrades
    gracefully to CPU,
  * a model-loading failure produces a clear message, never a crash.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ModelStatus:
    loaded: bool = False
    path: Optional[str] = None
    backend: str = "classical"       # "yolo" | "classical"
    device: str = "cpu"
    class_names: List[str] = field(default_factory=list)
    error: str = ""
    hint: str = ""

    def to_dict(self) -> dict:
        return {"loaded": self.loaded, "path": self.path, "backend": self.backend,
                "device": self.device, "class_names": self.class_names,
                "error": self.error, "hint": self.hint}


def find_default_model(models_dir: Optional[str] = None) -> Optional[str]:
    """Look for a trained model in the conventional locations."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if models_dir:
        candidates.append(models_dir)
    candidates += [
        os.path.join(here, "weights"),
        os.path.join(os.path.dirname(here), "weights"),
        os.path.join(os.path.dirname(os.path.dirname(here)), "Dataset", "runs"),
    ]
    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".pt") and "best" in f.lower():
                    return os.path.join(root, f)
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".pt"):
                    return os.path.join(root, f)
    return None


class YoloDetector:
    """Wraps an ultralytics YOLO model for ball/table/pocket detection."""

    def __init__(self, model_path: Optional[str] = None, device: str = "auto",
                 confidence: float = 0.35):
        self.confidence = confidence
        self.model = None
        self.status = ModelStatus()
        self.requested_device = device
        self._load(model_path)

    # ------------------------------------------------------------------
    def _load(self, model_path: Optional[str]) -> None:
        path = model_path or find_default_model()
        if path is None:
            self.status = ModelStatus(
                loaded=False, backend="classical",
                error="No trained YOLO model was found.",
                hint=("Train one with scripts/train_model.ps1, or place a .pt file in "
                      "VisionEngine/models/weights/. The classical OpenCV detector is "
                      "being used instead."))
            return
        if not os.path.isfile(path):
            self.status = ModelStatus(
                loaded=False, path=path, backend="classical",
                error=f"Model file not found: {path}",
                hint="Check the path in Dataset and Model settings, or train a model first.")
            return
        try:
            from ultralytics import YOLO   # type: ignore
        except ImportError:
            self.status = ModelStatus(
                loaded=False, path=path, backend="classical",
                error="The 'ultralytics' package is not installed.",
                hint="pip install ultralytics  (or run scripts/install_dependencies.ps1)")
            return
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
        except Exception:
            cuda = False
        if self.requested_device == "auto":
            device = "cuda" if cuda else "cpu"
        elif self.requested_device == "cuda" and not cuda:
            # graceful degradation: never fail just because a GPU is missing
            device = "cpu"
        else:
            device = self.requested_device
        try:
            self.model = YOLO(path)
            names = self.model.names
            class_names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
            self.status = ModelStatus(loaded=True, path=path, backend="yolo",
                                      device=device, class_names=class_names)
        except Exception as exc:
            self.status = ModelStatus(
                loaded=False, path=path, backend="classical",
                error=f"Failed to load the YOLO model: {exc}",
                hint=("The file may be corrupt or trained with an incompatible "
                      "ultralytics version. Retrain it with scripts/train_model.ps1."))

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.model is not None and self.status.loaded

    def detect(self, frame) -> dict:
        """Run inference. Returns {"balls": [...], "table": ..., "pockets": [...]}."""
        if not self.available or frame is None:
            return {"balls": [], "table": None, "pockets": []}
        try:
            results = self.model.predict(source=frame, conf=self.confidence,
                                         device=self.status.device, verbose=False)
        except Exception as exc:
            self.status.error = f"Inference failed: {exc}"
            return {"balls": [], "table": None, "pockets": []}
        out = {"balls": [], "table": None, "pockets": []}
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            names = r.names if hasattr(r, "names") else self.status.class_names
            for b in boxes:
                xyxy = b.xyxy[0].tolist()
                conf = float(b.conf[0]) if b.conf is not None else 0.0
                cid = int(b.cls[0]) if b.cls is not None else 0
                label = names.get(cid, str(cid)) if isinstance(names, dict) else (
                    names[cid] if cid < len(names) else str(cid))
                x0, y0, x1, y1 = [float(v) for v in xyxy]
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                rad = max(x1 - x0, y1 - y0) / 2.0
                lname = str(label).lower()
                if lname == "ball":
                    out["balls"].append({"center": [cx, cy], "radius": rad,
                                         "bbox": [x0, y0, x1 - x0, y1 - y0],
                                         "confidence": conf})
                elif lname in ("cue", "solid", "stripe", "eight", "8"):
                    out["balls"].append({"center": [cx, cy], "radius": rad,
                                         "bbox": [x0, y0, x1 - x0, y1 - y0],
                                         "confidence": conf, "label": lname})
                elif lname == "pocket":
                    out["pockets"].append({"center": [cx, cy], "radius": rad,
                                           "confidence": conf})
                elif lname == "table":
                    out["table"] = {"corners": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                    "confidence": conf}
        return out
