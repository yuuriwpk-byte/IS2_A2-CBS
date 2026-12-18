"""Flexible coral mask providers (PNG mask, full image, bbox, or existing YOLO26s detector)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YOLO_WEIGHTS = _WORKSPACE_ROOT / "models" / "detector" / "forms7_yolo26s_best.pt"


@dataclass
class MaskItem:
    name: str
    mask: np.ndarray  # H x W bool
    meta: dict


def load_binary_mask(mask_path: Path, expected_hw: Tuple[int, int]) -> np.ndarray:
    """Load a binary mask PNG/image and resize nearest if needed."""
    pil = Image.open(mask_path).convert("L")
    if pil.size != (expected_hw[1], expected_hw[0]):
        pil = pil.resize((expected_hw[1], expected_hw[0]), resample=Image.Resampling.NEAREST)
    arr = np.asarray(pil, dtype=np.uint8)
    return arr > 127


def bbox_to_mask(hw: Tuple[int, int], bbox_xyxy: Tuple[int, int, int, int]) -> np.ndarray:
    h, w = hw
    x1, y1, x2, y2 = bbox_xyxy
    x1, x2 = max(0, min(w, int(x1))), max(0, min(w, int(x2)))
    y1, y2 = max(0, min(h, int(y1))), max(0, min(h, int(y2)))
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


class YOLOMaskProvider:
    """Lazy wrapper around the workspace YOLO26s detector to generate bounding-box masks."""

    def __init__(self, weights_path: Path = DEFAULT_YOLO_WEIGHTS, conf: float = 0.25) -> None:
        if not weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {weights_path}")
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.conf = float(conf)

    def predict_masks(
        self,
        image_rgb: np.ndarray,
        mode: str = "union",
    ) -> List[MaskItem]:
        """Return either a single union mask or one mask per detected coral box."""
        h, w, _ = image_rgb.shape
        # Ultralytics accepts PIL RGB directly
        preds = self.model.predict(Image.fromarray(image_rgb), conf=self.conf, verbose=False)
        boxes = preds[0].boxes if preds else None
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        names = preds[0].names

        if mode == "union":
            combined = np.zeros((h, w), dtype=bool)
            for b in xyxy:
                combined |= bbox_to_mask((h, w), tuple(map(int, np.rint(b))))
            return [
                MaskItem(
                    name="yolo_union",
                    mask=combined,
                    meta={"detections": len(xyxy), "mode": "union"},
                )
            ]

        items: List[MaskItem] = []
        for idx, (b, c, cid) in enumerate(zip(xyxy, confs, cls_ids)):
            coords = tuple(map(int, np.rint(b)))
            items.append(
                MaskItem(
                    name=f"det{idx:02d}_{names.get(int(cid), str(cid))}",
                    mask=bbox_to_mask((h, w), coords),
                    meta={
                        "bbox_xyxy": list(coords),
                        "confidence": round(float(c), 4),
                        "class_name": str(names.get(int(cid), str(cid))),
                    },
                )
            )
        return items


def parse_bbox_str(text: str) -> Tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must have 4 comma-separated integers: x1,y1,x2,y2")
    return parts[0], parts[1], parts[2], parts[3]
