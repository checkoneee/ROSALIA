"""Keep only YOLO boxes that agree with the report location and the RadEdit difference map."""

from typing import Dict, List

import numpy as np
from scipy.ndimage import label


def box_mask(box_xywh, shape) -> np.ndarray:
    """Binary mask of a YOLO box given as normalised (cx, cy, w, h)."""
    x, y, w, h = box_xywh
    height, width = shape
    xp, yp, wp, hp = int(x * width), int(y * height), int(w * width), int(h * height)
    x1, x2 = max(0, xp - wp // 2), min(width, xp + wp // 2)
    y1, y2 = max(0, yp - hp // 2), min(height, yp + hp // 2)
    m = np.zeros(shape, dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def load_yolo_boxes(txt_path: str, min_conf: float, excluded_classes) -> Dict[str, List]:
    """Parse a YOLOv5 `--save-txt --save-conf` file: `cls cx cy w h conf` per line."""
    boxes = {"classes": [], "confidences": [], "boxes_xywh": []}
    try:
        with open(txt_path) as f:
            lines = f.read().strip().split("\n")
    except FileNotFoundError:
        return boxes
    excluded = {float(c) for c in excluded_classes}
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 6:
            continue
        cls, cx, cy, w, h, conf = map(float, parts)
        if conf >= min_conf and cls not in excluded:
            boxes["classes"].append(cls)
            boxes["confidences"].append(conf)
            boxes["boxes_xywh"].append([cx, cy, w, h])
    return boxes


def filter_boxes(finding_key: str, region_mask, region_names, region_parts, diff_mask, sample: Dict, cfg: Dict):
    """Select YOLO boxes supporting this finding.

    A box (class-agnostic) is kept if
      * confidence >= yolo_conf (yolo_conf_edema for edema),
      * >= bbox_region_overlap of the box lies inside the report-derived region,
      * >= bbox_diff_coverage of the box is covered by the thresholded diff map,
      * it covers >= bbox_{right,left}_lung_coverage of the right or left lung.

    Returns (kept_boxes, box_stats, region_mask_touching_kept_boxes, region_names_used).
    """
    cm = sample["chexmask"]
    right_area, left_area = np.sum(cm["right_lung"]), np.sum(cm["left_lung"])
    diff_mask = np.logical_and(diff_mask, ~cm["heart"].astype(bool))
    conf_thr = cfg["yolo_conf_edema"] if "edema" in finding_key else cfg["yolo_conf"]

    kept = {"classes": [], "confidences": [], "boxes_xywh": []}
    stats = {"covered_bbox_ratio": [], "covered_right_lung_ratio": [], "covered_left_lung_ratio": []}
    names_used = []

    yolo = sample["yolo"]
    for cls, conf, xywh in zip(yolo["classes"], yolo["confidences"], yolo["boxes_xywh"]):
        if conf < conf_thr:
            continue
        bm = box_mask(xywh, region_mask.shape)
        area = np.sum(bm)
        region_ratio = np.sum(bm & region_mask.astype(bool)) / area if area > 0 else 0
        diff_ratio = np.sum(bm & diff_mask) / area if area > 0 else 0
        right_ratio = np.sum(bm & cm["right_lung"].astype(bool)) / right_area if right_area > 0 else 0
        left_ratio = np.sum(bm & cm["left_lung"].astype(bool)) / left_area if left_area > 0 else 0

        if not (region_ratio >= cfg["bbox_region_overlap"]
                and diff_ratio >= cfg["bbox_diff_coverage"]
                and (right_ratio >= cfg["bbox_right_lung_coverage"] or left_ratio >= cfg["bbox_left_lung_coverage"])):
            continue

        kept["classes"].append(cls)
        kept["confidences"].append(conf)
        kept["boxes_xywh"].append(xywh)
        stats["covered_bbox_ratio"].append(diff_ratio)
        stats["covered_right_lung_ratio"].append(right_ratio)
        stats["covered_left_lung_ratio"].append(left_ratio)

        # Record which named regions this box actually touches (used as the
        # finding's resolved location in the released metadata).
        for name, part in zip(region_names, region_parts):
            if part is None:
                continue
            side = "left_lung" if "left" in name else "right_lung" if "right" in name else "all"
            part = part & cm[side].astype(bool)
            hit = bm & part
            if not hit.any():
                continue
            if name in ("pulmonary", "pleural"):
                suffix = " lung" if name == "pulmonary" else " lung base"
                if (hit & cm["left_lung"].astype(bool)).any():
                    names_used.append("left" + suffix)
                if (hit & cm["right_lung"].astype(bool)).any():
                    names_used.append("right" + suffix)
            else:
                names_used.append(name)

    # Region components that touch at least one kept box: intensity growing is
    # only allowed inside these.
    labeled, n = label(region_mask)
    touched = np.zeros_like(region_mask, dtype=bool)
    box_masks = [box_mask(b, region_mask.shape) for b in kept["boxes_xywh"]]
    for i in range(1, n + 1):
        comp = labeled == i
        if any(np.any(comp & bm) for bm in box_masks):
            touched |= comp

    return kept, stats, touched, names_used


def components_touching_boxes(mask, boxes_xywh) -> np.ndarray:
    """Connected components of `mask` that intersect any of the boxes."""
    import cv2

    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    union = np.zeros(mask.shape, dtype=bool)
    for b in boxes_xywh:
        union |= box_mask(b, mask.shape)
    out = np.zeros(mask.shape, dtype=bool)
    for i in range(1, n):
        comp = np.where(labels == i, mask, 0)
        if np.logical_and(comp, union).sum() > 0:
            out = np.logical_or(out, comp)
    return out
