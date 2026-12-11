"""Shared helpers: config loading, output layout, sharding, and anatomy masks."""

import argparse
import os
from typing import Dict, List, Sequence

import numpy as np
import yaml
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Config & output layout
# ---------------------------------------------------------------------------

# Every stage writes under `paths.work_dir` with this fixed layout, so stages
# never need to be told where the previous stage put its outputs.
LAYOUT = {
    "sections": "00_sections",              # sectioned reports (csv)
    "lm": "01_structured_reports",          # LLM outputs per sub-step
    "png": "02_vision/png_1024",            # {dicom_id}.png, 1024x1024
    "chexmask": "02_vision/chexmask",       # {dicom_id}.txt landmark coords
    "radedit": "02_vision/radedit",         # {original,edited}_images[_histeq]/{dicom_id}.png
    "cxas": "02_vision/cxas",               # {dicom_id}/{label}.png
    "yolo": "02_vision/yolo",               # {dicom_id}.txt
    "filter": "03_image_filter",            # QC metrics + filtered structured reports
    "grounding": "04_grounding",            # lesion masks + metadata
}


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    work_dir = os.path.abspath(os.path.expanduser(config["paths"]["work_dir"]))
    config["paths"]["work_dir"] = work_dir
    config["dirs"] = {k: os.path.join(work_dir, v) for k, v in LAYOUT.items()}
    return config


def base_argparser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/mimic_ils.yaml", help="Path to the pipeline YAML config.")
    parser.add_argument("--shard-id", type=int, default=0, help="Index of this shard (0-based).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards (e.g. number of GPUs).")
    return parser


def shard(items: Sequence, shard_id: int, num_shards: int) -> List:
    """Deterministically split a sorted item list into `num_shards` contiguous chunks."""
    items = sorted(items)
    if num_shards <= 1:
        return list(items)
    if not 0 <= shard_id < num_shards:
        raise ValueError(f"shard_id must be in [0, {num_shards}), got {shard_id}")
    per_shard = len(items) // num_shards
    start = shard_id * per_shard
    end = len(items) if shard_id == num_shards - 1 else start + per_shard
    return list(items[start:end])


def load_frontal_metadata(config: Dict):
    """MIMIC-CXR metadata restricted to frontal (PA/AP) views."""
    import pandas as pd

    meta = pd.read_csv(config["paths"]["mimic_cxr_metadata_csv"])
    return meta[meta["ViewPosition"].isin(config["data"]["view_positions"])]


# ---------------------------------------------------------------------------
# Anatomy masks
# ---------------------------------------------------------------------------

# CheXmask/HybridGNet landmark layout: 44 right-lung points, 50 left-lung points,
# then the heart contour.
_RL, _LL = 44, 94


def chexmask_masks(coords_file: str, target_size=(512, 512), original_size=(1024, 1024)) -> Dict[str, np.ndarray]:
    """Rasterise CheXmask landmark polygons into binary (uint8 0/1) masks."""
    coords = []
    with open(coords_file, "r") as f:
        for line in f.read().strip().split("\n"):
            if not line.strip():
                continue
            try:
                x, y = map(int, line.strip().split())
            except ValueError:
                continue
            coords.append((int(x * target_size[0] / original_size[0]),
                           int(y * target_size[1] / original_size[1])))

    polygons = {"right_lung": coords[:_RL], "left_lung": coords[_RL:_LL], "heart": coords[_LL:]}

    def rasterise(*polys):
        canvas = Image.new("L", target_size, 0)
        draw = ImageDraw.Draw(canvas)
        for p in polys:
            draw.polygon(p, fill=255)
        return (np.array(canvas) > 127).astype(np.uint8)

    masks = {name: rasterise(poly) for name, poly in polygons.items()}
    masks["all"] = rasterise(*polygons.values())  # lungs + heart
    return masks


def load_mask(path: str, shape) -> np.ndarray:
    """Load a mask PNG resized to `shape` (uint8, values as stored: 0/255 for CXAS)."""
    return np.array(Image.open(path).resize(tuple(shape))).astype(np.uint8)


def center_x(mask: np.ndarray) -> int:
    """x coordinate halfway between the left- and right-most pixels of `mask`."""
    xs = np.where(mask)[1]
    return int(np.min(xs) + np.max(xs)) // 2


def largest_component(mask: np.ndarray) -> np.ndarray:
    import cv2

    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if num_labels < 2:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (np.argmax(sizes) + 1)
