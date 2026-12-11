"""Stage 2a: MIMIC-CXR frontal DICOMs -> 8-bit 1024x1024 PNGs.

MONOCHROME1 images are inverted, intensities min-max scaled to [0, 255], and
the image is resized to 1024x1024 (aspect ratio not preserved).

Usage:
    python -m mils.vision.dicom_to_png --config configs/mimic_ils.yaml [--shard-id K --num-shards N]
"""

import multiprocessing as mp
import os
from functools import partial

import cv2
import numpy as np
import pydicom
from tqdm import tqdm

from ..common import base_argparser, load_config, load_frontal_metadata, shard


def convert(row, dicom_root: str, out_dir: str, size: int):
    subject_id, study_id, dicom_id = row
    out_path = os.path.join(out_dir, f"{dicom_id}.png")
    if os.path.exists(out_path):
        return dicom_id, "skipped"
    src = os.path.join(dicom_root, f"p{str(subject_id)[:2]}", f"p{subject_id}", f"s{study_id}", f"{dicom_id}.dcm")
    try:
        dcm = pydicom.dcmread(src)
        img = dcm.pixel_array.astype(float)
        if getattr(dcm, "PhotometricInterpretation", None) == "MONOCHROME1":
            img = np.max(img) - img
        img = img - np.min(img)
        if np.max(img) == 0:
            return dicom_id, "error: constant image"
        img = (img / np.max(img) * 255).astype(np.uint8)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(out_path, img)
        return dicom_id, "ok"
    except Exception as e:
        return dicom_id, f"error: {e!r}"


def main():
    parser = base_argparser("Convert MIMIC-CXR frontal DICOMs to PNG.")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["vision"]["png"]
    out_dir = config["dirs"]["png"]
    os.makedirs(out_dir, exist_ok=True)

    meta = load_frontal_metadata(config)
    rows = list(meta[["subject_id", "study_id", "dicom_id"]].itertuples(index=False, name=None))
    rows = shard(rows, args.shard_id, args.num_shards)

    func = partial(convert, dicom_root=config["paths"]["mimic_cxr_dicom_root"], out_dir=out_dir, size=cfg["size"])
    with mp.Pool(args.num_workers or cfg["num_workers"]) as pool:
        results = list(tqdm(pool.imap_unordered(func, rows, chunksize=16), total=len(rows), desc="DICOM->PNG"))

    errors = [(d, s) for d, s in results if s.startswith("error")]
    if errors:
        log = os.path.join(out_dir, f"errors_shard{args.shard_id}.txt")
        with open(log, "w") as f:
            f.writelines(f"{d}\t{s}\n" for d, s in errors)
        print(f"{len(errors)} errors, see {log}")
    print(f"Done: {len(results) - len(errors)} images.")


if __name__ == "__main__":
    main()
