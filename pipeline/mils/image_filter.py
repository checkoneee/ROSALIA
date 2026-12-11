"""Stage 3: image-level quality control, then pick one usable image per report.

Anatomy QC: the CheXmask contours (on the original image) and the CXAS masks
(on the RadEdit counterfactual) must agree. A disagreement means RadEdit or one
of the segmenters failed, so the difference map cannot be trusted:
  * heart:      |bottom(CheXmask heart) - bottom(CXAS heart)| / H     <= max_heart_bottom_diff
  * right lung: |leftmost x (CheXmask) - leftmost x (CXAS)| / W       <= max_lung_edge_diff
  * left lung:  |rightmost x (CXAS) - rightmost x (CheXmask)| / W     <= max_lung_edge_diff
(CXAS lungs exclude the hemidiaphragm and are reduced to the largest component.)

Optionally, CXReasonBench image labels (inclusion / window / abdominal x-ray /
mask_number) are used to drop more images.

Usage:
    python -m mils.image_filter --config configs/mimic_ils.yaml
Outputs (<work_dir>/03_image_filter/):
    qc_metrics.csv, structured_reports_filtered.json
"""

import json
import multiprocessing as mp
import os
from functools import partial
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .common import base_argparser, chexmask_masks, load_config, load_frontal_metadata


def _largest(mask):
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if n > 1:
        sizes = [(i, np.sum(labels == i)) for i in range(1, n)]
        return labels == max(sizes, key=lambda x: x[1])[0]
    return mask


def _cxas(cxas_dir, name):
    return cv2.imread(os.path.join(cxas_dir, f"{name}.png"), cv2.IMREAD_GRAYSCALE).astype(bool)


def qc_metrics(dicom_id: str, config: Dict) -> Optional[Dict]:
    d = config["dirs"]
    coords = os.path.join(d["chexmask"], f"{dicom_id}.txt")
    cxas_dir = os.path.join(d["cxas"], dicom_id)
    needed = ["left lung", "right lung", "left hemidiaphragm", "right hemidiaphragm", "heart"]
    if not os.path.exists(coords) or not all(os.path.exists(os.path.join(cxas_dir, f"{n}.png")) for n in needed):
        return None
    try:
        cm = chexmask_masks(coords)
        cxas_ll = _largest(_cxas(cxas_dir, "left lung") & ~_cxas(cxas_dir, "left hemidiaphragm"))
        cxas_rl = _largest(_cxas(cxas_dir, "right lung") & ~_cxas(cxas_dir, "right hemidiaphragm"))
        cxas_h = _largest(_cxas(cxas_dir, "heart"))

        w = cm["left_lung"].shape[1]
        cxas_ll_cols, chex_ll_cols = np.any(cxas_ll, axis=0), np.any(cm["left_lung"], axis=0)
        cxas_rl_cols, chex_rl_cols = np.any(cxas_rl, axis=0), np.any(cm["right_lung"], axis=0)
        chex_h_bottom = np.max(np.where(np.any(cm["heart"], axis=1))[0])
        cxas_h_bottom = np.max(np.where(np.any(cxas_h, axis=1))[0])
        return {
            "dicom_id": dicom_id,
            "diff_ll_rightmost": float((np.max(np.where(cxas_ll_cols)[0]) - np.max(np.where(chex_ll_cols)[0])) / w),
            "diff_rl_leftmost": float((np.min(np.where(chex_rl_cols)[0]) - np.min(np.where(cxas_rl_cols)[0])) / w),
            "diff_h_vertical": float((chex_h_bottom - cxas_h_bottom) / w),
            "diff_ll_width": float((cxas_ll_cols.sum() - chex_ll_cols.sum()) / w),
            "diff_rl_width": float((cxas_rl_cols.sum() - chex_rl_cols.sum()) / w),
        }
    except Exception as e:  # empty masks etc.
        print(f"QC failed for {dicom_id}: {e!r}")
        return None


def compute_qc(config: Dict, num_workers: int) -> pd.DataFrame:
    out_csv = os.path.join(config["dirs"]["filter"], "qc_metrics.csv")
    if os.path.exists(out_csv):
        print(f"Using existing {out_csv}")
        return pd.read_csv(out_csv)
    dicom_ids = sorted(load_frontal_metadata(config)["dicom_id"].unique())
    with mp.Pool(num_workers) as pool:
        rows = list(tqdm(pool.imap(partial(qc_metrics, config=config), dicom_ids, chunksize=64),
                         total=len(dicom_ids), desc="QC"))
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(out_csv, index=False)
    return df


def passing_dicom_ids(qc: pd.DataFrame, config: Dict) -> set:
    f = config["image_filter"]
    ok = qc[(qc["diff_h_vertical"] <= f["max_heart_bottom_diff"])
            & (qc["diff_rl_leftmost"].abs() <= f["max_lung_edge_diff"])
            & (qc["diff_ll_rightmost"].abs() <= f["max_lung_edge_diff"])]
    keep = set(ok["dicom_id"])

    bench = config["paths"].get("cxreasonbench_dir")
    if bench:
        # label == 0 marks an unusable image; images missing from a table are kept.
        for name in ("inclusion", "window", "abdomial_xray", "mask_number"):
            t = pd.read_csv(os.path.join(bench, f"{name}.csv"))
            keep -= set(t.loc[t["label"] == 0, "image_file"])
    return keep


def main():
    parser = base_argparser("Image QC + choose one image per report.")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    os.makedirs(config["dirs"]["filter"], exist_ok=True)

    qc = compute_qc(config, args.num_workers or config["image_filter"]["num_workers"])
    keep = passing_dicom_ids(qc, config)
    print(f"{len(keep)} / {len(qc)} images pass QC")

    with open(os.path.join(config["dirs"]["lm"], "structured_reports.json")) as f:
        reports = json.load(f)

    held_out = set()
    if config["paths"].get("ms_cxr_csv"):
        held_out = set(pd.read_csv(config["paths"]["ms_cxr_csv"])["dicom_id"].astype(str))

    filtered = {}
    for section_id, rep in reports.items():
        ids = rep["dicom_id"] if isinstance(rep["dicom_id"], list) else [rep["dicom_id"]]
        usable = [i for i in ids if i in keep]
        # The image is chosen first, then the report is dropped if that image is in MS-CXR
        # (as when MIMIC-ILS was made; another image of the study is not tried).
        if usable and usable[0] not in held_out:
            filtered[section_id] = {**rep, "dicom_id": usable[0]}

    out = os.path.join(config["dirs"]["filter"], "structured_reports_filtered.json")
    with open(out, "w") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)
    print(f"{len(filtered)} / {len(reports)} reports kept -> {out}")


if __name__ == "__main__":
    main()
