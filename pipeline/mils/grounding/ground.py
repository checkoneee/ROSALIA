"""Stage 4: generate a lesion mask for every positive finding of every report.

For one image the inputs are
  * RadEdit original / "healthy" counterfactual (histogram-equalised, 512x512),
  * CheXmask lung + heart contours,
  * CXAS anatomy masks (computed on the counterfactual),
  * YOLO (VinDr) lesion boxes,
  * the structured report (finding -> location labels) from stage 1.

Per finding:
  1. region   = union of anatomical regions named by the report (regions.py)
  2. diff     = histeq(original) - histeq(counterfactual), positive part, lungs only
  3. boxes    = YOLO boxes consistent with region and diff (bbox_filter.py)
  4. mask     = finding-specific rule (see `_rule_*` below)
Then per report: selection.py decides which masks are released (and why the others are not).

Usage (from the pipeline/ directory):
    python -m mils.grounding.ground --config configs/mimic_ils.yaml [--shard-id K --num-shards N]
"""

import json
import multiprocessing as mp
import os
from functools import partial
from typing import Dict, Optional

import numpy as np
from PIL import Image
from skimage.morphology import dilation, erosion
from tqdm import tqdm

from ..common import base_argparser, chexmask_masks, load_config, load_mask, shard
from .bbox_filter import components_touching_boxes, filter_boxes, load_yolo_boxes
from .regions import adjust_location_mapping, build_region_mask, lesion_free_zones
from .selection import select_masks


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_sample(dicom_id: str, config: Dict) -> Dict:
    d = config["dirs"]
    g = config["grounding"]

    def img(sub):
        return np.array(Image.open(os.path.join(d["radedit"], sub, f"{dicom_id}.png")))

    original_histeq = img("original_images_histeq")
    edited_histeq = img("edited_images_histeq")
    cm = chexmask_masks(os.path.join(d["chexmask"], f"{dicom_id}.txt"))

    # Pixels that got darker when RadEdit "healed" the image = candidate lesion.
    diff = original_histeq[:, :, 0].astype(float) / 255.0 - edited_histeq[:, :, 0].astype(float) / 255.0
    diff = np.where(diff > 0, diff, 0) * cm["all"] * (1 - cm["heart"])

    return {
        "dicom_id": dicom_id,
        "shape": original_histeq.shape[:2],
        "original_histeq": original_histeq,
        "diff": diff,
        "chexmask": cm,
        "cxas_dir": os.path.join(d["cxas"], dicom_id),
        "yolo": load_yolo_boxes(os.path.join(d["yolo"], f"{dicom_id}.txt"),
                                g["yolo_load_conf"], g["yolo_excluded_classes"]),
    }


# ---------------------------------------------------------------------------
# Mask operations
# ---------------------------------------------------------------------------

def threshold_diff(sample: Dict, threshold: float, cfg: Dict) -> np.ndarray:
    mask = sample["diff"] >= threshold
    if cfg["denoise"]:
        mask = erosion(mask, footprint=np.ones((5, 5)), mode="reflect")
        mask = dilation(mask, footprint=np.ones((10, 10)), mode="reflect")
    return mask


def grow_by_intensity(mask, allowed, sample: Dict, cfg: Dict) -> np.ndarray:
    """Add pixels whose (histeq) intensity is similar to the current lesion.

    Window = [mean - lower_sigma*std, mean + upper_sigma*std] of the non-zero
    original-image pixels inside `mask`; growth is restricted to `allowed`
    (region components touched by a kept box) and to lungs+heart.
    """
    image = sample["original_histeq"]
    pixels = image[mask]
    pixels = pixels[pixels > 0]
    if len(pixels) == 0:
        return mask
    mean, std = np.mean(pixels), np.std(pixels)
    lo, hi = mean - cfg["grow_lower_sigma"] * std, mean + cfg["grow_upper_sigma"] * std
    similar = ((image >= lo) & (image <= hi)).astype(bool)[..., 0]
    similar = erosion(similar, footprint=np.ones((10, 10)), mode="reflect")
    similar = dilation(similar, footprint=np.ones((3, 3)))
    mask = np.logical_or(mask, np.logical_and(similar, allowed.astype(bool)))
    return np.logical_and(mask, sample["chexmask"]["all"].astype(bool))


def keep_main_cluster(mask, seed) -> np.ndarray:
    """Keep the largest component, components adjacent to it, and anything in `seed`."""
    import cv2

    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 1:
        return mask
    sizes = [(i, np.sum(labels == i)) for i in range(1, n)]
    largest = labels == max(sizes, key=lambda x: x[1])[0]
    near_largest = dilation(largest, footprint=np.ones((5, 5)), mode="reflect")
    out = np.zeros_like(mask)
    for i in range(1, n):
        comp = labels == i
        if np.any(comp & near_largest) or np.any(comp & seed):
            out = np.logical_or(out, comp)
    return out


def _log(ctx, name, mask):
    """Record an intermediate mask when ground_report() was given a `debug` dict."""
    if ctx.get("steps") is not None:
        ctx["steps"][name] = np.array(mask, dtype=bool)
    return mask


def _zone(sample, name):
    return load_mask(os.path.join(sample["cxas_dir"], f"{name}.png"), sample["shape"]).astype(bool)


def _no_heart(mask, sample):
    return np.logical_and(mask, ~sample["chexmask"]["heart"].astype(bool))


# ---------------------------------------------------------------------------
# Finding-specific rules
# ---------------------------------------------------------------------------

def _rule_edema(ctx):
    sample, cfg = ctx["sample"], ctx["cfg"]
    mask = _log(ctx, "diff (edema threshold)", _no_heart(threshold_diff(sample, cfg["diff_threshold_edema"], cfg), sample))
    mask = _log(ctx, "components touching boxes", components_touching_boxes(mask, ctx["boxes"]["boxes_xywh"]))
    seed = mask.copy()
    mask = _log(ctx, "intensity growing", grow_by_intensity(mask, ctx["touched_region"], sample, cfg))
    if cfg["keep_main_cluster"]:
        mask = _log(ctx, "main cluster", keep_main_cluster(mask, seed))
    return mask


def _rule_effusion(ctx):
    """Effusion: fill each affected hemithorax below the top of the detected fluid."""
    sample, cfg, names, used = ctx["sample"], ctx["cfg"], ctx["region_names"], ctx["names_used"]
    cm = sample["chexmask"]
    mask = _log(ctx, "components touching boxes", components_touching_boxes(ctx["diff_mask"], ctx["boxes"]["boxes_xywh"]))
    mask = _no_heart(np.logical_and(mask, ctx["region"]), sample)
    mask = _log(ctx, "intensity growing", grow_by_intensity(mask, ctx["touched_region"], sample, cfg))

    left = np.any(np.logical_and(cm["left_lung"], mask))
    right = np.any(np.logical_and(cm["right_lung"], mask))
    ys, xs = np.where(mask)
    if ys.size == 0:
        return mask

    for side, present, x_edge in (("right", right, int(np.min(xs))), ("left", left, int(np.max(xs)))):
        if not present:
            continue
        top_y = np.min(ys[xs == x_edge])   # top of the mask at its outermost column
        lung = cm[f"{side}_lung"].copy()
        ly, lx = np.where(lung > 0)
        lung[ly[ly > top_y], lx[ly > top_y]] = 1
        lung[ly[ly <= top_y], lx[ly <= top_y]] = 0
        mask = np.logical_or(mask, lung)
    mask = _log(ctx, "hemithorax fill", _no_heart(mask, sample))

    # Respect the vertical extent given by the report.
    for side in ("left", "right"):
        upper = f"{side} upper zone lung" in names or f"{side} apical zone lung" in names
        if not upper:
            mask = np.logical_and(mask, ~_zone(sample, f"{side} upper zone lung"))
            if f"{side} lung" in used:
                used.append(f"{side} lung base")
                used.remove(f"{side} lung")
        if upper and f"{side} lung base" not in names:
            mask = np.logical_and(mask, ~_zone(sample, f"{side} lung base"))
            if f"{side} lung" in used:
                if f"{side} upper zone lung" in names:
                    used.append(f"{side} upper zone lung")
                if f"{side} apical zone lung" in names:
                    used.append(f"{side} apical zone lung")
                used.remove(f"{side} lung")
    return _log(ctx, "vertical extent from report", mask)


def _rule_cardiomegaly(ctx):
    return ctx["sample"]["chexmask"]["heart"].astype(bool)


def _rule_enlargement(ctx):
    """'enlargement' only counts as a heart finding if the report puts it at the heart."""
    if "heart" not in ctx["all_labels"]:
        return np.zeros(ctx["sample"]["shape"], dtype=bool)
    return ctx["sample"]["chexmask"]["heart"].astype(bool)


def _rule_default(ctx):
    """Opacity / consolidation / atelectasis / pneumonia."""
    sample, cfg, names = ctx["sample"], ctx["cfg"], ctx["region_names"]
    mask = _log(ctx, "components touching boxes", components_touching_boxes(ctx["diff_mask"], ctx["boxes"]["boxes_xywh"]))
    seed = mask.copy()
    if not ctx["location_is_heart"]:
        mask = _no_heart(mask, sample)
    mask = _log(ctx, "intensity growing", grow_by_intensity(mask, ctx["touched_region"], sample, cfg))

    # Respect the vertical extent given by the report.
    # NB: the released data checked "lung base" only here (a typo made the
    # costophrenic-angle variant of this condition a no-op); kept as released.
    for side in ("left", "right"):
        upper = f"{side} upper zone lung" in names or f"{side} apical zone lung" in names
        base = f"{side} lung base" in names
        if base and not upper:
            mask = np.logical_and(mask, ~_zone(sample, f"{side} upper zone lung"))
    for side in ("left", "right"):
        upper = f"{side} upper zone lung" in names or f"{side} apical zone lung" in names
        if upper and f"{side} lung base" not in names:
            mask = np.logical_and(mask, ~_zone(sample, f"{side} lung base"))
    _log(ctx, "vertical extent from report", mask)

    if cfg["keep_main_cluster"]:
        mask = _log(ctx, "main cluster", keep_main_cluster(mask, seed))
    return mask


def pick_rule(finding_key: str):
    # Order matters: e.g. "pulmonary edema" must hit edema, "pleural effusion" effusion.
    for keyword, rule in (("edema", _rule_edema), ("effusion", _rule_effusion),
                          ("cardiomegaly", _rule_cardiomegaly),
                          ("enlargement", _rule_enlargement)):
        if keyword in finding_key:
            return rule
    return _rule_default


# ---------------------------------------------------------------------------
# Per-report grounding
# ---------------------------------------------------------------------------

def ground_report(section_id: str, report: Dict, config: Dict, mask_dir: str,
                  debug: Optional[Dict] = None) -> Optional[Dict]:
    """Ground every positive finding of one report.

    Pass an empty dict as `debug` to get the intermediate arrays back, for inspection:
    debug["sample"] and debug["lesions"][key] with the region,
    thresholded difference map, kept boxes, rule name, per-step masks and final mask.
    """
    findings = report.get("lm_phase_results")
    if findings is None:
        return None
    cfg = config["grounding"]
    classes = cfg["finding_classes"]
    sample = load_sample(report["dicom_id"], config)

    regions = {}
    all_regions = np.zeros(sample["shape"], dtype=bool)
    for key, finding in findings.items():
        # Only definite positives; the LLM occasionally writes e.g. "Tentative" into status.
        if finding["status"] != "Positive" or finding["location_mapping"] is None:
            continue
        mapping = adjust_location_mapping(finding["location_mapping"], key)
        region, names, not_visible, parts = build_region_mask(mapping, sample)
        name = key.split("_", 1)[1]
        if name not in classes:
            if region is not None:
                all_regions |= region.astype(bool)
            continue
        if not_visible or region is None:
            continue
        region = np.logical_and(region, sample["chexmask"]["all"])
        all_regions |= region
        regions[key] = (region, names, parts)

    out = {
        "section_id": section_id,
        "dicom_id": report["dicom_id"],
        "report": report.get("report"),
        "grounded_lesions": [],
        "lesion_free_zones": lesion_free_zones(all_regions, sample),
    }

    masks = {}
    for key, (region, names, parts) in regions.items():
        mapping = findings[key]["location_mapping"]
        diff_mask = threshold_diff(sample, cfg["diff_threshold"], cfg)
        boxes, stats, touched, used = filter_boxes(key, region, names, parts, diff_mask, sample, cfg)
        used = list(set(used))
        ctx = {
            "sample": sample, "cfg": cfg, "region": region, "region_names": names,
            "diff_mask": diff_mask, "boxes": boxes, "touched_region": touched, "names_used": used,
            "all_labels": {lbl for m in mapping.values() for lbl in m["step2_mapping"]},
            "location_is_heart": any(m["step1_mapping"] == "heart" for m in mapping.values()),
            "steps": {} if debug is not None else None,
        }
        rule = pick_rule(key)
        mask = rule(ctx)
        masks[key] = mask
        if debug is not None:
            debug.setdefault("lesions", {})[key] = {
                "region": region, "diff_mask": diff_mask, "boxes": boxes, "touched_region": touched,
                "rule": rule.__name__, "steps": ctx["steps"], "mask": mask}
        out["grounded_lesions"].append({
            "lesion": key,
            "class": classes[key.split("_", 1)[1]],
            "sent_idx": findings[key]["sent_idx"],
            "location": findings[key].get("location"),
            "grounding_success": bool(mask.sum() > 0),
            "excluded": None,
            "lesion_mask_path": None,
            "yolo_bbox": boxes,
            "yolo_bbox_info": stats,
            "region_names": names,
            "region_names_used": sorted(set(used)),
        })

    select_masks(out["grounded_lesions"], findings, out["lesion_free_zones"], cfg)
    if debug is not None:
        debug["sample"], debug["all_regions"] = sample, all_regions

    for g in out["grounded_lesions"]:
        if g["excluded"] is None:
            path = os.path.join(mask_dir, section_id, f"{g['lesion']}.png")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            Image.fromarray((masks[g["lesion"]] * 255).astype(np.uint8)).save(path)
            g["lesion_mask_path"] = os.path.relpath(path, config["dirs"]["grounding"])
    return out


def _worker(item, config, mask_dir):
    section_id, report = item
    try:
        return ground_report(section_id, report, config, mask_dir)
    except Exception as e:  # keep the run going; failures are listed at the end
        return {"section_id": section_id, "error": repr(e)}


def main():
    parser = base_argparser("Generate lesion masks from structured reports + vision-model outputs.")
    parser.add_argument("--input", default=None,
                        help="Structured-report JSON (default: <work_dir>/03_image_filter/structured_reports_filtered.json)")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)

    in_path = args.input or os.path.join(config["dirs"]["filter"], "structured_reports_filtered.json")
    with open(in_path) as f:
        reports = json.load(f)

    out_dir = config["dirs"]["grounding"]
    mask_dir = os.path.join(out_dir, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"results_shard{args.shard_id}-of-{args.num_shards}.jsonl")

    done = set()
    if os.path.exists(out_path):  # resume
        with open(out_path) as f:
            done = {json.loads(line)["section_id"] for line in f if line.strip()}

    section_ids = [s for s in shard(list(reports), args.shard_id, args.num_shards) if s not in done]
    print(f"{len(section_ids)} reports to ground ({len(done)} already done) -> {out_path}")

    num_workers = args.num_workers or config["grounding"]["num_workers"]
    func = partial(_worker, config=config, mask_dir=mask_dir)
    items = ((s, reports[s]) for s in section_ids)
    errors = 0
    with mp.Pool(num_workers, maxtasksperchild=50) as pool, open(out_path, "a") as fout:
        for res in tqdm(pool.imap_unordered(func, items, chunksize=4), total=len(section_ids)):
            if res is None:
                continue
            errors += "error" in res
            fout.write(json.dumps(res) + "\n")
    print(f"Done. {errors} reports failed (see 'error' entries in {out_path}).")


if __name__ == "__main__":
    main()
