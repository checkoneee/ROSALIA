"""Map LLM-extracted location labels to an anatomical region mask.

The structured report gives, per finding, a dict
    {original_location_phrase: {"step1_mapping": <coarse category>,
                                "step2_mapping": [<CXAS-style labels>]}}
This module turns that into a binary region mask using the CXAS anatomy masks
(computed on the RadEdit "healthy" image) and the CheXmask lung/heart contours.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import label
from skimage.morphology import erosion

from ..common import center_x, largest_component, load_mask

UNKNOWN = "unknown"  # sentinel: label could not be resolved to a mask file


def _cxas(sample: Dict, name: str) -> np.ndarray:
    return load_mask(os.path.join(sample["cxas_dir"], f"{name}.png"), sample["shape"])


def _cxas_or_unknown(sample: Dict, name: str):
    """Load a raw CXAS label; return UNKNOWN if there is no such label file."""
    try:
        mask = Image.open(os.path.join(sample["cxas_dir"], f"{name}.png")).resize(tuple(sample["shape"]))
        return np.array(mask).astype(np.uint8)
    except (FileNotFoundError, OSError):
        print(f"Unknown CXAS label: {name}")
        return UNKNOWN


def _sternum_center_x(sample: Dict) -> int:
    return center_x(largest_component(_cxas(sample, "sternum")))


def _lung_midlines(sample: Dict) -> Tuple[int, int]:
    return center_x(sample["chexmask"]["right_lung"]), center_x(sample["chexmask"]["left_lung"])


# ---------------------------------------------------------------------------
# Lung sub-regions that do not exist as CXAS labels
# ---------------------------------------------------------------------------

def costophrenic_angle(name: str, sample: Dict) -> np.ndarray:
    """Lateral half of the lung base."""
    right_mid, left_mid = _lung_midlines(sample)
    right = _cxas(sample, "right lung base")
    left = _cxas(sample, "left lung base")
    right[:, right_mid + 1:] = 0
    left[:, :left_mid] = 0
    if name == "right costophrenic angle":
        return right
    if name == "left costophrenic angle":
        return left
    return np.logical_or(right, left).astype(np.uint8)


def cardiophrenic_angle(name: str, sample: Dict) -> np.ndarray:
    """Medial half of the lung base."""
    right_mid, left_mid = _lung_midlines(sample)
    right = _cxas(sample, "right lung base")
    left = _cxas(sample, "left lung base")
    right[:, :right_mid] = 0
    left[:, left_mid + 1:] = 0
    if name == "right cardiophrenic angle":
        return right
    if name == "left cardiophrenic angle":
        return left
    return np.logical_or(right, left).astype(np.uint8)


def _hilar_one_side(pa_mask, lung_mask, location: str, lung_mid: int, side: str) -> Optional[np.ndarray]:
    """Horizontal band of the lung at the height of the pulmonary artery.

    supra-/infra-/juxta-hilar select the upper/lower/middle third of that band.
    """
    labeled, n = label(np.logical_and(pa_mask, lung_mask))
    if n == 0:
        return None
    labels, counts = np.unique(labeled[labeled > 0], return_counts=True)
    if labels.size == 0:
        return None
    ys = np.where(labeled == labels[np.argmax(counts)])[0]
    if ys.size == 0:
        return None
    top, bottom = np.min(ys), np.max(ys)
    height = bottom - top
    y13, y23 = top + height // 3, top + (2 * height) // 3

    if "supra" in location:
        start, end = top, y13
    elif "infra" in location:
        start, end = y23, bottom
    elif "juxta" in location:
        start, end = y13, y23
    else:  # peri-hilar / hilar
        start, end = top, bottom

    band = np.zeros_like(lung_mask, dtype=np.uint8)
    band[start:end + 1, :] = lung_mask[start:end + 1, :]
    if side == "right":
        band[:, :lung_mid] = 0
    elif side == "left":
        band[:, lung_mid + 1:] = 0
    return band


def hilar(name: str, location: str, sample: Dict) -> Optional[np.ndarray]:
    right_mid, left_mid = _lung_midlines(sample)
    pa = _cxas(sample, "pulmonary artery")
    masks = []
    if name in ("right hilar", "hilar"):
        m = _hilar_one_side(pa, _cxas(sample, "right lung"), location, right_mid, "right")
        if name == "right hilar":
            return m
        if m is not None:
            masks.append(m)
    if name in ("left hilar", "hilar"):
        m = _hilar_one_side(pa, _cxas(sample, "left lung"), location, left_mid, "left")
        if name == "left hilar":
            return m
        if m is not None:
            masks.append(m)
    return np.logical_or.reduce(masks).astype(np.uint8) if masks else None


def pleural(name: str, sample: Dict) -> np.ndarray:
    """Pleural findings (e.g. effusion) are looked for in the lung base."""
    if name == "right pleural":
        return _cxas(sample, "right lung base")
    if name == "left pleural":
        return _cxas(sample, "left lung base")
    return np.logical_or(_cxas(sample, "right lung base"), _cxas(sample, "left lung base")).astype(np.uint8)


def special_lung_region(name: str, location: str, sample: Dict) -> Optional[np.ndarray]:
    if name in ("right costophrenic angle", "left costophrenic angle", "costophrenic angle"):
        return costophrenic_angle(name, sample)
    if name in ("right cardiophrenic angle", "left cardiophrenic angle", "cardiophrenic angle"):
        return cardiophrenic_angle(name, sample)
    if name in ("right hilar", "left hilar", "hilar"):
        return hilar(name, location, sample)
    if name in ("right pleural", "left pleural", "pleural"):
        return pleural(name, sample)
    if name == "lingular":
        return np.logical_or(_cxas(sample, "left mid zone lung"), _cxas(sample, "left lung base")).astype(np.uint8)
    if name == "pulmonary":
        return np.logical_or(_cxas(sample, "right lung"), _cxas(sample, "left lung")).astype(np.uint8)
    if name == "bronchial":
        return None
    print(f"Unknown special region: {name}")
    return None


SPECIAL_LUNG_REGIONS = {
    "right costophrenic angle", "left costophrenic angle", "costophrenic angle",
    "lingular", "right hilar", "left hilar", "hilar", "pulmonary", "bronchial",
    "right cardiophrenic angle", "left cardiophrenic angle", "cardiophrenic angle",
    "right pleural", "left pleural", "pleural",
}


# ---------------------------------------------------------------------------
# medial / lateral / peripheral refinement inside a lung region
# ---------------------------------------------------------------------------

def _peripheral(mask, right_lung, left_lung, side: str):
    """Keep the outer rim of the lung (width ~ half the right lung width)."""
    pts = np.where(right_lung > 0)
    if len(pts[0]) > 0:
        min_y, max_y = np.min(pts[0]), np.max(pts[0])
        w13 = np.sum(right_lung[min_y + (max_y - min_y) // 3] > 0)
        w23 = np.sum(right_lung[min_y + 2 * (max_y - min_y) // 3] > 0)
        erosion_size = int(((w13 + w23) / 2) / 2)
    else:
        erosion_size = 50

    eroded = erosion(np.maximum(right_lung, left_lung), footprint=np.ones((erosion_size, erosion_size)), mode="reflect")
    right_core = largest_component(np.logical_and(eroded, right_lung))
    left_core = largest_component(np.logical_and(eroded, left_lung))

    def cut(lung, core, is_right):
        lung_y = np.where(lung > 0)[0]
        core_pts = np.where(core > 0)
        top_edge, bottom_edge = np.min(lung_y), np.max(lung_y)
        ys, xs = np.where(core)
        if len(xs) == 0:
            return lung
        top_idx = np.lexsort((xs, ys))[0] if is_right else np.lexsort((-xs, ys))[0]
        bottom_idx = np.lexsort((xs, -ys))[0]
        top = (xs[top_idx], ys[top_idx])
        bottom = (xs[bottom_idx], ys[bottom_idx])
        if is_right:
            for y in range(top_edge, top[1] + 1):
                lung[y, top[0] + 1:] = 0
            for y in range(top[1] + 1, bottom[1]):
                lung[y, np.min(core_pts[1][core_pts[0] == y]):] = 0
            for y in range(bottom[1], bottom_edge + 1):
                lung[y, bottom[0] + 1:] = 0
        else:
            for y in range(top_edge, top[1] + 1):
                lung[y, :top[0]] = 0
            for y in range(top[1] + 1, bottom[1]):
                lung[y, :np.max(core_pts[1][core_pts[0] == y]) + 1] = 0
            for y in range(bottom[1], bottom_edge + 1):
                lung[y, :bottom[0]] = 0
        return lung

    if side == "right":
        return np.logical_and(mask, cut(right_lung.copy(), right_core, True))
    if side == "left":
        return np.logical_and(mask, cut(left_lung.copy(), left_core, False))
    return np.logical_and(mask, np.logical_or(cut(right_lung.copy(), right_core, True),
                                              cut(left_lung.copy(), left_core, False)))


def refine_by_location(mask, step1_mapping: str, name: str, location: str, sample: Dict):
    """Apply medial / lateral / peripheral qualifiers to a lung region mask."""
    if step1_mapping != "lung":
        return mask
    right_mid, left_mid = _lung_midlines(sample)
    if "medial" in location:
        if "right" in name:
            mask[:, :right_mid] = 0
        else:
            mask[:, left_mid + 1:] = 0
    elif "lateral" in location and "bilateral" not in location:
        if "right" in name:
            mask[:, right_mid + 1:] = 0
        else:
            mask[:, :left_mid] = 0
    elif "peripheral" in location:
        side = "right" if "right" in name else "left" if "left" in name else "both"
        mask = _peripheral(mask, sample["chexmask"]["right_lung"], sample["chexmask"]["left_lung"], side)
    return mask


# ---------------------------------------------------------------------------
# Non-lung categories
# ---------------------------------------------------------------------------

def heart_region(name: str, sample: Dict):
    heart = sample["chexmask"]["heart"]
    if name == "heart":
        return heart
    if "cardiac" in name:
        if name == "left cardiac":
            m = heart.copy()
            m[:, :_sternum_center_x(sample) + 1] = 0
            return m
        if name == "right cardiac":
            m = heart.copy()
            m[:, _sternum_center_x(sample):] = 0
            return m
        return None  # e.g. retrocardiac: not delineable on a frontal view
    if name == "mitral annulus":
        return None
    if name == "cardiomediastinum":
        return _cxas(sample, "cardiomediastinum")
    print(f"Unknown heart region: {name}")
    return UNKNOWN


def _paramediastinal(sample: Dict, side: str):
    mediastinum = _cxas(sample, "cardiomediastinum")
    lung = sample["chexmask"][f"{side}_lung"].copy()
    mid = center_x(lung)
    if side == "left":
        lung[:, mid:] = 0
    else:
        lung[:, :mid + 1] = 0
    return np.logical_and(lung, np.logical_not(mediastinum)).astype(np.uint8)


def mediastinum_region(name: str, location: str, sample: Dict):
    if name == "cardiomediastinum":
        m = _cxas(sample, "cardiomediastinum")
        if "left" in location:
            m[:, :_sternum_center_x(sample) + 1] = 0
        elif "right" in location:
            m[:, _sternum_center_x(sample):] = 0
        return m
    if name == "upper mediastinum":
        return np.logical_or(_cxas(sample, "upper mediastinum"), _cxas(sample, "aortic arch")).astype(np.uint8)
    if "paramediastinal" in name:
        if "left" in location:
            return _paramediastinal(sample, "left")
        if "right" in location:
            return _paramediastinal(sample, "right")
        return np.logical_or(_paramediastinal(sample, "left"), _paramediastinal(sample, "right")).astype(np.uint8)
    return _cxas_or_unknown(sample, name)


def vessel_region(name: str, location: str, sample: Dict):
    if "pulmonary" in name:
        pa = _cxas(sample, "pulmonary artery")
        if "main" in location or "central" in location:
            xs = np.where(largest_component(_cxas(sample, "sternum")))[1]
            pa[:, int(np.min(xs)):int(np.max(xs)) + 1] = 0
        return pa
    if name == "thoracic aorta":
        return np.logical_and(_cxas(sample, "descending aorta"),
                              np.logical_not(_cxas(sample, "diaphragm"))).astype(np.uint8)
    return _cxas_or_unknown(sample, name)


def trachea_region(name: str, location: str, sample: Dict):
    if name == "cervical trachea" or "thoracic trachea" in name:
        trachea = _cxas(sample, "trachea")
        spine = largest_component(np.logical_or(_cxas(sample, "cervical spine"), _cxas(sample, "vertebrae T1")))
        max_y = int(np.max(np.where(spine)[0]))
        if "cervical" in name:
            trachea[max_y + 1:, :] = 0
        else:
            trachea[:max_y + 1, :] = 0
        return trachea
    if name == "distal trachea":
        trachea = largest_component(_cxas(sample, "trachea"))
        ys = np.where(trachea)[0]
        trachea[:int(np.min(ys) + np.max(ys)) // 2 + 1, :] = 0
        return trachea
    if name == "airway":
        return None
    return _cxas_or_unknown(sample, name)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

# Coarse labels from the LLM that expand to one or more concrete region names.
LABEL_ALIASES = {
    "lung lower lobe left": "left lung base",
    "lung upper lobe left": "left upper zone lung",
    "lung lower lobe right": "right lung base",
    "lung middle lobe right": "right mid zone lung",
    "lung upper lobe right": "right upper zone lung",
    "pulmonary": "left lung, right lung",
    "right pleural": "right lung base",
    "left pleural": "left lung base",
    "pleural": "left lung base, right lung base",
    "lingular": "left mid zone lung",
    "hilar": "right hilar, left hilar",
    "costophrenic angle": "right costophrenic angle, left costophrenic angle",
    "cardiophrenic angle": "right cardiophrenic angle, left cardiophrenic angle",
}


def adjust_location_mapping(location_mapping: Dict, finding_key: str) -> Dict:
    """Finding-specific overrides applied before region lookup.

    * pleural effusion: a 'right/left lung' location means the pleural space
      (looked for in the lung base); with no location both sides are used.
    """
    finding = finding_key.lower()

    adjusted = {}
    for loc, mapping in location_mapping.items():
        labels = []
        for lbl in mapping["step2_mapping"]:
            if "pleural effusion" in finding and lbl in ("right lung", "left lung"):
                labels.append(lbl.replace("lung", "pleural"))
            else:
                labels.append(lbl)
        if not labels and "pleural effusion" in finding:
            labels = ["right pleural", "left pleural"]
        adjusted[loc] = {**mapping, "step2_mapping": labels}
    return adjusted


def build_region_mask(location_mapping: Dict, sample: Dict):
    """Union of all regions named by a finding's location mapping.

    Returns (mask or None, region_names, not_visible, per_region_masks).
    `not_visible` is True if any location cannot be seen on a frontal image
    (e.g. "lateral view location", retrocardiac); such findings are skipped.
    The heart (CheXmask) is always removed from the final mask.
    """
    union = None
    names: List[str] = []
    parts: List[np.ndarray] = []
    not_visible = False

    def add(m, name):
        nonlocal union
        union = m if union is None else np.maximum(union, m)
        parts.append(m)
        names.append(name)

    for location, mapping in location_mapping.items():
        step1 = mapping["step1_mapping"]
        expanded = []
        for lbl in mapping["step2_mapping"]:
            expanded.extend(LABEL_ALIASES[lbl].split(", ") if lbl in LABEL_ALIASES else [lbl])

        for name in expanded:
            if name == "lateral view location":
                not_visible = True
                continue

            if name in SPECIAL_LUNG_REGIONS:
                m = special_lung_region(name, location, sample)
                if m is not None:
                    add(refine_by_location(m, step1, name, location, sample), name)
                continue

            if step1 == "heart":
                m = heart_region(name, sample)
            elif step1 == "mediastinum":
                m = mediastinum_region(name, location, sample)
            elif step1 == "vessels":
                m = vessel_region(name, location, sample)
            elif step1 == "trachea":
                m = trachea_region(name, location, sample)
            else:
                try:
                    m = Image.open(os.path.join(sample["cxas_dir"], f"{name}.png")).resize(tuple(sample["shape"]))
                    m = refine_by_location(np.array(m), step1, name, location, sample).astype(np.uint8)
                except Exception:
                    print(f"Unknown CXAS label: {name}")
                    m = UNKNOWN

            if m is None:
                not_visible = True
            elif isinstance(m, str) and m == UNKNOWN:
                continue
            else:
                add(m, name)

    if union is not None:
        union = np.logical_and(union.astype(bool), ~sample["chexmask"]["heart"].astype(bool)).astype(np.uint8)
    return union, names, not_visible, parts


LUNG_ZONES = [
    "left lung base", "right lung base", "left upper zone lung", "right upper zone lung",
    "left apical zone lung", "right apical zone lung", "left mid zone lung", "right mid zone lung",
]


def lesion_free_zones(all_region_mask: np.ndarray, sample: Dict) -> List[str]:
    """Lung zones that no (positive) finding in the report points to."""
    lungs = np.logical_or(sample["chexmask"]["left_lung"], sample["chexmask"]["right_lung"])
    free = []
    for zone in LUNG_ZONES:
        zone_mask = np.logical_and(_cxas(sample, zone), lungs)
        if not np.any(np.logical_and(all_region_mask, zone_mask)):
            free.append(zone)
    return free
