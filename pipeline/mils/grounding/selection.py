"""Which grounded masks go into MIMIC-ILS.

Not every non-empty mask was released. In the original code these rules lived in the
QA-generation scripts (a mask was copied only if a segmentation question was made for
it); they are collected here so that the pipeline outputs exactly the released masks.
For every grounded finding, `select_masks` sets `excluded` to None (released) or to a
reason string:

  "empty mask"                     the grounding rule produced nothing
  "redundant with <key>"           opacity/consolidation that the report explains as another
                                   grounded finding (sent_idx / inferenced_entity link)
  "location not in lung zones"     report or grounded location cannot be written as lung zones
  "non-definitive effusion"        effusion with certainty != Definitive
  "duplicate of <key>"             same class and same lung zones as an earlier finding
"""

from typing import Dict, List

LEFT_ZONES = ["left upper zone lung", "left mid zone lung", "left lung base"]
RIGHT_ZONES = ["right upper zone lung", "right mid zone lung", "right lung base"]

# Region / location label -> lung zones (labels not listed are not zone-expressible).
ZONES = {
    "right upper zone lung": "right upper zone lung",
    "right mid zone lung": "right mid zone lung",
    "right lung base": "right lung base",
    "right apical zone lung": "right apical zone lung",
    "left upper zone lung": "left upper zone lung",
    "left mid zone lung": "left mid zone lung",
    "left lung base": "left lung base",
    "left apical zone lung": "left apical zone lung",
    "left lung": "left lung",
    "right lung": "right lung",
    "lung lower lobe left": "left lung base",
    "lung upper lobe left": "left upper zone lung",
    "lung lower lobe right": "right lung base",
    "lung middle lobe right": "right mid zone lung",
    "lung upper lobe right": "right upper zone lung",
    "right costophrenic angle": "right lung base",
    "left costophrenic angle": "left lung base",
    "costophrenic angle": "left lung base, right lung base",
    "pulmonary": "left lung, right lung",
    "right pleural": "right lung base",
    "left pleural": "left lung base",
    "pleural": "left lung base, right lung base",
    "right hilar": "right lung",
    "left hilar": "left lung",
    "lingular": "left mid zone lung",
}


def to_zones(labels: List[str]) -> List[str]:
    """Labels -> lung zones, merged to whole lungs where possible.

    Kept list-based like the original (a lung can appear twice, e.g. "left lung" given
    directly and again from its three zones); this matters for the duplicate check.
    """
    out = []
    for loc in labels:
        z = ZONES.get(loc)
        if z is not None:
            out.extend(s.strip() for s in z.split(","))
    out = list(set(out))
    for side in ("left", "right"):
        if f"{side} upper zone lung" in out and f"{side} apical zone lung" in out:
            out.remove(f"{side} apical zone lung")
    for zones, lung in ((LEFT_ZONES, "left lung"), (RIGHT_ZONES, "right lung")):
        if set(zones) <= set(out):
            for z in zones:
                out.remove(z)
            out.append(lung)
    for side in ("right", "left"):
        if f"{side} lung" in out:
            drop = {f"{side} upper zone lung", f"{side} mid zone lung", f"{side} lung base", f"{side} apical zone lung"}
            out = [z for z in out if z not in drop]
    return out


def _redundant_with(g, grounded_keys: List[str], findings: Dict):
    f = findings[g["lesion"]]
    inferred = f["inferenced_entity"].split(", ") if f.get("inferenced_entity") else []
    for other in grounded_keys:
        if other != g["lesion"] and other.split("_", 1)[1] in inferred \
                and findings[other]["sent_idx"] == f.get("inferenced_entity_sent_idx"):
            return other
    return None


def select_masks(grounded: List[Dict], findings: Dict, lesion_free_zones: List[str], cfg: Dict):
    sel = cfg["selection"]
    # Findings that count as "grounded" for the redundancy check. Congestion is not a
    # MIMIC-ILS class but was grounded when the data was made, so an opacity explained
    # as congestion was dropped; keep that behaviour.
    grounded_keys = [g["lesion"] for g in grounded if g["grounding_success"]]
    grounded_keys += [k for k, f in findings.items()
                      if k.split("_", 1)[1] in sel["redundancy_extra_findings"]
                      and f["status"] == "Positive" and f["location_mapping"] is not None]

    seen = {}
    for g in grounded:
        g["excluded"] = None
        if not g["grounding_success"]:
            g["excluded"] = "empty mask"
            continue
        if not sel["enabled"]:
            continue
        cls = g["class"]
        if cls in ("opacity", "consolidation"):
            other = _redundant_with(g, grounded_keys, findings)
            if other is not None:
                g["excluded"] = f"redundant with {other}"
                continue

        # Segmentation items the original QA code would make for this mask, each with a
        # (class, kind, location) key used for de-duplication within the report.
        if cls == "cardiomegaly":
            items = [(cls, "grounding", "heart")]
        else:
            certainty = findings[g["lesion"]]["certainty"]
            has_question = not (cls == "effusion" and certainty != "Definitive")
            grounded_z = to_zones(g["region_names_used"])
            reported = [s.strip() for s in ", ".join(g["location"] or []).split(",")]
            reported_z = to_zones(reported)
            key = ", ".join(sorted(grounded_z))
            items = []
            if grounded_z and reported_z and has_question:
                items.append((cls, "grounding", key))
            free = set(lesion_free_zones) | set(grounded_z)
            for zones, other_zones, kind in ((LEFT_ZONES, RIGHT_ZONES, "left_side_extension"),
                                             (RIGHT_ZONES, LEFT_ZONES, "right_side_extension")):
                if set(zones) <= free and set(zones) & set(grounded_z) \
                        and not set(other_zones) & set(grounded_z) and has_question:
                    items.append((cls, kind, key))
            if not items:
                g["excluded"] = "non-definitive effusion" if not has_question else "location not in lung zones"
                continue

        new = [it for it in items if it not in seen]
        if not new:
            g["excluded"] = f"duplicate of {seen[items[0]]}"
            continue
        for it in items:
            seen.setdefault(it, g["lesion"])
