"""Stage 0: split MIMIC-CXR free-text reports into sections.

One row per study that has at least one frontal (PA/AP) image. For each of
impression / findings / last_paragraph / comparison the *last* section with
that name is kept (None if absent).

Usage:
    python -m mils.sectioning.run --config configs/mimic_ils.yaml
Output:
    <work_dir>/00_sections/sections.csv  (study, impression, findings, last_paragraph, comparison)
"""

import csv
import multiprocessing as mp
import os
from functools import partial

from tqdm import tqdm

from ..common import base_argparser, load_config, load_frontal_metadata
from .section_parser import custom_mimic_cxr_rules, section_text

SECTIONS = ("impression", "findings", "last_paragraph", "comparison")


def _last_index(lst, item):
    return len(lst) - lst[::-1].index(item) - 1


def section_study(row, reports_root, custom_section_names, custom_indices):
    subject_id, study_id = row
    study = f"s{study_id}"
    path = os.path.join(reports_root, f"p{str(subject_id)[:2]}", f"p{subject_id}", f"{study}.txt")
    if not os.path.exists(path):
        return None
    # Reports that need hand-written sectioning rules were not used for MIMIC-ILS.
    if study in custom_indices or study in custom_section_names:
        return None
    with open(path) as f:
        sections, names, _ = section_text(f.read())
    return [study] + [sections[_last_index(names, sn)].strip() if sn in names else None for sn in SECTIONS]


def main():
    parser = base_argparser("Section MIMIC-CXR reports.")
    args = parser.parse_args()
    config = load_config(args.config)
    out_dir = config["dirs"]["sections"]
    os.makedirs(out_dir, exist_ok=True)

    meta = load_frontal_metadata(config)
    studies = sorted(set(meta[["subject_id", "study_id"]].itertuples(index=False, name=None)))
    custom_section_names, custom_indices = custom_mimic_cxr_rules()

    func = partial(section_study, reports_root=config["paths"]["mimic_cxr_reports_root"],
                   custom_section_names=custom_section_names, custom_indices=custom_indices)
    with mp.Pool(config["sectioning"]["num_workers"]) as pool:
        rows = [r for r in tqdm(pool.imap(func, studies, chunksize=256), total=len(studies)) if r is not None]

    out = os.path.join(out_dir, "sections.csv")
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(["study", *SECTIONS])
        w.writerows(rows)
    print(f"{len(rows)} studies -> {out}")


if __name__ == "__main__":
    main()
