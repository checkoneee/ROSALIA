"""Stage 1: turn each report section into a structured list of findings with
anatomical locations, using local LLMs (vLLM).

Sub-steps (each writes <work_dir>/01_structured_reports/<step>/):
  report_preprocessing  number the sentences of the first available section
                        (findings > impression > last_paragraph)          [Mistral-Small-3.1]
  info_extraction       per finding: [name, sent_idx, status, certainty,
                        location, modifier, inferred_entity, inferred_sent_idx] [Mistral-Small-3.1]
  loc_split             split each location phrase into atomic locations     [MedGemma]
  loc_map_1             (location, finding) -> coarse category (lung, heart, ...) [MedGemma]
  loc_map_2             (location, finding) -> CXAS-style region labels        [MedGemma]
  final                 assemble <work_dir>/01_structured_reports/structured_reports.json

Usage:
    python -m mils.structuring.run --config configs/mimic_ils.yaml [--steps loc_split loc_map_1]
    python -m mils.structuring.run --config ... --messages-only   # build prompts without running the LLM
"""

import ast
import gc
import json
import os
import re
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from ..common import base_argparser, load_config, load_frontal_metadata
from . import prompts

STEPS = ["report_preprocessing", "info_extraction", "loc_split", "loc_map_1", "loc_map_2", "final"]
NUM_FIELDS = 8
FIELDS = ["name", "sent_idx", "status", "certainty", "location", "modifier",
          "inferenced_entity", "inferenced_entity_sent_idx"]

SYSTEM = {
    "report_preprocessing": prompts.create_sys_msg_report_preprocessing,
    "info_extraction": prompts.create_sys_msg_ent_rcg,
    "loc_split": prompts.create_sys_msg_loc,
    "loc_map_1": prompts.create_sys_msg_cxas_step1,
}
FEW_SHOT = {
    "report_preprocessing": prompts.create_few_shot_examples_for_report_preprocessing,
    "info_extraction": prompts.create_few_shot_examples_for_cot_info_extraction_new,
    "loc_split": prompts.create_few_shot_examples_for_loc_split,
    "loc_map_1": prompts.create_few_shot_examples_for_loc_map_1,
}


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------

def build_chat(step: str, query: str, category: Optional[str] = None) -> List[Dict]:
    if step == "loc_map_2":
        system, shots = prompts.create_sys_msg_cxas_step2(category), prompts.create_few_shot_examples_for_loc_map_2(category)
    else:
        system, shots = SYSTEM[step](), FEW_SHOT[step]()
    chat = [{"role": "system", "content": system}]
    for ex in shots:
        chat += [{"role": "user", "content": ex["user"]}, {"role": "assistant", "content": ex["assistant"]}]
    chat.append({"role": "user", "content": query})
    return chat


def entity_query(location: str, entity: str) -> str:
    return f"{location} (entity: {entity})"


def messages_report_preprocessing(config) -> Dict[str, List[Dict]]:
    df = pd.read_csv(os.path.join(config["dirs"]["sections"], "sections.csv"))
    messages = {}
    for _, row in df.iterrows():
        for section in ("findings", "impression", "last_paragraph"):
            text = row[section]
            if str(text) != "nan":
                text = str(text).replace("\n", " ").replace("\r", " ").strip()
                messages[f"{row['study']}_{section}"] = build_chat("report_preprocessing", text)
                break
    return messages


def messages_info_extraction(config) -> Dict[str, List[Dict]]:
    pre = _read_json(config, "report_preprocessing", "parsed.json")
    return {k: build_chat("info_extraction", v["raw_response"]) for k, v in pre.items()}


def messages_loc_split(config) -> Dict[str, List[Dict]]:
    entities = _entities(config)
    locations = entities["Original_Location"].dropna().unique()
    return {loc: build_chat("loc_split", loc) for loc in locations}


def messages_loc_map_1(config) -> Dict[str, List[Dict]]:
    entities = _entities(config)
    messages = {}
    for row in _read_jsonl(config, "loc_split"):
        parsed = parse_location_split(row["raw_response"])
        if parsed is None:
            continue
        names = entities.loc[entities["Original_Location"] == row["user_query"], "Entity"].unique()
        for name in names:
            for loc in parsed[1]:
                messages[f"{loc}_{name}"] = build_chat("loc_map_1", entity_query(loc, name))
    # Findings without any location: the category is inferred from the finding alone.
    for name in entities.loc[entities["Original_Location"].isna(), "Entity"].unique():
        messages[f"none_{name}"] = build_chat("loc_map_1", entity_query("no specific location information", name))
    return messages


def messages_loc_map_2(config) -> Dict[str, List[Dict]]:
    messages = {}
    for row in _read_jsonl(config, "loc_map_1"):
        category = row["raw_response"]
        if category == "none":
            continue
        messages[row["key"]] = build_chat("loc_map_2", row["user_query"], category=category)
    return messages


BUILDERS = {
    "report_preprocessing": messages_report_preprocessing,
    "info_extraction": messages_info_extraction,
    "loc_split": messages_loc_split,
    "loc_map_1": messages_loc_map_1,
    "loc_map_2": messages_loc_map_2,
}


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_numbered_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"\(\d+\)\s*", text.strip())[1:] if s.strip()]


def parse_info_extraction(text: str):
    """Returns (entities, findings) or None. Findings are lists in FIELDS order."""
    ent = re.search(r"Entities:\s*(\[.*?\])", text, re.DOTALL)
    res = re.search(r"Extraction Results:\s*(\[.*?\])", text, re.DOTALL)
    if not (ent and res):
        return None
    try:
        return ast.literal_eval(ent.group(1)), ast.literal_eval(res.group(1))
    except Exception:
        return None


def parse_location_split(text: str):
    """'[2, (left lung, right base)]' -> [2, ('left lung', 'right base')]"""
    m = re.search(r"\[(\d+),\s*\((.*)\)\]", text.strip())
    if not m:
        return None
    count = int(m.group(1))
    if count == 0:
        return [0, ()]
    return [count, tuple(item.strip() for item in m.group(2).strip().split(","))]


def postprocess(config, step: str):
    rows = _read_jsonl(config, step)
    if step == "report_preprocessing":
        parsed = {r["key"]: {"sentences": parse_numbered_sentences(r["raw_response"]),
                             "raw_response": r["raw_response"].strip()} for r in rows}
        _write_json(config, step, "parsed.json", parsed)

    elif step == "info_extraction":
        records, entity_rows = [], []
        for r in rows:
            out = parse_info_extraction(r["raw_response"].strip())
            rec = {"image_id": r["key"], "report": r["user_query"], "entities": None,
                   "parsed_response": None, "parsing_success": out is not None}
            if out is not None:
                rec["entities"], rec["parsed_response"] = out
                # NB: all findings (incl. negated ones) get their location mapped.
                for item in out[1] or []:
                    entity_rows.append({"ImageID": r["key"], "Entity": item[0],
                                        "Original_Location": item[4] if len(item) > 4 and item[4] else None})
            records.append(rec)
        _write_json(config, step, "parsed.json", records)
        pd.DataFrame(entity_rows, columns=["ImageID", "Entity", "Original_Location"]).to_csv(
            os.path.join(config["dirs"]["lm"], step, "entities.csv"), index=False)


# ---------------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------------

def _split_labels(text: str) -> List[str]:
    return [lbl.strip() for lbl in text.replace("\n", ",").split(",") if lbl.strip()]


def map_location(location: str, name: str, loc_split: Dict, loc_map_1: Dict, loc_map_2: Dict):
    """Location phrase of one finding -> (labels, {atomic_location: {step1_mapping, step2_mapping}})."""
    if location not in loc_split:
        if location != "none":
            return [], {}
        q = entity_query("no specific location information", name)
        if q not in loc_map_2:
            # No category could be inferred: search the whole lung.
            return [], {"none": {"step1_mapping": "lung", "step2_mapping": ["pulmonary"]}}
        labels = _split_labels(loc_map_2[q])
        return labels, {"none": {"step1_mapping": loc_map_1[q], "step2_mapping": labels}}

    parsed = parse_location_split(loc_split[location])
    all_labels, mapping = [], {}
    for loc in (parsed[1] if parsed else ()):
        q = entity_query(loc, name)
        if loc == "none" or q not in loc_map_2 or loc_map_2[q] == "none":
            continue
        labels = _split_labels(loc_map_2[q])
        all_labels += labels
        mapping[loc] = {"step1_mapping": loc_map_1[q], "step2_mapping": labels}
    return all_labels, mapping


def assemble(config):
    records = _read_json(config, "info_extraction", "parsed.json")
    # user_query -> raw_response lookups (first occurrence wins, as in pandas .values[0])
    def lookup(step, by):
        table = {}
        for r in _read_jsonl(config, step):
            table.setdefault(r[by], r["raw_response"])
        return table
    loc_split, loc_map_1, loc_map_2 = lookup("loc_split", "key"), lookup("loc_map_1", "user_query"), lookup("loc_map_2", "user_query")

    meta = load_frontal_metadata(config)
    dicoms_by_study = meta.groupby("study_id")["dicom_id"].apply(lambda s: list(s.unique())).to_dict()

    out = {}
    for rec in tqdm(records, desc="assemble"):
        key = rec["image_id"]
        study_id = int(key.split("_")[0][1:])
        entry = {"dicom_id": dicoms_by_study.get(study_id, []), "report": rec["report"],
                 "lm_phase_results": {}, "is_valid": "Normal"}
        if rec["parsed_response"] is None:
            # Mostly normal reports, for which the model answers just "None".
            entry["is_valid"] = "No parsed response"
            out[key] = entry
            continue

        findings = {}
        for idx, item in enumerate(rec["parsed_response"]):
            if not isinstance(item, list):
                item, entry["is_valid"] = [None] * NUM_FIELDS, "no information extracted"
            elif len(item) < NUM_FIELDS:
                item, entry["is_valid"] = item + [None] * (NUM_FIELDS - len(item)), "less information extracted"
            elif len(item) > NUM_FIELDS:
                item, entry["is_valid"] = item[:NUM_FIELDS], "more information extracted"
            f = dict(zip(FIELDS, item))
            labels, mapping = map_location(f["location"] if f["location"] is not None else "none",
                                           f["name"], loc_split, loc_map_1, loc_map_2)
            findings[f"{idx}_{f['name']}"] = {
                "sent_idx": f["sent_idx"], "status": f["status"], "certainty": f["certainty"],
                "location": labels, "modifier": f["modifier"],
                "inferenced_entity": f["inferenced_entity"],
                "inferenced_entity_sent_idx": f["inferenced_entity_sent_idx"],
                "location_mapping": mapping,
            }
        entry["lm_phase_results"] = findings
        out[key] = entry

    path = os.path.join(config["dirs"]["lm"], "structured_reports.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"{len(out)} structured reports -> {path}")


# ---------------------------------------------------------------------------
# I/O + LLM
# ---------------------------------------------------------------------------

def _step_dir(config, step):
    d = os.path.join(config["dirs"]["lm"], step)
    os.makedirs(d, exist_ok=True)
    return d


def _read_json(config, step, name):
    with open(os.path.join(config["dirs"]["lm"], step, name)) as f:
        return json.load(f)


def _write_json(config, step, name, obj):
    with open(os.path.join(_step_dir(config, step), name), "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _read_jsonl(config, step):
    with open(os.path.join(config["dirs"]["lm"], step, "responses.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def _entities(config) -> pd.DataFrame:
    return pd.read_csv(os.path.join(config["dirs"]["lm"], "info_extraction", "entities.csv"))


class LLMRunner:
    """Keeps one vLLM engine alive and swaps it only when the model changes."""

    def __init__(self, config):
        self.cfg = config["structuring"]
        self.name, self.llm = None, None

    def chat(self, model: str, chats: List[List[Dict]]):
        from vllm import LLM, SamplingParams

        if model != self.name:
            self.release()
            v = self.cfg["vllm"]
            self.llm = LLM(model=model, tensor_parallel_size=v["tensor_parallel_size"],
                           gpu_memory_utilization=v["gpu_memory_utilization"],
                           max_model_len=v.get("max_model_len"))
            self.name = model
        s = self.cfg["sampling"]
        params = SamplingParams(temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"])
        return self.llm.chat(messages=chats, sampling_params=params, use_tqdm=True)

    def release(self):
        if self.llm is not None:
            import torch
            del self.llm
            self.llm, self.name = None, None
            gc.collect()
            torch.cuda.empty_cache()


def run_step(config, step: str, runner: Optional[LLMRunner]):
    messages = BUILDERS[step](config)
    d = _step_dir(config, step)
    with open(os.path.join(d, "messages.json"), "w") as f:
        json.dump(messages, f)
    print(f"[{step}] {len(messages)} prompts")
    if runner is None:
        return

    keys = list(messages)
    done_path = os.path.join(d, "responses.jsonl")
    if os.path.exists(done_path):
        with open(done_path) as f:
            if [json.loads(l)["key"] for l in f] == keys:
                print(f"[{step}] responses.jsonl already complete, skipping the LLM")
                postprocess(config, step)
                return
    outputs = runner.chat(config["structuring"]["step_models"][step], [messages[k] for k in keys])
    with open(os.path.join(d, "responses.jsonl"), "w") as f:
        for i, (key, out) in enumerate(zip(keys, outputs)):
            text = out.outputs[0].text
            f.write(json.dumps({"index": i, "key": key, "user_query": messages[key][-1]["content"],
                                "raw_response": text}, ensure_ascii=False) + "\n")
    postprocess(config, step)


def main():
    parser = base_argparser("LLM report structuring.")
    parser.add_argument("--steps", nargs="+", default=None, choices=STEPS)
    parser.add_argument("--messages-only", action="store_true", help="Only write prompts (no LLM).")
    args = parser.parse_args()
    config = load_config(args.config)
    prompts.set_reports_root(config["paths"]["mimic_cxr_reports_root"])
    os.makedirs(config["dirs"]["lm"], exist_ok=True)

    runner = None if args.messages_only else LLMRunner(config)
    for step in args.steps or config["structuring"]["steps"]:
        if step == "final":
            assemble(config)
        else:
            run_step(config, step, runner)
            if args.messages_only:
                break  # later steps need this step's responses
    if runner is not None:
        runner.release()


if __name__ == "__main__":
    main()
