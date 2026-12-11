# MIMIC-ILS lesion mask generation pipeline

This folder has the code that generated the lesion masks of **MIMIC-ILS**
([PhysioNet: MIMIC-CXR-Ext-ILS](https://physionet.org/content/mimic-cxr-ext-ils/1.0.0/)).
No manual pixel annotation is involved. The masks come from the radiology report
together with a set of vision models.

```
report ──► [0] sections ──► [1] LLM: findings + locations ───────────────┐
                                                                         ▼
image ──► [2] PNG ─► CheXmask (lungs/heart)                       [3] image QC
                 ├─► RadEdit "healthy" counterfactual ─► CXAS anatomy    │
                 └─► YOLOv5 (VinDr) lesion boxes                         ▼
                                                                  [4] lesion masks
```

For one positive finding (e.g. *"left basilar consolidation"*), stage 4 does the following:

1. **Region.** The LLM location labels are turned into an anatomical region mask: CXAS
   masks plus some derived regions (costophrenic angle, hilum, periphery, medial or lateral half, …).
2. **Difference map.** Compute `histeq(original) − histeq(RadEdit counterfactual)`. Only the
   positive part is kept, restricted to the lungs, then thresholded and denoised.
3. **Box filter.** A YOLO box is kept if it lies in the region, is covered by the difference
   map, and covers enough of a lung.
4. **Finding-specific rule.**
   - *Opacity, consolidation, atelectasis, pneumonia:* keep the difference-map components that
     touch a kept box, grow them by intensity inside the region, and keep the main cluster.
   - *Edema:* same as above, with a lower threshold.
   - *Effusion:* fill the hemithorax below the top of the detected fluid.
   - *Cardiomegaly:* the heart contour.
5. **Selection** ([`selection.py`](mils/grounding/selection.py)). Not every non-empty mask is
   released. Per report:
   - *Redundant findings.* An opacity or consolidation is dropped when the report explains it as
     another grounded finding. The LLM records the inferred disease and the number of the
     sentence it appears in (`inferenced_entity`, `inferenced_entity_sent_idx`). For example, in
     *"(2) right basilar opacity … (3) likely pneumonia"*, only the pneumonia mask is kept.
   - *Location.* Both the reported and the grounded location must be expressible as lung zones.
   - *Certainty.* Non-definitive effusions are dropped.
   - *Duplicates.* One mask per (class, lung zones).

The masks cover 7 classes: atelectasis, cardiomegaly, consolidation, edema, effusion,
opacity, pneumonia. LLM finding names are mapped to these classes in `grounding.finding_classes`.

All thresholds are in [`configs/mimic_ils.yaml`](configs/mimic_ils.yaml).

## Requirements

- **Software:** Linux, Python 3.10, CUDA 12.x.
- **GPUs:**
  - Stage 1 (vLLM) runs each 24–27B model with `tensor_parallel_size: 4`. MIMIC-ILS was made
    on 4 × 48 GB GPUs (RTX A6000).
  - Stage 2 needs one GPU. RadEdit (200 diffusion steps per image) is by far the slowest step.
    Use `--shard-id/--num-shards` to spread it over several GPUs.
- **Disk:** about 140 GB for the two LLMs, plus the MIMIC-CXR DICOMs and the stage outputs.

## Setup

```bash
conda create -n mils python=3.10 -y && conda activate mils
cd pipeline
pip install -r requirements.txt
pip install --no-deps -r requirements-cxas.txt   # CXAS: see the note in that file
bash scripts/setup_third_party.sh       # clones CheXmask-Database and yolov5 v4.0, downloads the HybridGNet, CXAS and YOLO weights
huggingface-cli login                   # gated models, see below
```

### Data

All datasets are on PhysioNet and need credentialed access.

| Dataset | Files used | Needed for |
|---|---|---|
| [MIMIC-CXR v2.0.0](https://physionet.org/content/mimic-cxr/2.0.0/) | DICOMs, `mimic-cxr-reports.zip` | everything |
| [MIMIC-CXR-JPG v2.0.0](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) | `mimic-cxr-2.0.0-metadata.csv.gz` | everything |
| [CheXStruct & CXReasonBench v1.0.1](https://physionet.org/content/chexstruct-cxreasonbench/1.0.1/) | `inclusion.csv`, `window.csv`, `abdomial_xray.csv`, `mask_number.csv` | optional: image-quality labels used in stage 3 |
| [MS-CXR v1.1.0](https://physionet.org/content/ms-cxr/1.1.0/) | `MS_CXR_Local_Alignment_v1.1.0.csv` | optional: MS-CXR images were held out of MIMIC-ILS |

Set the paths in `configs/mimic_ils.yaml` (`paths:`). Every output goes under `paths.work_dir`.
To select the same reports and images as MIMIC-ILS, set both optional paths
(`cxreasonbench_dir`, `ms_cxr_csv`). In stage 3, CXReasonBench drops images whose label is 0 in
any of the four tables (lung not fully in view, bad windowing, abdominal X-ray, abnormal number
of anatomy masks). Images missing from a table are kept.

### Models

- **Downloaded automatically from Hugging Face.** MedGemma and RadEdit are gated (and Mistral asks
  you to accept its terms): accept them on each model page and log in (`huggingface-cli login`)
  before running stages 1 and 2.
  - `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
  - `google/medgemma-27b-text-it`
  - `microsoft/radedit`
  - `stabilityai/sdxl-vae`, `microsoft/BiomedVLP-BioViL-T`
- **Downloaded by the setup script** (md5-checked against the weights used for the released data):
  - HybridGNet: `SegmentationModel/bestMSE.pt` from the Google Drive archive linked in the CheXmask-Database README (647 MB download).
  - VinBigData YOLOv5: fold 0 of `yolo_best.zip` (1.2 GB download).
  - CXAS `UNet_ResNet50_default.pth` (0.9 GB) from [cmseibold/cxas-models](https://huggingface.co/cmseibold/cxas-models).
    CXAS has moved on to 0.1.x with new models; the pipeline pins `cxas==0.0.17` and this UNet,
    which is what MIMIC-ILS used (the UNet is still the CXAS default).

**Few-shot examples.** Some LLM few-shot examples are MIMIC-CXR reports, which cannot be
redistributed. The repo stores only which report each one comes from and which characters
it uses (`mils/structuring/fewshot_sources.json`); stage 1 rebuilds the text from
`paths.mimic_cxr_reports_root`, giving exactly the original prompts.

## Running

Run every command from `pipeline/`. [`scripts/run_all.sh`](scripts/run_all.sh) runs everything in order;
`STAGES="2 3 4"` runs only some stages (e.g. the LLM stages on one machine and the rest on another).

| Stage | Command | Hardware | Output (`work_dir/…`) |
|---|---|---|---|
| 0 | `python -m mils.sectioning.run` | CPU | `00_sections/sections.csv` |
| 1 | `python -m mils.structuring.run` | 4 GPUs (vLLM) | `01_structured_reports/structured_reports.json` |
| 2a | `python -m mils.vision.dicom_to_png` | CPU | `02_vision/png_1024/` |
| 2b | `python -m mils.vision.chexmask` | GPU | `02_vision/chexmask/` |
| 2c | `python -m mils.vision.radedit` | GPU | `02_vision/radedit/` |
| 2d | `python -m mils.vision.cxas` | GPU | `02_vision/cxas/` |
| 2e | `python -m mils.vision.yolo` | GPU | `02_vision/yolo/` |
| 3 | `python -m mils.image_filter` | CPU | `03_image_filter/structured_reports_filtered.json` |
| 4 | `python -m mils.grounding.ground` | CPU | `04_grounding/masks/`, `results_*.jsonl` |

- **Options.** Each command takes `--config`. Stages that run per image also take
  `--shard-id K --num-shards N`, so you can split the work over several GPUs or machines.
- **Resuming.** Finished items are skipped when a stage is run again.
- **Stage 1 sub-steps.** `--steps` runs only some sub-steps. `--messages-only` writes the
  prompts without calling the LLM.

### Outputs of stage 4

- `masks/{study}_{section}/{idx}_{finding}.png`: binary 512×512 mask (0/255) in the
  RadEdit image frame. That frame is the original DICOM resized to 1024² and then to 512².
- `results_shard*.jsonl`: one line per report, with these fields:
  - `dicom_id`
  - `report`: numbered sentences
  - `lesion_free_zones`: lung zones that no finding points to
  - `grounded_lesions[]`, one entry per finding:
    - `lesion`, `class`, `sent_idx`, `location`
    - `grounding_success`
    - `excluded`: `null` if the mask is released, otherwise why not (`empty mask`,
      `redundant with <key>`, `location not in lung zones`, `non-definitive effusion`,
      `duplicate of <key>`)
    - `lesion_mask_path`: set for released masks only
    - `yolo_bbox`: the boxes that were kept
    - `yolo_bbox_info`
    - `region_names`, `region_names_used`

## Reproducibility notes

- **Stages 3–4:** computed from the original stage 0–2 outputs, the image-QC metrics and
  the masks match the released MIMIC-ILS exactly. On 5,000 random reports, the released mask
  set and every mask's pixels were identical. The only exception is the test split, which was
  reviewed by hand after generation: reviewers removed 181 of 1,817 test masks.
- **Held-out images:** with `paths.cxreasonbench_dir` and `paths.ms_cxr_csv` set, stage 3
  keeps the same reports as the release. MS-CXR images were held out of MIMIC-ILS.
- **YOLO and CheXmask:** outputs are identical to the originals.
- **RadEdit:** the released data was generated without a fixed seed, so the counterfactual
  images (and therefore the masks) cannot be bit-reproduced. Set `vision.radedit.seed` to make
  new runs deterministic.
- **CXAS:** masks can differ by a few boundary pixels between GPUs and batch sizes.
- **LLM steps:** these use sampling (`temperature 0.15`). Re-runs give slightly different
  structured reports.

## Third-party code

| Component | License | How it is used |
|---|---|---|
| [CheXmask-Database / HybridGNet](https://github.com/ngaggion/CheXmask-Database) | GPL-3.0 | cloned, imported at runtime |
| [ultralytics/yolov5 v4.0](https://github.com/ultralytics/yolov5/tree/v4.0) | GPL-3.0 | cloned, imported at runtime |
| VinBigData YOLOv5 weights from the [2nd-place VinBigData solution](https://github.com/ZFTurbo/2nd-place-solution-for-VinBigData-Chest-X-ray-Abnormalities-Detection) | no license stated | downloaded from the authors' v1.0 release |
| [CXAS](https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation) | see repo | `pip install cxas==0.0.17`, weights from Hugging Face |
| [RadEdit](https://huggingface.co/microsoft/radedit) | see model card | Hugging Face |
| `mils/sectioning/section_parser.py` from [MIT-LCP/mimic-cxr](https://github.com/MIT-LCP/mimic-cxr) | MIT | vendored |
