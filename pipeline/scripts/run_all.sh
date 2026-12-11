#!/usr/bin/env bash
# End-to-end MIMIC-ILS mask generation. Run from the pipeline/ directory.
# Stages are resumable (finished items are skipped), so this script can be re-run.
# GPU stages take --shard-id/--num-shards: on several GPUs, launch one process per GPU
# with CUDA_VISIBLE_DEVICES=<gpu> ... --shard-id <k> --num-shards <n>.
#
#   bash scripts/run_all.sh                          # all stages
#   STAGES="0 1" LLM_GPUS=0,1,2,3 bash scripts/run_all.sh   # e.g. LLM stages on one machine
#   STAGES="2 3 4" GPU=0 bash scripts/run_all.sh            # ... the rest on another
set -euo pipefail
CONFIG=${CONFIG:-configs/mimic_ils.yaml}
GPU=${GPU:-0}                 # single GPU for stage 2
LLM_GPUS=${LLM_GPUS:-0,1,2,3} # vLLM uses tensor_parallel_size GPUs (see config)
STAGES=${STAGES:-"0 1 2 3 4"}

run() { [[ " $STAGES " == *" $1 "* ]]; }

# 0. report sections (CPU)
if run 0; then
  python -m mils.sectioning.run --config "$CONFIG"
fi

# 1. structured reports (vLLM)
if run 1; then
  CUDA_VISIBLE_DEVICES=$LLM_GPUS python -m mils.structuring.run --config "$CONFIG"
fi

# 2. vision models
if run 2; then
  python -m mils.vision.dicom_to_png --config "$CONFIG"                        # CPU
  CUDA_VISIBLE_DEVICES=$GPU python -m mils.vision.chexmask --config "$CONFIG"
  CUDA_VISIBLE_DEVICES=$GPU python -m mils.vision.radedit  --config "$CONFIG"  # slowest step
  CUDA_VISIBLE_DEVICES=$GPU python -m mils.vision.cxas     --config "$CONFIG"
  CUDA_VISIBLE_DEVICES=$GPU python -m mils.vision.yolo     --config "$CONFIG"
fi

# 3. image QC + one image per report (CPU)
if run 3; then
  python -m mils.image_filter --config "$CONFIG"
fi

# 4. lesion masks (CPU)
if run 4; then
  python -m mils.grounding.ground --config "$CONFIG"
fi
