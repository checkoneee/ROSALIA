#!/usr/bin/env bash
# Fetch third-party code used by stage 2 (both GPL-3.0, so they are not vendored here).
# Run from the pipeline/ directory.
set -euo pipefail
mkdir -p third_party/weights
cd third_party

# CheXmask / HybridGNet (lung + heart landmarks)
if [ ! -d CheXmask-Database ]; then
  git clone https://github.com/ngaggion/CheXmask-Database.git
  git -C CheXmask-Database checkout 8ae0c338caced10869f8be1860e320146c40d096
fi

# YOLOv5 v4.0 (code for the VinBigData detector)
if [ ! -d yolov5-v4.0 ]; then
  git clone --branch v4.0 --depth 1 https://github.com/ultralytics/yolov5.git yolov5-v4.0
fi

# HybridGNet weights. The Google Drive file linked from the CheXmask-Database README is
# named bestMSE.pt but is a zip (647 MB) of several models; the segmentation model is
# SegmentationModel/bestMSE.pt inside it.
HG_W=CheXmask-Database/HybridGNet/weights/bestMSE.pt
mkdir -p "$(dirname "$HG_W")"
if [ "$(stat -c %s "$HG_W" 2>/dev/null)" != 70083051 ]; then
  python3 -m gdown 1yNCaLjKooiDQ2dDEfdK2K88s9_E8hpJS -O weights/hybridgnet_all.zip
  unzip -j -o weights/hybridgnet_all.zip SegmentationModel/bestMSE.pt -d "$(dirname "$HG_W")"
  rm weights/hybridgnet_all.zip
fi

# CXAS UNet_ResNet50_default weights (cxas 0.0.17). The package itself would fetch them from
# Google Drive; the same file (identical sha256) is now on the authors' Hugging Face repo.
CXAS_W=cxas/.cxas/weights/UNet_ResNet50_default.pth
if [ "$(stat -c %s "$CXAS_W" 2>/dev/null)" != 881081391 ]; then
  mkdir -p "$(dirname "$CXAS_W")"
  curl -L --fail -o "$CXAS_W" https://huggingface.co/cmseibold/cxas-models/resolve/main/UNet_ResNet50_default.pth
fi

# VinBigData YOLOv5 checkpoint, fold 0, from the 2nd-place VinBigData solution (ZFTurbo et al.).
# yolo_best.zip (1.2 GB) holds 5 folds; only fold 0 is used.
YOLO_W=weights/best_fold_0_mAP_0.383_0.184.pt
if [ "$(stat -c %s "$YOLO_W" 2>/dev/null)" != 175246759 ]; then
  curl -L --fail -o weights/yolo_best.zip \
    https://github.com/ZFTurbo/2nd-place-solution-for-VinBigData-Chest-X-ray-Abnormalities-Detection/releases/download/v1.0/yolo_best.zip
  unzip -j -o weights/yolo_best.zip best_fold_0_mAP_0.383_0.184.pt -d weights
  rm weights/yolo_best.zip
fi
# Check that the weights are the ones used for the released data.
python3 - "$HG_W" 3b9ee23987289c9843869d18ac035e8d "$YOLO_W" e2fe3b3b61bd721770c874819974e1e8 \
          "$CXAS_W" a9d87d00290881e0c7827fd5dcb2237c <<'PY'
import hashlib, sys
args = sys.argv[1:]
for path, want in zip(args[::2], args[1::2]):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    assert h.hexdigest() == want, f"unexpected md5 {h.hexdigest()} for {path}"
    print(f"{path}: md5 OK")
PY
