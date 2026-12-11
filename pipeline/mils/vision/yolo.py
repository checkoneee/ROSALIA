"""Stage 2e: VinDr-CXR lesion boxes with a YOLOv5 detector.

Uses ultralytics/yolov5 at tag v4.0 (GPL-3.0, not vendored; cloned by
scripts/setup_third_party.sh) and a VinBigData-trained checkpoint. Equivalent
to yolov5 v4.0 `detect.py --save-txt --save-conf` in FP32, writing
<work_dir>/02_vision/yolo/{dicom_id}.txt with lines `cls cx cy w h conf`
(normalised coordinates).

Usage:
    python -m mils.vision.yolo --config configs/mimic_ils.yaml [--device 0] [--shard-id K --num-shards N]
"""

import os
import sys

import torch
from tqdm import tqdm

from ..common import base_argparser, load_config, shard


def main():
    parser = base_argparser("YOLOv5 (VinDr) lesion detection.")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["vision"]["yolo"]
    png_dir, out_dir = config["dirs"]["png"], config["dirs"]["yolo"]
    os.makedirs(out_dir, exist_ok=True)

    sys.path.insert(0, os.path.abspath(config["paths"]["yolo_repo"]))
    from utils.datasets import letterbox
    from utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh
    from utils.torch_utils import select_device
    import cv2
    import numpy as np

    ids = shard([f[:-4] for f in os.listdir(png_dir) if f.endswith(".png")], args.shard_id, args.num_shards)
    ids = [i for i in ids if not os.path.exists(os.path.join(out_dir, f"{i}.txt"))]

    device = select_device(args.device)
    ckpt = torch.load(cfg["weights"], map_location=device, weights_only=False)
    model = ckpt["model"].float().fuse().eval()
    imgsz = check_img_size(cfg["img_size"], s=model.stride.max())

    with torch.no_grad():
        for dicom_id in tqdm(ids, desc="YOLO"):
            im0 = cv2.imread(os.path.join(png_dir, f"{dicom_id}.png"))  # BGR, as in yolov5 LoadImages
            img = letterbox(im0, new_shape=imgsz)[0]
            img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
            img = torch.from_numpy(img).to(device).float().unsqueeze(0) / 255.0

            pred = model(img)[0]
            det = non_max_suppression(pred, cfg["conf_thres"], cfg["iou_thres"])[0]

            lines = []
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]
                for *xyxy, conf, cls in reversed(det):
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                    line = (cls, *xywh, conf)
                    lines.append(("%g " * len(line)).rstrip() % line + "\n")
            # An empty file marks "processed, nothing found".
            with open(os.path.join(out_dir, f"{dicom_id}.txt"), "w") as f:
                f.writelines(lines)


if __name__ == "__main__":
    main()
