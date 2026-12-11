"""Stage 2b: lung + heart contours with HybridGNet (CheXmask).

Writes <work_dir>/02_vision/chexmask/{dicom_id}.txt with 120 "x y" rows in
1024x1024 pixel space: rows 0-43 right lung, 44-93 left lung, 94-119 heart.

Requires the CheXmask-Database repository (GPL-3.0, not vendored here):
    scripts/setup_third_party.sh   (clones it to paths.chexmask_repo)

Usage:
    python -m mils.vision.chexmask --config configs/mimic_ils.yaml [--shard-id K --num-shards N]
"""

import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
import torch
from tqdm import tqdm

from ..common import base_argparser, load_config, shard


def build_model(config, device):
    sys.path.insert(0, os.path.join(os.path.abspath(config["paths"]["chexmask_repo"]), "HybridGNet"))
    from models.HybridGNet2IGSC import Hybrid
    from utils.utils import genMatrixesLungsHeart, scipy_to_torch_sparse

    A, AD, D, U = genMatrixesLungsHeart()
    A, AD, D, U = (sp.csc_matrix(x).tocoo() for x in (A, AD, D, U))
    n1, n2 = A.shape[0], AD.shape[0]
    A_t, D_t, U_t = ([scipy_to_torch_sparse(x).to(device) for x in X]
                     for X in ([A, A, A, AD, AD, AD], [D], [U]))
    f = 32
    model_config = {
        "n_nodes": [n1, n1, n1, n2, n2, n2],
        "latents": 64,
        "inputsize": 1024,
        "filters": [2, f, f, f, f // 2, f // 2, f // 2],
        "skip_features": f,
    }
    model = Hybrid(model_config, D_t, U_t, A_t).to(device)
    model.load_state_dict(torch.load(config["vision"]["chexmask"]["weights"], map_location=device))
    return model.eval()


def main():
    parser = base_argparser("CheXmask (HybridGNet) lung/heart landmarks.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    png_dir, out_dir = config["dirs"]["png"], config["dirs"]["chexmask"]
    os.makedirs(out_dir, exist_ok=True)

    ids = shard([f[:-4] for f in os.listdir(png_dir) if f.endswith(".png")], args.shard_id, args.num_shards)
    ids = [i for i in ids if not os.path.exists(os.path.join(out_dir, f"{i}.txt"))]
    model = build_model(config, args.device)

    with torch.no_grad():
        for dicom_id in tqdm(ids, desc="CheXmask"):
            img = cv2.imread(os.path.join(png_dir, f"{dicom_id}.png"), 0) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(args.device).float()
            out = model(x)
            if len(out) > 1:
                out = out[0]
            coords = (out.cpu().numpy().reshape(-1, 2) * 1024).round().astype("int")
            np.savetxt(os.path.join(out_dir, f"{dicom_id}.txt"), coords, fmt="%i", delimiter=" ")


if __name__ == "__main__":
    main()
