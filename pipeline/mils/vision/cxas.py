"""Stage 2d: CXAS anatomy segmentation (159 labels) of the RadEdit counterfactual.

Segmenting the "healthy" image gives anatomy that is not distorted by the
lesion itself. Writes <work_dir>/02_vision/cxas/{dicom_id}/{label}.png.

Requires cxas==0.0.17 (requirements-cxas.txt); weights from scripts/setup_third_party.sh.

Usage (one process per GPU):
    CUDA_VISIBLE_DEVICES=K python -m mils.vision.cxas --config configs/mimic_ils.yaml --shard-id K --num-shards N
"""

import os
import shutil
import tempfile

from ..common import base_argparser, load_config, shard


def main():
    parser = base_argparser("CXAS anatomy segmentation of RadEdit counterfactuals.")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["vision"]["cxas"]
    src = os.path.join(config["dirs"]["radedit"], "edited_images_histeq")
    out_dir = config["dirs"]["cxas"]
    os.makedirs(out_dir, exist_ok=True)

    ids = shard([f[:-4] for f in os.listdir(src) if f.endswith(".png")], args.shard_id, args.num_shards)
    ids = [i for i in ids if not os.path.isdir(os.path.join(out_dir, i))]
    print(f"{len(ids)} images to segment")
    if not ids:
        return

    import argparse

    import torch
    # Use the weights fetched by scripts/setup_third_party.sh instead of cxas's own download.
    os.environ["CXAS_PATH"] = os.path.abspath(cfg["weights_root"])
    from cxas import CXAS

    # The CXAS checkpoints store their training args (argparse.Namespace), which
    # torch>=2.6 refuses to unpickle by default (weights_only=True). Allow just that type.
    torch.serialization.add_safe_globals([argparse.Namespace])
    model = CXAS(model_name=cfg["model_name"], gpus="0")
    # CXAS works on folders: expose this shard's images through a folder of symlinks.
    tmp = tempfile.mkdtemp(prefix=f"cxas_shard{args.shard_id}_", dir=config["paths"]["work_dir"])
    try:
        for i in ids:
            os.symlink(os.path.join(src, f"{i}.png"), os.path.join(tmp, f"{i}.png"))
        model.process_folder(input_directory_name=tmp, output_directory=out_dir, storage_type="png",
                             create=True, batch_size=cfg["batch_size"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
