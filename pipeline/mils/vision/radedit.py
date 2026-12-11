"""Stage 2c: RadEdit counterfactual "healthy" image.

The lungs + heart (CheXmask) are re-generated with the prompt
"No acute cardiopulmonary process" while everything outside is kept. The
difference to the original later highlights what RadEdit "removed".

Writes <work_dir>/02_vision/radedit/{original_images, edited_images,
original_images_histeq, edited_images_histeq}/{dicom_id}.png (512x512 RGB).
Histogram equalisation keeps the pixels that are 0 in the original at 0.

Usage (one process per GPU):
    CUDA_VISIBLE_DEVICES=K python -m mils.vision.radedit --config configs/mimic_ils.yaml --shard-id K --num-shards N
"""

import zlib
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from tqdm import tqdm

from ..common import base_argparser, load_config, shard

SUBDIRS = ("original_images", "edited_images", "original_images_histeq", "edited_images_histeq")


def build_pipeline():
    from diffusers import DiffusionPipeline
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from transformers import AutoModel, AutoTokenizer

    unet = UNet2DConditionModel.from_pretrained("microsoft/radedit", subfolder="unet")
    vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")
    text_encoder = AutoModel.from_pretrained("microsoft/BiomedVLP-BioViL-T", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedVLP-BioViL-T", model_max_length=128, trust_remote_code=True)
    scheduler = DDIMScheduler(beta_schedule="linear", clip_sample=False, prediction_type="epsilon",
                              timestep_spacing="trailing", steps_offset=1)
    generation = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                         scheduler=scheduler, safety_checker=None, requires_safety_checker=False,
                                         feature_extractor=None).to("cuda")
    return DiffusionPipeline.from_pipe(generation, custom_pipeline="microsoft/radedit")


def lungs_and_heart_mask(coords_file: str, size: int) -> Image.Image:
    """Union of CheXmask lung + heart polygons as a PIL 'L' image (0/255)."""
    from PIL import ImageDraw

    pts = []
    with open(coords_file) as f:
        for line in f.read().strip().split("\n"):
            x, y = map(int, line.split())
            pts.append((int(x * size / 1024), int(y * size / 1024)))
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for poly in (pts[:44], pts[44:94], pts[94:]):
        draw.polygon(poly, fill=255)
    return mask


def histeq(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Histogram-equalise an RGB image, forcing pixels that are 0 in `reference` to 0 first."""
    image = image.copy()
    image[np.all(reference == 0, axis=2)] = 0
    eq = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)


def main():
    parser = base_argparser("RadEdit counterfactual generation.")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["vision"]["radedit"]
    d = config["dirs"]
    out = {s: os.path.join(d["radedit"], s) for s in SUBDIRS}
    for p in out.values():
        os.makedirs(p, exist_ok=True)

    ids = [f[:-4] for f in os.listdir(d["png"]) if f.endswith(".png")
           and os.path.exists(os.path.join(d["chexmask"], f[:-4] + ".txt"))]
    ids = shard(ids, args.shard_id, args.num_shards)
    ids = [i for i in ids if not os.path.exists(os.path.join(out["edited_images_histeq"], f"{i}.png"))]
    print(f"{len(ids)} images to edit")

    pipe = build_pipeline()
    resize = transforms.Resize((cfg["image_size"], cfg["image_size"]))

    bs = cfg["batch_size"]
    for start in tqdm(range(0, len(ids), bs), desc="RadEdit"):
        batch = ids[start:start + bs]
        images = [resize(Image.open(os.path.join(d["png"], f"{i}.png")).convert("RGB")) for i in batch]
        if cfg.get("seed") is not None:
            # The RadEdit pipeline takes no generator; it samples from torch's global RNG.
            # Seed per batch from its first image so a result does not depend on the shard.
            torch.manual_seed(cfg["seed"] + zlib.crc32(batch[0].encode()))
        edit_masks = [lungs_and_heart_mask(os.path.join(d["chexmask"], f"{i}.txt"), cfg["image_size"]) for i in batch]
        edited = pipe(
            cfg["prompt"],
            weights=[cfg["guidance_weight"]] * len(batch),
            image=images,
            edit_mask=edit_masks,
            keep_mask=[ImageOps.invert(m) for m in edit_masks],
            num_inference_steps=cfg["num_inference_steps"],
            invert_prompt="",
            skip_ratio=cfg["skip_ratio"],
            output_type="pil",
        )
        for dicom_id, orig, ed in zip(batch, images, edited):
            orig_np, ed_np = np.array(orig), np.array(ed)
            orig.save(os.path.join(out["original_images"], f"{dicom_id}.png"))
            ed.save(os.path.join(out["edited_images"], f"{dicom_id}.png"))
            Image.fromarray(histeq(orig_np, orig_np)).save(os.path.join(out["original_images_histeq"], f"{dicom_id}.png"))
            Image.fromarray(histeq(ed_np, orig_np)).save(os.path.join(out["edited_images_histeq"], f"{dicom_id}.png"))


if __name__ == "__main__":
    main()
