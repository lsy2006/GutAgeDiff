#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Infer Stable Diffusion + ControlNet(depth) conditioned on age prompt.
IMPORTANT: This version matches your TRAIN-time sample pipeline:
  - depth is preprocessed by: Resize(resolution) + CenterCrop(resolution) + ToTensor()  => [0,1]
  - depth is passed as torch tensor (not PIL) to the pipeline
  - height/width are explicitly set to resolution

Expected ckpt_root structure (output_dir/best or output_dir/last):
  <ckpt_root>/
    controlnet/
    unet/

Example:
python 2infer.py \
  --sd_model_path /path/to/stable-diffusion-v1-5 \
  --ckpt_root ./checkpoints/lr=1e-4+5e-5/best \
  --depth_path ./datasets/test/midas/0001.jpg \
  --age 30 \
  --out_dir ./results_images \
  --num_images 4 \
  --steps 100 \
  --guidance_scale 7.5 \
  --cond_scale 1.0 \
  --seed 42 \
  --resolution 512 \
  --mixed_precision fp16 \
  --local_files_only
"""

import argparse
import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from transformers import AutoTokenizer, CLIPTextModel
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
    DDPMScheduler,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sd_model_path", type=str, required=True,
                   help="Local SD1.5 directory with tokenizer/text_encoder/vae/unet/scheduler")
    p.add_argument("--ckpt_root", type=str, required=True,
                   help="Directory containing controlnet/ and unet/ subfolders (e.g. output_dir/best)")
    p.add_argument("--depth_path", type=str, required=True, help="Depth image path (already cropped if needed)")
    p.add_argument("--age", type=float, required=True, help="Age number used to build prompt")

    p.add_argument("--prompt_template", type=str, default="an endoscopy image of a {age} year old patient")
    p.add_argument("--age_bin_size", type=int, default=0, help="0=exact, >0=bucket like 35-39")

    p.add_argument("--out_dir", type=str, default="./infer_out")
    p.add_argument("--num_images", type=int, default=1)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--cond_scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)

    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--gpu_id", type=int, default=None,
                   help="Optional. If set, use cuda:<gpu_id>. (If you use CUDA_VISIBLE_DEVICES, leave this None.)")
    p.add_argument("--local_files_only", action="store_true", help="Force offline loading (recommended on cluster)")
    return p.parse_args()


def age_to_prompt(age: float, template: str, bin_size: int) -> str:
    if bin_size and bin_size > 0:
        a = int(round(age))
        lo = (a // bin_size) * bin_size
        hi = lo + bin_size - 1
        return template.format(age=f"{lo}-{hi}")
    return template.format(age=int(round(age)))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # -------------------------
    # Device
    # -------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this infer script.")
    if args.gpu_id is not None:
        device = torch.device(f"cuda:{args.gpu_id}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cuda")

    # dtype
    if args.mixed_precision == "fp16":
        dtype = torch.float16
    elif args.mixed_precision == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    local_only = args.local_files_only

    ckpt_root = Path(args.ckpt_root)
    controlnet_dir = ckpt_root / "controlnet"
    unet_dir = ckpt_root / "unet"
    if not controlnet_dir.exists():
        raise FileNotFoundError(f"Missing: {controlnet_dir}")
    if not unet_dir.exists():
        raise FileNotFoundError(f"Missing: {unet_dir}")

    # -------------------------
    # Load components
    # -------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.sd_model_path, subfolder="tokenizer", local_files_only=local_only)
    text_encoder = CLIPTextModel.from_pretrained(args.sd_model_path, subfolder="text_encoder", local_files_only=local_only)
    vae = AutoencoderKL.from_pretrained(args.sd_model_path, subfolder="vae", local_files_only=local_only)

    unet = UNet2DConditionModel.from_pretrained(unet_dir, local_files_only=local_only)
    controlnet = ControlNetModel.from_pretrained(controlnet_dir, local_files_only=local_only)

    base_scheduler = DDPMScheduler.from_pretrained(args.sd_model_path, subfolder="scheduler", local_files_only=local_only)
    scheduler = UniPCMultistepScheduler.from_config(base_scheduler.config)

    pipe = StableDiffusionControlNetPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
    ).to(device)

    pipe.vae.to(dtype=dtype)
    pipe.text_encoder.to(dtype=dtype)
    pipe.unet.to(dtype=dtype)
    pipe.controlnet.to(dtype=dtype)

    pipe.set_progress_bar_config(disable=False)

    depth = Image.open(args.depth_path)
    if depth.mode != "RGB":
        depth = depth.convert("RGB")

    depth_tf = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
        transforms.ToTensor(),  # [0,1], shape [3,H,W]
    ])
    cond = depth_tf(depth).unsqueeze(0).to(device=device, dtype=torch.float32)  # keep cond float32 like training sample

    # prompt
    prompt = age_to_prompt(args.age, args.prompt_template, args.age_bin_size)

    # -------------------------
    # Inference
    # -------------------------
    torch.set_grad_enabled(False)
    for i in range(args.num_images):
        g = torch.Generator(device=device).manual_seed(args.seed + i)

        out = pipe(
            prompt=prompt,
            image=cond,  # torch tensor, matches train-time sample
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.cond_scale,
            generator=g,
            height=args.resolution,
            width=args.resolution,
        )
        img = out.images[0]
        out_path = os.path.join(
            args.out_dir,
            f"gen_age{int(round(args.age))}_seed{args.seed+i}_steps{args.steps}_{i:02d}.png"
        )
        img.save(out_path)
        print("[SAVE]", out_path)

    print("[DONE] prompt =", prompt)
    print("[DONE] depth  =", args.depth_path)
    print("[DONE] ckpt   =", str(ckpt_root))
    print("[DONE] device =", device, "dtype =", dtype)


if __name__ == "__main__":
    main()
