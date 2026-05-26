#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Train ControlNet with (1) depth control image and (2) age prompt condition.
Single-GPU, pure PyTorch (NO accelerate). Saves BOTH controlnet and unet.

CSV format (header required):
image_path,depth_path,age

Optional crop csv (crop BOTH the RGB image and the depth):
img_path,x1,y1,x2,y2
where img_path is a key matched by --crop_key_mode.

Run example:
python train.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-v1-5 \
  --controlnet_model_name_or_path /path/to/sd-controlnet-depth \
  --train_csv ./datasets/train/meta.csv \
  --output_dir ./checkpoints/lr=1e-4+5e-5 \
  --resolution 512 \
  --train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 \
  --unet_learning_rate 5e-5 \
  --train_unet \
  --unet_train_mode mid_up_convout \
  --mixed_precision fp16 \
  --max_train_steps 20000 \
  --validation_steps 500 \
  --save_samples --num_samples 4 --sample_steps 100 \
  --crop_csv ./datasets/train/crop_boxes.csv \
  --crop_key_mode img_path_exact
"""

import argparse
import gc
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

from transformers import AutoTokenizer, CLIPTextModel

from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version

check_min_version("0.24.0")


# -------------------------
# Dataset
# -------------------------
class DepthAgeDataset(Dataset):
    """
    df columns required: image_path, depth_path, age

    Crop behavior:
      - If box_map is provided: crop ONLY the RGB image.
      - Depth is NOT cropped (assume already prepared).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        resolution: int = 512,
        data_root: Optional[str] = None,
        prompt_template: str = "an endoscopy image of a {age} year old patient",
        age_bin_size: int = 0,
        proportion_empty_prompts: float = 0.0,
        seed: int = 42,
        box_map: Optional[Dict[str, Dict[str, int]]] = None,  # key -> {x1,y1,x2,y2}
        key_mode: str = "folder_6_7_8_9",
    ):
        self.resolution = int(resolution)
        self.data_root = Path(data_root) if data_root else None
        self.prompt_template = prompt_template
        self.age_bin_size = int(age_bin_size)
        self.proportion_empty_prompts = float(proportion_empty_prompts)
        self._rng = random.Random(seed)

        self.box_map = box_map
        self.key_mode = key_mode

        required = {"image_path", "depth_path", "age"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"df missing columns: {missing_cols}. Required: {required}")

        img_paths, dep_paths, ages = [], [], []
        for r in df.itertuples(index=False):
            img_p = Path(getattr(r, "image_path"))
            dep_p = Path(getattr(r, "depth_path"))
            age_v = float(getattr(r, "age"))

            if self.data_root:
                if not img_p.is_absolute():
                    img_p = self.data_root / img_p
                if not dep_p.is_absolute():
                    dep_p = self.data_root / dep_p

            if img_p.exists() and dep_p.exists():
                img_paths.append(str(img_p))
                dep_paths.append(str(dep_p))
                ages.append(age_v)

        if len(img_paths) == 0:
            raise RuntimeError("No valid (image, depth) pairs found. Check paths/data_root.")

        self.image_paths = img_paths
        self.depth_paths = dep_paths
        self.ages = ages

        self.image_transform = transforms.Compose(
            [
                transforms.Resize(self.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(self.resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.depth_transform = transforms.Compose(
            [
                transforms.Resize(self.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(self.resolution),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def _age_to_text(self, age: float) -> str:
        if self.age_bin_size and self.age_bin_size > 0:
            b = self.age_bin_size
            a = int(round(age))
            lo = (a // b) * b
            hi = lo + b - 1
            return self.prompt_template.format(age=f"{lo}-{hi}")
        return self.prompt_template.format(age=int(round(age)))

    def _make_key(self, img_path: str) -> Optional[str]:
        if self.key_mode == "img_path_exact":
            return img_path

        # Change here if you want to use relative path !!!
        parts = img_path.split("/")
        if self.key_mode == "folder_6_7_8_9":
            if len(parts) > 9:
                return f"{parts[6]}/{parts[7]}/{parts[8]}/{parts[9]}"
        
        return None

    @staticmethod
    def _safe_crop_pil(im: Image.Image, x1, y1, x2, y2) -> Image.Image:
        w, h = im.size
        x1, x2 = int(x1), int(x2)
        y1, y2 = int(y1), int(y2)

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(1, min(x2, w))
        y2 = max(1, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            return im
        return im.crop((x1, y1, x2, y2))

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_path = self.image_paths[idx]
        dep_path = self.depth_paths[idx]
        age = self.ages[idx]

        image = Image.open(img_path).convert("RGB")
        depth = Image.open(dep_path)
        if depth.mode != "RGB":
            depth = depth.convert("RGB")

        if self.box_map is not None:
            key = self._make_key(img_path)
            if key is not None:
                b = self.box_map.get(str(key))
                if b is not None:
                    image = self._safe_crop_pil(image, b["x1"], b["y1"], b["x2"], b["y2"])
                    depth = self._safe_crop_pil(depth, b["x1"], b["y1"], b["x2"], b["y2"])

        image_t = self.image_transform(image)
        depth_t = self.depth_transform(depth)

        if self.proportion_empty_prompts > 0 and self._rng.random() < self.proportion_empty_prompts:
            prompt = ""
        else:
            prompt = self._age_to_text(age)

        return {
            "pixel_values": image_t,                    
            "conditioning_pixel_values": depth_t,       
            "prompt": prompt,
        }


@dataclass
class CollateFn:
    tokenizer: AutoTokenizer

    def __call__(self, batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        pixel_values = torch.stack([x["pixel_values"] for x in batch])
        cond_values = torch.stack([x["conditioning_pixel_values"] for x in batch])
        prompts = [x["prompt"] for x in batch]

        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )

        return {
            "pixel_values": pixel_values,
            "conditioning_pixel_values": cond_values,
            "input_ids": tokens.input_ids,
            "attention_mask": tokens.attention_mask,
            "prompts": prompts,
        }


# -------------------------
# Utils
# -------------------------
def compute_snr(timesteps: torch.Tensor, noise_scheduler: DDPMScheduler) -> torch.Tensor:
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device)
    alpha = alphas_cumprod[timesteps] ** 0.5
    sigma = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    return (alpha / sigma) ** 2


def set_trainable_unet(unet: UNet2DConditionModel, mode: str):
    unet.requires_grad_(False)
    if mode == "full":
        unet.requires_grad_(True)
        return
    # default: mid + up + conv_out
    for name, p in unet.named_parameters():
        if name.startswith("mid_block") or name.startswith("up_blocks") or name.startswith("conv_out"):
            p.requires_grad = True


def save_checkpoint(path: str, state: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


@torch.no_grad()
def run_validation_loss(
    device,
    use_autocast: bool,
    amp_dtype,
    vae: AutoencoderKL,
    unet: UNet2DConditionModel,
    controlnet: ControlNetModel,
    text_encoder: CLIPTextModel,
    noise_scheduler: DDPMScheduler,
    val_loader: DataLoader,
    snr_gamma: Optional[float],
    num_val_batches: int = 0,
) -> float:
    controlnet.eval()
    unet.eval()

    total_loss = 0.0
    total_count = 0

    for i, batch in enumerate(val_loader):
        if num_val_batches and i >= num_val_batches:
            break

        pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
        conditioning = batch["conditioning_pixel_values"].to(device=device, dtype=torch.float32)
        input_ids = batch["input_ids"].to(device=device)

        ctx = autocast(device_type="cuda", enabled=use_autocast, dtype=amp_dtype)
        with ctx:
            latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bsz,),
                device=device, dtype=torch.long
            )
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden_states = text_encoder(input_ids)[0]

            down_residuals, mid_residual = controlnet(
                noisy_latents, timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=conditioning,
                return_dict=False,
            )

            model_pred = unet(
                noisy_latents, timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=down_residuals,
                mid_block_additional_residual=mid_residual,
                return_dict=False,
            )[0]

        if noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif noise_scheduler.config.prediction_type == "v_prediction":
            target = noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction_type: {noise_scheduler.config.prediction_type}")

        if snr_gamma is None:
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        else:
            snr = compute_snr(timesteps, noise_scheduler)
            mse = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            mse = mse.mean(dim=list(range(1, mse.ndim)))
            gamma = snr_gamma
            weights = torch.minimum(snr, torch.full_like(snr, gamma)) / snr
            loss = (weights * mse).mean()

        total_loss += loss.item() * bsz
        total_count += bsz

    controlnet.train()
    unet.train()
    return total_loss / max(1, total_count)


@torch.no_grad()
def save_infer_samples(
    device,
    pipe: StableDiffusionControlNetPipeline,
    val_loader: DataLoader,
    out_dir: str,
    num_samples: int,
    sample_steps: int,
    guidance_scale: float,
    controlnet_conditioning_scale: float,
    seed: int,
):
    os.makedirs(out_dir, exist_ok=True)

    saved = 0
    generator = torch.Generator(device=device).manual_seed(seed)

    for batch in val_loader:
        cond = batch["conditioning_pixel_values"].to(device=device, dtype=torch.float32)  # [B,3,H,W]
        prompts = batch["prompts"]
        bsz = cond.shape[0]

        for j in range(bsz):
            if saved >= num_samples:
                return

            img = pipe(
                prompt=prompts[j],
                image=cond[j].unsqueeze(0),  # [1,3,H,W]
                num_inference_steps=sample_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                generator=generator,
            ).images[0]

            fp = os.path.join(out_dir, f"sample_{saved:02d}.png")
            img.save(fp)
            saved += 1


# -------------------------
# Args
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--pretrained_model_name_or_path", type=str, required=True,
                   help="Local SD1.5 path containing tokenizer/text_encoder/vae/unet/scheduler")
    p.add_argument("--controlnet_model_name_or_path", type=str, required=True,
                   help="Local controlnet-depth path (pretrained)")
    p.add_argument("--unet_model_name_or_path", type=str, default=None,
               help="Optional UNet path. If set, load this UNet instead of base SD UNet.")

    p.add_argument("--train_csv", type=str, required=True, help="CSV with image_path,depth_path,age")
    p.add_argument("--data_root", type=str, default=None, help="If CSV paths are relative, join with data_root")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--resolution", type=int, default=512)

    p.add_argument("--prompt_template", type=str, default="an endoscopy image of a {age} year old patient")
    p.add_argument("--age_bin_size", type=int, default=0)
    p.add_argument("--proportion_empty_prompts", type=float, default=0.0)

    p.add_argument("--train_batch_size", type=int, default=4)
    p.add_argument("--dataloader_num_workers", type=int, default=8)

    p.add_argument("--learning_rate", type=float, default=1e-5, help="ControlNet LR")
    p.add_argument("--unet_learning_rate", type=float, default=1e-6, help="UNet LR (when training UNet)")
    p.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
    p.add_argument("--lr_warmup_steps", type=int, default=500)

    p.add_argument("--max_train_steps", type=int, default=20000)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--logging_steps", type=int, default=50)

    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--validation_steps", type=int, default=500)
    p.add_argument("--num_val_batches", type=int, default=0)

    p.add_argument("--save_best_dirname", type=str, default="best")
    p.add_argument("--save_last_dirname", type=str, default="last")
    p.add_argument("--checkpoint_path", type=str, default="checkpoint.pt")

    p.add_argument("--train_unet", action="store_true")
    p.add_argument("--unet_train_mode", type=str, default="mid_up_convout",
                   choices=["mid_up_convout", "full"])

    p.add_argument("--save_samples", action="store_true")
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--sample_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--controlnet_conditioning_scale", type=float, default=1.0)
    p.add_argument("--sample_seed", type=int, default=1234)

    # NEW: crop csv (crop only image, not depth)
    p.add_argument("--crop_csv", type=str, default=None,
                   help="CSV with columns img_path,x1,y1,x2,y2 (others ok).")
    p.add_argument("--crop_key_mode", type=str, default="folder_8_9",
                   choices=["folder_6_7_8_9", "img_path_exact"])

    p.add_argument("--resume_from_checkpoint", type=str, default=None,
                   help="path to checkpoint.pt (or will auto use output_dir/checkpoint.pt if exists)")

    p.add_argument("--snr_gamma", type=float, default=None)

    return p.parse_args()


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for this script.")

    # AMP settings
    use_fp16 = (args.mixed_precision == "fp16")
    use_bf16 = (args.mixed_precision == "bf16")
    use_autocast = (args.mixed_precision != "no")
    if use_fp16:
        amp_dtype = torch.float16
    elif use_bf16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16  # unused if autocast disabled

    # ---- load crop map (optional) ----
    box_map = None
    if args.crop_csv is not None:
        crop_df = pd.read_csv(args.crop_csv)
        need = {"img_path", "x1", "y1", "x2", "y2"}
        if not need.issubset(crop_df.columns):
            raise ValueError(f"--crop_csv must have columns {need}, got {set(crop_df.columns)}")
        box_map = crop_df.set_index("img_path")[["x1", "y1", "x2", "y2"]].to_dict("index")
        print(f"[Crop] loaded {len(box_map)} boxes from {args.crop_csv} (key_mode={args.crop_key_mode})")

    # ---- read and split ----
    full_df = pd.read_csv(args.train_csv)
    if len(full_df) < 2:
        raise ValueError("CSV too small to split. Need at least 2 rows.")

    rng = np.random.RandomState(args.split_seed)
    perm = rng.permutation(len(full_df))
    n_val = max(1, int(round(len(full_df) * args.val_ratio)))
    n_train = len(full_df) - n_val
    train_df = full_df.iloc[perm[:n_train]].reset_index(drop=True)
    val_df = full_df.iloc[perm[n_train:]].reset_index(drop=True)
    print(f"[Split] total={len(full_df)} train={len(train_df)} val={len(val_df)} (val_ratio={args.val_ratio})")

    # ---- load models (offline/local) ----
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", local_files_only=True
    )
    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", local_files_only=True
    )
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", local_files_only=True
    )
    if args.unet_model_name_or_path is not None:
        unet = UNet2DConditionModel.from_pretrained(
            args.unet_model_name_or_path,
            local_files_only=True
        )
        print(f"[UNet] loaded from {args.unet_model_name_or_path}")
    else:
        unet = UNet2DConditionModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="unet",
            local_files_only=True
        )
    print("[UNet] loaded from base pretrained SD")
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet_model_name_or_path, local_files_only=True
    )
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler", local_files_only=True
    )

    # Freeze base modules
    vae.requires_grad_(False).eval()
    text_encoder.requires_grad_(False).eval()

    # UNet train config
    if args.train_unet:
        set_trainable_unet(unet, args.unet_train_mode)
        unet.train()
        print(f"[UNet] train_unet=ON mode={args.unet_train_mode}")
    else:
        unet.requires_grad_(False).eval()
        print("[UNet] train_unet=OFF")

    # ControlNet train
    controlnet.train()

    # Keep weights FP32 for stability; use autocast for speed
    vae.to(device=device, dtype=torch.float32)
    text_encoder.to(device=device, dtype=torch.float32)
    unet.to(device=device, dtype=torch.float32)
    controlnet.to(device=device, dtype=torch.float32)

    print("[OK] Models on cuda, weights fp32; AMP:", args.mixed_precision)

    # datasets
    train_ds = DepthAgeDataset(
        df=train_df,
        resolution=args.resolution,
        data_root=args.data_root,
        prompt_template=args.prompt_template,
        age_bin_size=args.age_bin_size,
        proportion_empty_prompts=args.proportion_empty_prompts,
        seed=args.seed,
        box_map=box_map,
        key_mode=args.crop_key_mode,
    )
    val_ds = DepthAgeDataset(
        df=val_df,
        resolution=args.resolution,
        data_root=args.data_root,
        prompt_template=args.prompt_template,
        age_bin_size=args.age_bin_size,
        proportion_empty_prompts=0.0,
        seed=args.seed,
        box_map=box_map,
        key_mode=args.crop_key_mode,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
        collate_fn=CollateFn(tokenizer),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.train_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
        collate_fn=CollateFn(tokenizer),
        drop_last=False,
    )

    # optimizer param groups
    param_groups = [{"params": list(controlnet.parameters()), "lr": args.learning_rate}]
    if args.train_unet:
        unet_params = [p for p in unet.parameters() if p.requires_grad]
        if len(unet_params) == 0:
            raise RuntimeError("train_unet=ON but no trainable UNet params. Check unet_train_mode.")
        param_groups.append({"params": unet_params, "lr": args.unet_learning_rate})

    optimizer = torch.optim.AdamW(param_groups)

    # scheduler
    num_update_steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # scaler
    scaler = GradScaler(device="cuda", enabled=use_fp16)

    # inference pipeline for sample saving
    pipe = None
    if args.save_samples:
        pipe = StableDiffusionControlNetPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            controlnet=controlnet,
            scheduler=UniPCMultistepScheduler.from_config(noise_scheduler.config),
            safety_checker=None,
            feature_extractor=None,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)

    # resume
    global_step = 0
    best_val = float("inf")
    best_step = -1

    resume_path = None
    if args.resume_from_checkpoint:
        resume_path = args.resume_from_checkpoint
    else:
        default_ckpt = os.path.join(args.output_dir, args.checkpoint_path)
        if os.path.exists(default_ckpt):
            resume_path = default_ckpt

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu")
        controlnet.load_state_dict(ckpt["controlnet"], strict=True)
        unet.load_state_dict(ckpt["unet"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("best_val", best_val))
        best_step = int(ckpt.get("best_step", best_step))
        if ckpt.get("scaler", None) is not None and use_fp16:
            scaler.load_state_dict(ckpt["scaler"])
        print(f"[Resume] from {resume_path} step={global_step} best_val={best_val} best_step={best_step}")

    # saving helpers
    def save_pretrained_pair(root_dir: str):
        os.makedirs(root_dir, exist_ok=True)
        controlnet.save_pretrained(os.path.join(root_dir, "controlnet"))
        unet.save_pretrained(os.path.join(root_dir, "unet"))

    # training loop
    progress_bar = tqdm(total=args.max_train_steps, initial=global_step, desc="Steps")
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(num_train_epochs):
        for step, batch in enumerate(train_loader):
            if global_step >= args.max_train_steps:
                break

            pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
            conditioning = batch["conditioning_pixel_values"].to(device=device, dtype=torch.float32)
            input_ids = batch["input_ids"].to(device=device)

            ctx = autocast(device_type="cuda", enabled=use_autocast, dtype=amp_dtype)
            with ctx:
                # encode
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor

                # noise and timesteps
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,),
                    device=device, dtype=torch.long
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # text embeds
                encoder_hidden_states = text_encoder(input_ids)[0]

                # controlnet
                down_residuals, mid_residual = controlnet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=conditioning,
                    return_dict=False,
                )

                # unet
                model_pred = unet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_residuals,
                    mid_block_additional_residual=mid_residual,
                    return_dict=False,
                )[0]

                # target
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction_type: {noise_scheduler.config.prediction_type}")

                # loss
                if args.snr_gamma is None:
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                else:
                    snr = compute_snr(timesteps, noise_scheduler)
                    mse = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                    mse = mse.mean(dim=list(range(1, mse.ndim)))
                    gamma = args.snr_gamma
                    weights = torch.minimum(snr, torch.full_like(snr, gamma)) / snr
                    loss = (weights * mse).mean()

                loss = loss / args.gradient_accumulation_steps

            # backward
            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # step
            if (step + 1) % args.gradient_accumulation_steps == 0:
                # clip
                if args.max_grad_norm and args.max_grad_norm > 0:
                    if use_fp16:
                        scaler.unscale_(optimizer)
                    # clip controlnet
                    torch.nn.utils.clip_grad_norm_(controlnet.parameters(), args.max_grad_norm)
                    # clip unet trainable params
                    if args.train_unet:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in unet.parameters() if p.requires_grad],
                            args.max_grad_norm
                        )

                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                progress_bar.update(1)

                if global_step % args.logging_steps == 0:
                    progress_bar.set_postfix(
                        loss=float(loss.detach().cpu()) * args.gradient_accumulation_steps,
                        lr=lr_scheduler.get_last_lr()[0],
                    )

                # validation
                if args.validation_steps and (global_step % args.validation_steps == 0):
                    val_loss = run_validation_loss(
                        device=device,
                        use_autocast=use_autocast,
                        amp_dtype=amp_dtype,
                        vae=vae,
                        unet=unet,
                        controlnet=controlnet,
                        text_encoder=text_encoder,
                        noise_scheduler=noise_scheduler,
                        val_loader=val_loader,
                        snr_gamma=args.snr_gamma,
                        num_val_batches=args.num_val_batches,
                    )
                    print(f"\n[VAL] step={global_step} val_loss={val_loss:.6f} best={best_val:.6f}")

                    # save samples
                    if args.save_samples and pipe is not None:
                        sample_dir = os.path.join(args.output_dir, "samples", f"step_{global_step:06d}")
                        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
                        save_infer_samples(
                            device=device,
                            pipe=pipe,
                            val_loader=val_loader,
                            out_dir=sample_dir,
                            num_samples=args.num_samples,
                            sample_steps=args.sample_steps,
                            guidance_scale=args.guidance_scale,
                            controlnet_conditioning_scale=args.controlnet_conditioning_scale,
                            seed=args.sample_seed + global_step,
                        )
                        print(f"[SAMPLES] saved to {sample_dir}")

                    # save best
                    if val_loss < best_val:
                        best_val = val_loss
                        best_step = global_step
                        best_dir = os.path.join(args.output_dir, args.save_best_dirname)
                        save_pretrained_pair(best_dir)
                        with open(os.path.join(best_dir, "best.txt"), "w") as f:
                            f.write(f"best_step={best_step}\nbest_val_loss={best_val}\n")
                        print(f"[BEST] Saved best to {best_dir} (step={best_step}, val_loss={best_val:.6f})")

                    # checkpoint
                    ckpt_path = os.path.join(args.output_dir, args.checkpoint_path)
                    save_checkpoint(
                        ckpt_path,
                        {
                            "controlnet": controlnet.state_dict(),
                            "unet": unet.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "scaler": scaler.state_dict() if use_fp16 else None,
                            "global_step": global_step,
                            "best_val": best_val,
                            "best_step": best_step,
                            "args": vars(args),
                        },
                    )
                    print(f"[CKPT] Saved checkpoint to {ckpt_path}\n")

                if global_step >= args.max_train_steps:
                    break

        if global_step >= args.max_train_steps:
            break

    # save last
    last_dir = os.path.join(args.output_dir, args.save_last_dirname)
    save_pretrained_pair(last_dir)
    with open(os.path.join(last_dir, "last.txt"), "w") as f:
        f.write(f"last_step={global_step}\n")
    print(f"[LAST] Saved last to {last_dir}")
    print(f"[DONE] Best val_loss={best_val:.6f} at step={best_step}")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
