import os
from pathlib import Path

import torch
from PIL import Image, ImageOps
from diffusers import (
    ControlNetModel,
    UNet2DConditionModel,
    StableDiffusionControlNetImg2ImgPipeline,
    DDIMScheduler,
)


BASE_SD_PATH = "path/tp/stable-diffusion-v1-5"

UNET_PATH = "./checkpoints/lr=1e-4+5e-5/best/unet"
CONTROLNET_PATH = "./checkpoints/lr=1e-4+5e-5/best/controlnet"

IMG = 'ZS0037194462_38-38.jpg'
INIT_IMAGE_PATH = f"./datasets/test/{IMG}"
CONTROL_IMAGE_PATH = f"./datasets/test/midas/{IMG}"

OUTPUT_DIR = f"./gutage_editing/{CONTROL_IMAGE_PATH.split('/')[-1].split('.')[0]}"



SOURCE_AGE = int(CONTROL_IMAGE_PATH.split('_')[-1].split('-')[0])
PRED_AGE = int(CONTROL_IMAGE_PATH.split('_')[-1].split('-')[-1].split('.')[0])

TARGET_AGES = [SOURCE_AGE] # + [20, 30, 40, 50, 60, 70, 80]

PROMPT_TEMPLATE = "an endoscopy image of a {age} year old patient"

NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, artifact, unrealistic, "
    "overexposed, underexposed, bad anatomy"
)

RESOLUTION = 512

STRENGTH_LIST = [0.35]
GUIDANCE_SCALE_LIST = [7.5]
CONTROLNET_SCALE_LIST = [1.0]

NUM_INFERENCE_STEPS = 100
SEED = 42

DTYPE = torch.float16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_image(path: str, resolution: int = 512) -> Image.Image:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize((resolution, resolution), Image.BICUBIC)
    return image


def make_grid(images, rows, cols):
    assert len(images) == rows * cols

    w, h = images[0].size
    grid = Image.new("RGB", size=(cols * w, rows * h))

    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        grid.paste(img, box=(c * w, r * h))

    return grid


def sanitize_float(x: float) -> str:
    return str(x).replace(".", "p")


def build_pipeline():
    print("Loading trained UNet...")
    unet = UNet2DConditionModel.from_pretrained(
        UNET_PATH,
        torch_dtype=DTYPE,
        local_files_only=True,
    )

    print("Loading trained ControlNet...")
    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_PATH,
        torch_dtype=DTYPE,
        local_files_only=True,
    )

    print("Loading base SD pipeline and injecting trained UNet + ControlNet...")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        BASE_SD_PATH,
        unet=unet,
        controlnet=controlnet,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    pipe = pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("Enabled xformers memory efficient attention.")
    except Exception as e:
        print(f"xformers not enabled: {e}")

    return pipe

@torch.no_grad()
def generate_one(
    pipe,
    init_image: Image.Image,
    control_image: Image.Image,
    target_age: int,
    strength: float,
    guidance_scale: float,
    controlnet_scale: float,
    seed: int,
):
    prompt = PROMPT_TEMPLATE.format(age=target_age)

    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=init_image,
        control_image=control_image,
        strength=strength,
        guidance_scale=guidance_scale,
        controlnet_conditioning_scale=controlnet_scale,
        num_inference_steps=NUM_INFERENCE_STEPS,
        generator=generator,
    ).images[0]

    return result

def main():
    if DEVICE != "cuda":
        raise RuntimeError("CUDA is required for this script.")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading input images...")
    init_image = load_image(INIT_IMAGE_PATH, RESOLUTION)
    control_image = load_image(CONTROL_IMAGE_PATH, RESOLUTION)

    init_image.save(output_dir / "input_image.png")
    control_image.save(output_dir / "control_image.png")

    print("Building pipeline...")
    pipe = build_pipeline()

    print("Start generation...")

    for strength in STRENGTH_LIST:
        for guidance_scale in GUIDANCE_SCALE_LIST:
            for controlnet_scale in CONTROLNET_SCALE_LIST:
                setting_name = (
                    f"strength_{sanitize_float(strength)}"
                    f"_guidance_{sanitize_float(guidance_scale)}"
                    f"_control_{sanitize_float(controlnet_scale)}"
                )

                setting_dir = output_dir / setting_name
                setting_dir.mkdir(parents=True, exist_ok=True)

                generated_images = []

                for age in TARGET_AGES:
                    print(
                        f"Generating age={age}, "
                        f"strength={strength}, "
                        f"guidance={guidance_scale}, "
                        f"control_scale={controlnet_scale}"
                    )

                    img = generate_one(
                        pipe=pipe,
                        init_image=init_image,
                        control_image=control_image,
                        target_age=age,
                        strength=strength,
                        guidance_scale=guidance_scale,
                        controlnet_scale=controlnet_scale,
                        seed=SEED,
                    )

                    out_path = setting_dir / f"age_{age}.png"
                    img.save(out_path)
                    generated_images.append(img)

                grid = make_grid(
                    generated_images,
                    rows=1,
                    cols=len(TARGET_AGES),
                )
                grid.save(setting_dir / "age_sweep_grid.png")

    print(f"Done. Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()