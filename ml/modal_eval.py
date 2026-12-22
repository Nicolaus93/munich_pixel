#!/usr/bin/env python3
"""Evaluate a trained Munich Pixel Qwen-Image-Edit-2511 LoRA on Modal H100.

Runs the 4 held-out validation tiles with any custom prompt (e.g. a clean
style-only prompt without mentioning water) plus optional half-tile infill
stitching tests, saving results to `munich-pixel-vol:/evals/<tag>`.

Usage:
    uv run --project ml modal run ml/modal_eval.py \
      --lora-path /vol/runs/munich_qwen_edit_2511_r32_20261222_1719/munich_qwen_edit_2511_r32_20261222_1719_000002000.safetensors \
      --tag step2000_clean_prompt
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "munich-pixel-lora-eval"
VOLUME_NAME = "munich-pixel-vol"
VOL_MOUNT = "/vol"

DEFAULT_CLEAN_PROMPT = (
    "Redraw this orthographic 3D aerial capture of Munich as <munich_pixel> "
    "crisp late-1990s isometric city-builder pixel art with clean outlines, "
    "flat cel-shaded colors, vibrant terracotta roofs, and warm stucco facades, "
    "preserving exact building, street, and landscape positions."
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .run_commands(
        "pip install --upgrade pip wheel setuptools",
        "pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126",
        "git clone --depth 1 https://github.com/ostris/ai-toolkit.git /opt/ai-toolkit",
        "pip install --no-cache-dir -r /opt/ai-toolkit/requirements.txt",
        "pip install --no-cache-dir hf_transfer pyyaml prodigyopt",
    )
    .env(
        {
            "HF_HOME": f"{VOL_MOUNT}/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


@app.function(
    image=eval_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={VOL_MOUNT: vol},
)
def run_eval(
    lora_path: str,
    tag: str,
    prompt: str = DEFAULT_CLEAN_PROMPT,
    steps: int = 25,
    guidance_scale: float = 4.0,
    lora_scale: float = 1.0,
    seed: int = 42,
    dataset_subdir: str = "dataset",
) -> str:
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image

    vol.reload()
    dataset_dir = Path(VOL_MOUNT) / dataset_subdir
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    val_samples = manifest["val_samples"]

    lora_file = Path(lora_path)
    if not lora_file.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_file}")

    out_dir = Path(VOL_MOUNT) / "evals" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Qwen/Qwen-Image-Edit-2511 from cache ({os.environ['HF_HOME']})...")
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    print(f"Loading LoRA weights: {lora_file} (scale={lora_scale})...")
    pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)
    if lora_scale != 1.0:
        pipe.fuse_lora(lora_scale=lora_scale)

    meta = {
        "lora_path": str(lora_file),
        "tag": tag,
        "prompt": prompt,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "lora_scale": lora_scale,
        "seed": seed,
        "outputs": [],
    }

    for idx, sample in enumerate(val_samples):
        ctrl_path = dataset_dir / sample["control_rel"]
        ctrl_img = Image.open(ctrl_path).convert("RGB")
        gen = torch.Generator(device="cuda").manual_seed(seed)
        print(f"[{idx + 1}/{len(val_samples)}] Generating {sample['id']} ...")
        result = pipe(
            image=[ctrl_img],
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=steps,
            true_cfg_scale=guidance_scale,
            height=ctrl_img.height,
            width=ctrl_img.width,
            generator=gen,
        ).images[0]
        out_path = out_dir / f"{sample['id']}.png"
        result.save(out_path)
        meta["outputs"].append({"id": sample["id"], "file": out_path.name})

    (out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return str(out_dir)


@app.local_entrypoint()
def main(
    lora_path: str,
    tag: str = "clean_prompt",
    prompt: str = DEFAULT_CLEAN_PROMPT,
    steps: int = 25,
    guidance_scale: float = 4.0,
    lora_scale: float = 1.0,
    seed: int = 42,
) -> None:
    out_dir = run_eval.remote(
        lora_path=lora_path,
        tag=tag,
        prompt=prompt,
        steps=steps,
        guidance_scale=guidance_scale,
        lora_scale=lora_scale,
        seed=seed,
    )
    print(f"Eval complete! Saved on Modal Volume '{VOLUME_NAME}' at: {out_dir}")
    print(f"Download with:\n  uv run --project ml modal volume get {VOLUME_NAME} /evals/{tag} data/lora/evals/{tag}")
