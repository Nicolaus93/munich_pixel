#!/usr/bin/env python3
"""Phase 4 Modal LoRA Training Harness for Munich Pixel (via ostris/ai-toolkit).

Supports the top 2026 paired image-editing LoRA backbones on Modal GPUs:
  - qwen-edit-2511  : Qwen/Qwen-Image-Edit-2511 (Apache 2.0, ungated, consistency king)
  - qwen-2.1-turbo  : Comfy-Org/Qwen-Image-2.1 Turbo (Apache 2.0, ungated, 8-step fast!)
  - flux2-klein-9b  : black-forest-labs/FLUX.2-klein-base-9B (fast 9B, gated HF token)
  - flux-kontext    : black-forest-labs/FLUX.1-Kontext-dev (classic 12B, gated HF token)
  - flux2-dev       : black-forest-labs/FLUX.2-dev (heavyweight 32B, H100, gated HF token)

Quick start (after `uv run --project ml modal setup`):
  1. Package dataset locally:
       uv run --project ml python ml/prepare_dataset.py
  2. Upload dataset pack to Modal Volume:
       uv run --project ml modal volume put munich-pixel-vol data/golden/train_pack /dataset
  3. Launch training on Modal (e.g. Qwen-Image-Edit-2511 on H100):
       uv run --project ml modal run ml/modal_train.py --model qwen-edit-2511 --steps 2000
  4. Download trained LoRA + validation previews:
       uv run --project ml modal volume get munich-pixel-vol /runs/<run_name> data/lora/<run_name>
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal
import yaml

APP_NAME = "munich-pixel-lora-train"
VOLUME_NAME = "munich-pixel-vol"
VOL_MOUNT = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@dataclass(frozen=True)
class ModelPreset:
    key: str
    name_or_path: str
    arch: str
    default_gpu: str
    gated: bool
    quantize: bool
    qtype: str
    qtype_te: str
    low_vram: bool
    timestep_type: str
    guidance_scale: float
    sample_steps: int
    default_lr: float
    default_rank: int
    control_style: str  # "single" (control_path / ctrl_img) or "multi" (control_path_1 / ctrl_img_1)
    assistant_lora_path: str | None = None
    model_kwargs: dict[str, Any] | None = None


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen-edit-2511": ModelPreset(
        key="qwen-edit-2511",
        name_or_path="Qwen/Qwen-Image-Edit-2511",
        arch="qwen_image_edit_plus:2511",
        default_gpu="H100",
        gated=False,
        quantize=True,
        qtype="qfloat8",
        qtype_te="qfloat8",
        low_vram=False,
        timestep_type="sigmoid",
        guidance_scale=4.0,
        sample_steps=25,
        default_lr=1e-4,
        default_rank=32,
        control_style="multi",
        model_kwargs={"match_target_res": False},
    ),
    "qwen-2.1-turbo": ModelPreset(
        key="qwen-2.1-turbo",
        name_or_path="Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
        arch="qwen_image_2:turbo",
        default_gpu="H100",
        gated=False,
        quantize=True,
        qtype="convrot8",
        qtype_te="convrot8",
        low_vram=False,
        timestep_type="shift",
        guidance_scale=1.0,
        sample_steps=8,
        default_lr=1e-4,
        default_rank=32,
        control_style="multi",
        assistant_lora_path="ostris/qwen_image_2_turbo_training_adapter/qwen_image_2_turbo_training_adapter_v1.safetensors",
        model_kwargs={"turbo": True, "rgba": False},
    ),
    "flux2-klein-9b": ModelPreset(
        key="flux2-klein-9b",
        name_or_path="black-forest-labs/FLUX.2-klein-base-9B",
        arch="flux2_klein_9b",
        default_gpu="A100-80GB",
        gated=True,
        quantize=True,
        qtype="qfloat8",
        qtype_te="qfloat8",
        low_vram=False,
        timestep_type="weighted",
        guidance_scale=4.0,
        sample_steps=25,
        default_lr=1e-4,
        default_rank=32,
        control_style="multi",
        model_kwargs={"match_target_res": False},
    ),
    "flux-kontext": ModelPreset(
        key="flux-kontext",
        name_or_path="black-forest-labs/FLUX.1-Kontext-dev",
        arch="flux_kontext",
        default_gpu="A100-80GB",
        gated=True,
        quantize=True,
        qtype="qfloat8",
        qtype_te="qfloat8",
        low_vram=False,
        timestep_type="sigmoid",
        guidance_scale=3.5,
        sample_steps=25,
        default_lr=1e-4,
        default_rank=32,
        control_style="single",
    ),
    "flux2-dev": ModelPreset(
        key="flux2-dev",
        name_or_path="black-forest-labs/FLUX.2-dev",
        arch="flux2",
        default_gpu="H100",
        gated=True,
        quantize=True,
        qtype="qfloat8",
        qtype_te="qfloat8",
        low_vram=True,
        timestep_type="weighted",
        guidance_scale=4.0,
        sample_steps=28,
        default_lr=1e-4,
        default_rank=32,
        control_style="multi",
        model_kwargs={"match_target_res": False},
    ),
}


def build_aitoolkit_image() -> modal.Image:
    """Container image with CUDA 12.6, PyTorch, and latest ostris/ai-toolkit."""
    return (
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


train_image = build_aitoolkit_image()


def build_training_yaml(
    preset: ModelPreset,
    run_name: str,
    dataset_dir: str,
    runs_dir: str,
    steps: int,
    rank: int,
    lr: float,
    optimizer: str,
    save_every: int,
    sample_every: int,
    val_samples: list[dict[str, str]],
) -> dict[str, Any]:
    dataset_entry: dict[str, Any] = {
        "folder_path": f"{dataset_dir}/train/target",
        "caption_ext": "txt",
        "caption_dropout_rate": 0.05,
        "cache_latents_to_disk": False,
        "resolution": [1024],
        "num_repeats": 1,
    }
    if preset.control_style == "multi":
        dataset_entry["control_path_1"] = f"{dataset_dir}/train/control"
        dataset_entry["control_path_2"] = None
        dataset_entry["control_path_3"] = None
    else:
        dataset_entry["control_path"] = f"{dataset_dir}/train/control"

    model_cfg: dict[str, Any] = {
        "name_or_path": preset.name_or_path,
        "arch": preset.arch,
        "quantize": preset.quantize,
        "qtype": preset.qtype,
        "quantize_te": preset.quantize,
        "qtype_te": preset.qtype_te,
        "low_vram": preset.low_vram,
    }
    if preset.assistant_lora_path:
        model_cfg["assistant_lora_path"] = preset.assistant_lora_path
    if preset.model_kwargs:
        model_cfg["model_kwargs"] = dict(preset.model_kwargs)

    sample_entries: list[dict[str, Any]] = []
    for vs in val_samples[:4]:
        ctrl_path = f"{dataset_dir}/{vs['control_rel']}"
        item: dict[str, Any] = {"prompt": vs["prompt"]}
        if preset.control_style == "multi":
            item["ctrl_img_1"] = ctrl_path
        else:
            item["ctrl_img"] = ctrl_path
        sample_entries.append(item)

    opt_lower = optimizer.lower()
    if opt_lower.startswith("prodigy"):
        opt_params: dict[str, Any] = {"weight_decay": 0.01, "decouple": True, "safeguard_warmup": True}
    elif opt_lower.startswith("automagic"):
        opt_params = {"weight_decay": 1e-4}
    else:
        opt_params = {"weight_decay": 1e-4}

    return {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [
                {
                    "type": "diffusion_trainer",
                    "training_folder": runs_dir,
                    "device": "cuda:0",
                    "trigger_word": "<munich_pixel>",
                    "performance_log_every": 25,
                    "network": {
                        "type": "lora",
                        "linear": rank,
                        "linear_alpha": rank,
                    },
                    "save": {
                        "dtype": "bf16",
                        "save_every": save_every,
                        "max_step_saves_to_keep": 6,
                        "save_format": "diffusers",
                        "push_to_hub": False,
                    },
                    "datasets": [dataset_entry],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": optimizer,
                        "timestep_type": preset.timestep_type,
                        "optimizer_params": opt_params,
                        "unload_text_encoder": False,
                        "cache_text_embeddings": False,
                        "lr": lr,
                        "dtype": "bf16",
                        "loss_type": "mse",
                    },
                    "model": model_cfg,
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": sample_every,
                        "width": 1024,
                        "height": 1024,
                        "neg": "",
                        "format": "png",
                        "guidance_scale": preset.guidance_scale,
                        "sample_steps": preset.sample_steps,
                        "seed": 42,
                        "walk_seed": False,
                        "samples": sample_entries,
                    },
                }
            ],
        },
    }


def _run_training_inner(
    model_key: str,
    run_name: str,
    steps: int,
    rank: int,
    lr: float,
    optimizer: str,
    save_every: int,
    sample_every: int,
    dataset_subdir: str,
) -> str:
    preset = MODEL_PRESETS[model_key]
    dataset_dir = f"{VOL_MOUNT}/{dataset_subdir}"
    runs_dir = f"{VOL_MOUNT}/runs"
    manifest_path = Path(dataset_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. "
            f"Upload it first via: modal volume put {VOLUME_NAME} data/golden/train_pack /{dataset_subdir}"
        )

    if preset.gated and not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            f"Model '{model_key}' ({preset.name_or_path}) is gated on Hugging Face. "
            "Create a Modal secret named 'huggingface-secret' with HF_TOKEN first: "
            "modal secret create huggingface-secret HF_TOKEN=hf_..."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_samples = manifest.get("val_samples", [])
    cfg = build_training_yaml(
        preset=preset,
        run_name=run_name,
        dataset_dir=dataset_dir,
        runs_dir=runs_dir,
        steps=steps,
        rank=rank,
        lr=lr,
        optimizer=optimizer,
        save_every=save_every,
        sample_every=sample_every,
        val_samples=val_samples,
    )

    run_dir = Path(runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "train_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    vol.commit()

    print(f"=== Munich Pixel Phase 4 LoRA Training ===")
    print(f"  Run      : {run_name}")
    print(f"  Model    : {model_key} ({preset.name_or_path} | arch={preset.arch})")
    print(f"  Dataset  : {dataset_dir} ({manifest.get('train_total_pairs')} train, {manifest.get('val_pairs')} val)")
    print(f"  Schedule : steps={steps}, rank={rank}, opt={optimizer}, lr={lr}, save_every={save_every}, sample_every={sample_every}")
    print(f"  Config   : {cfg_path}")

    cmd = ["python", "/opt/ai-toolkit/run.py", str(cfg_path)]
    import threading

    stop_sync = threading.Event()

    def _periodic_commit() -> None:
        while not stop_sync.wait(120):
            try:
                vol.commit()
            except Exception as exc:
                print(f"[modal_train] periodic vol.commit() warning: {exc}", flush=True)

    sync_thread = threading.Thread(target=_periodic_commit, daemon=True)
    sync_thread.start()
    try:
        subprocess.run(cmd, cwd="/opt/ai-toolkit", check=True)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=10)
        # Always persist checkpoints & sample previews back to the Modal Volume
        vol.commit()

    return str(run_dir)


def _optional_hf_secrets() -> list[modal.Secret]:
    """Attach HF_TOKEN only if configured via env or MODAL_HF_SECRET name."""
    secret_name = os.environ.get("MODAL_HF_SECRET")
    if secret_name:
        return [modal.Secret.from_name(secret_name)]
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        return [modal.Secret.from_dict({"HF_TOKEN": hf_token})]
    return []


_HF_SECRETS = _optional_hf_secrets()


# Dedicated GPU entrypoints so the caller can choose H100 or A100-80GB cleanly
@app.function(
    image=train_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=6 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=_HF_SECRETS,
)
def train_h100(
    model_key: str,
    run_name: str,
    steps: int,
    rank: int,
    lr: float,
    optimizer: str,
    save_every: int,
    sample_every: int,
    dataset_subdir: str = "dataset",
) -> str:
    return _run_training_inner(
        model_key, run_name, steps, rank, lr, optimizer, save_every, sample_every, dataset_subdir
    )


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=6 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=_HF_SECRETS,
)
def train_a100(
    model_key: str,
    run_name: str,
    steps: int,
    rank: int,
    lr: float,
    optimizer: str,
    save_every: int,
    sample_every: int,
    dataset_subdir: str = "dataset",
) -> str:
    return _run_training_inner(
        model_key, run_name, steps, rank, lr, optimizer, save_every, sample_every, dataset_subdir
    )


@app.local_entrypoint()
def main(
    model: str = "qwen-edit-2511",
    gpu: str = "",
    steps: int = 2000,
    rank: int = 0,
    optimizer: str = "adamw8bit",
    lr: float = 0.0,
    save_every: int = 250,
    sample_every: int = 250,
    run_name: str = "",
    dataset_subdir: str = "dataset",
    dry_run: bool = False,
    spawn: bool = False,
) -> None:
    if model not in MODEL_PRESETS:
        raise SystemExit(
            f"Unknown --model '{model}'. Choose one of: {', '.join(MODEL_PRESETS)}"
        )
    preset = MODEL_PRESETS[model]
    chosen_gpu = gpu or preset.default_gpu
    chosen_rank = rank or preset.default_rank
    if lr > 0:
        chosen_lr = lr
    elif optimizer.lower().startswith(("prodigy", "dadaptation")):
        chosen_lr = 1.0
    else:
        chosen_lr = preset.default_lr
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    chosen_run = run_name or f"munich_{model.replace('-', '_')}_r{chosen_rank}_{ts}"

    if dry_run:
        sample_cfg = build_training_yaml(
            preset=preset,
            run_name=chosen_run,
            dataset_dir=f"{VOL_MOUNT}/{dataset_subdir}",
            runs_dir=f"{VOL_MOUNT}/runs",
            steps=steps,
            rank=chosen_rank,
            lr=chosen_lr,
            optimizer=optimizer,
            save_every=save_every,
            sample_every=sample_every,
            val_samples=[
                {
                    "control_rel": "val/control/viktualienmarkt_alter_peter.png",
                    "prompt": "Redraw this orthographic 3D aerial capture of Munich as <munich_pixel>...",
                }
            ],
        )
        print(f"# Dry run config for model={model} gpu={chosen_gpu} opt={optimizer} run={chosen_run}")
        print(yaml.safe_dump(sample_cfg, sort_keys=False))
        return

    fn = train_h100 if chosen_gpu.upper().startswith("H100") else train_a100
    print(f"Launching Modal job on {chosen_gpu}: model={model}, opt={optimizer}, lr={chosen_lr}, run={chosen_run}, steps={steps} ...")
    kwargs = dict(
        model_key=model,
        run_name=chosen_run,
        steps=steps,
        rank=chosen_rank,
        lr=chosen_lr,
        optimizer=optimizer,
        save_every=save_every,
        sample_every=sample_every,
        dataset_subdir=dataset_subdir,
    )
    if spawn:
        fc = fn.spawn(**kwargs)
        print(f"Spawned detached Modal call: {fc.object_id}")
        print(f"Run folder on volume '{VOLUME_NAME}': /runs/{chosen_run}")
        print(f"Download later with:\n  uv run --project ml modal volume get {VOLUME_NAME} /runs/{chosen_run} data/lora/{chosen_run}")
        return

    out_dir = fn.remote(**kwargs)
    print(f"Training finished! Artifacts saved on Modal Volume '{VOLUME_NAME}' at: {out_dir}")
    print(f"Download with:\n  uv run --project ml modal volume get {VOLUME_NAME} /runs/{chosen_run} data/lora/{chosen_run}")
