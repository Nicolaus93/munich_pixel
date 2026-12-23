#!/usr/bin/env python3
"""Phase 5/6 Seamless Multi-Tile Stitching Engine on Modal H100.

Runs our trained Munich Pixel Qwen-Image-Edit-2511 LoRA across a quadrant grid
(full rectangle or polygon cell mask) using the exact seam-free wavefront
planner from `crates/mp-core/src/rules.rs`, upgraded for city-scale production:

  1. Seam-free anti-diagonal wavefront waves:
       - Seed 2x2 (1024x1024) in an ungenerated corner (or expand from locked quadrants).
       - Group independent infill steps (1x1 corners, 1x2/2x1 strips) into parallel
         waves so multiple Modal H100 workers execute concurrently with zero seam risk.
  2. Speed & cost optimizations:
       - LoRA weight fusion (`--fuse-lora`, enabled by default) to remove PEFT overhead.
       - Optional `lightx2v/Qwen-Image-Edit-2511-Lightning` LoRA stacking (`--lightning 8step`
         or `--lightning 4step`) with CFG-distilled `true_cfg_scale=1.0` (~4-7x faster).
       - Optional polygon cell mask (`--mask-json`) to skip empty corners outside Munich.
       - Optional shared renders directory (`--renders-job`) to benchmark or re-stitch
         without re-uploading 3D renders.

Quick start:
  1. Upload 512x512 3D render quadrants to Modal Volume:
       uv run --project ml modal volume put munich-pixel-vol \
         data/stitch/altstadt_4x4/renders /stitch/altstadt_4x4/renders
  2. Run seamless stitching on Modal H100 (standard or Lightning, 1 or N workers):
       uv run --project ml modal run ml/modal_stitch.py \
         --job-name altstadt_4x4_l8 --renders-job altstadt_4x4 \
         --min-qx -1 --max-qx 2 --min-qy -1 --max-qy 2 \
         --lightning 8step --workers 1
  3. Download stitched map & seam diagnostics:
       uv run --project ml modal volume get --force munich-pixel-vol \
         /stitch/altstadt_4x4_l8 data/stitch/altstadt_4x4_l8/out
"""

import io
import json
import math
import os
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal

APP_NAME = "munich-pixel-stitcher"
VOLUME_NAME = "munich-pixel-vol"
VOL_MOUNT = "/vol"

DEFAULT_LORA_PATH = (
    "/vol/runs/munich_qwen_edit_2511_r32_20261222_1719/"
    "munich_qwen_edit_2511_r32_20261222_1719.safetensors"
)

LIGHTNING_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LIGHTNING_WEIGHTS: dict[str, tuple[str, int]] = {
    "8step": ("Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", 8),
    "4step": ("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", 4),
}

SEED_PROMPT = (
    "Redraw this orthographic 3D aerial capture of Munich as <munich_pixel> "
    "crisp late-1990s isometric city-builder pixel art with clean outlines, "
    "flat cel-shaded colors, vibrant terracotta roofs, and warm stucco facades, "
    "preserving exact building, street, and landscape positions."
)

HALF_INFILL_PROMPTS: dict[str, str] = {
    "right": (
        "Convert the right half of this Munich orthographic image into <munich_pixel> "
        "isometric pixel art seamlessly matching the left half's style, palette, and outlines."
    ),
    "left": (
        "Convert the left half of this Munich orthographic image into <munich_pixel> "
        "isometric pixel art seamlessly matching the right half's style, palette, and outlines."
    ),
    "bottom": (
        "Convert the bottom half of this Munich orthographic image into <munich_pixel> "
        "isometric pixel art seamlessly matching the top half's style, palette, and outlines."
    ),
    "top": (
        "Convert the top half of this Munich orthographic image into <munich_pixel> "
        "isometric pixel art seamlessly matching the bottom half's style, palette, and outlines."
    ),
}

CORNER_LABELS: dict[tuple[int, int], str] = {
    (0, 0): "top-left",
    (1, 0): "top-right",
    (0, 1): "bottom-left",
    (1, 1): "bottom-right",
}

# Modal 2026 H100 SXM5 all-in rate (~$4.29/hr GPU + ~$0.57/hr 4 CPU + 48GB RAM)
H100_COST_PER_SEC = 4.86 / 3600.0

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# Identical container spec to modal_train.py / modal_eval.py so Modal hits the cached image.
stitch_image = (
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

orchestrator_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pillow", "numpy")
)

Coord = tuple[int, int]


@dataclass(frozen=True)
class WavefrontStep:
    window_tl: Coord
    targets: tuple[Coord, ...]
    context: tuple[Coord, ...]
    kind: str  # "seed_2x2" | "infill_1x2" | "infill_2x1" | "infill_1x1"


def _window_quadrants(tl: Coord) -> tuple[Coord, Coord, Coord, Coord]:
    wx, wy = tl
    return ((wx, wy), (wx + 1, wy), (wx, wy + 1), (wx + 1, wy + 1))


def _neighbors4(q: Coord) -> tuple[Coord, Coord, Coord, Coord]:
    x, y = q
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def _validate_step(
    targets: list[Coord],
    generated: set[Coord],
    allowed_window_cells: set[Coord] | None = None,
) -> WavefrontStep | None:
    tset = set(targets)
    if not tset or len(tset) != len(targets) or len(tset) > 4:
        return None
    if any(t in generated for t in tset):
        return None

    sorted_t = tuple(sorted(tset, key=lambda c: (c[1], c[0])))
    if len(sorted_t) == 1:
        kind = "infill_1x1"
    elif len(sorted_t) == 2:
        dx = abs(sorted_t[0][0] - sorted_t[1][0])
        dy = abs(sorted_t[0][1] - sorted_t[1][1])
        if dx == 0 and dy == 1:
            kind = "infill_1x2"
        elif dx == 1 and dy == 0:
            kind = "infill_2x1"
        else:
            return None
    elif len(sorted_t) == 4:
        kind = "seed_2x2"
    else:
        return None

    min_x = min(c[0] for c in sorted_t)
    max_x = max(c[0] for c in sorted_t)
    min_y = min(c[1] for c in sorted_t)
    max_y = max(c[1] for c in sorted_t)
    if max_x - min_x > 1 or max_y - min_y > 1:
        return None

    for wx in range(max_x - 1, min_x + 1):
        for wy in range(max_y - 1, min_y + 1):
            win = _window_quadrants((wx, wy))
            win_set = set(win)
            if allowed_window_cells is not None and not win_set.issubset(allowed_window_cells):
                continue
            ctx: list[Coord] = []
            ok = True
            for q in win:
                if q not in tset:
                    if q in generated:
                        ctx.append(q)
                    else:
                        ok = False
                        break
            if not ok:
                continue
            # Seam-free invariant: no target touches a generated cell outside this 2x2 window
            has_ext = any(
                n in generated and n not in win_set
                for t in sorted_t
                for n in _neighbors4(t)
            )
            if has_ext:
                continue
            return WavefrontStep(
                window_tl=(wx, wy),
                targets=sorted_t,
                context=tuple(sorted(ctx, key=lambda c: (c[1], c[0]))),
                kind=kind,
            )
    return None


def _conflicts_with_wave(step: WavefrontStep, wave_targets: set[Coord]) -> bool:
    """True if `step` overlaps or is 4-adjacent to any target already scheduled in this wave."""
    for t in step.targets:
        if t in wave_targets:
            return True
        for n in _neighbors4(t):
            if n in wave_targets:
                return True
    return False


def plan_waves(
    active_cells: set[Coord],
    initial_generated: set[Coord],
    available_renders: set[Coord] | None = None,
    seed_tl: Coord | None = None,
) -> tuple[list[list[WavefrontStep]], list[Coord]]:
    """Plan strictly seam-free parallel wavefront waves across `active_cells`.

    Every step within a wave depends ONLY on quadrants completed in earlier waves,
    and no two steps in the same wave overlap or share a 4-adjacent edge — so
    executing a wave concurrently across N GPUs preserves the exact seam-free
    invariant of `mp_core::rules::plan_rect`.

    When `seed_tl` is provided (e.g. `(0, 0)` for Marienplatz), the initial 2x2
    seed is anchored there and cells expand radially outward in all 4 directions,
    halving maximum wavefront depth and increasing early parallel wave width.
    """
    sim = set(initial_generated)
    if seed_tl is not None:
        sx, sy = seed_tl
        ordered_cells = sorted(
            active_cells,
            key=lambda c: (abs(c[0] - sx) + abs(c[1] - sy), c[1], c[0]),
        )
    else:
        ordered_cells = sorted(active_cells, key=lambda c: (c[1], c[0]))
    waves: list[list[WavefrontStep]] = []

    while True:
        wave: list[WavefrontStep] = []
        wave_targets: set[Coord] = set()

        def try_add(targets: list[Coord]) -> bool:
            step = _validate_step(targets, sim, available_renders)
            if step is None or _conflicts_with_wave(step, wave_targets):
                return False
            wave.append(step)
            wave_targets.update(step.targets)
            return True

        # Pass 1: 1x1 corners (3 context quadrants — highest coherence)
        for q in ordered_cells:
            if q not in sim and q not in wave_targets:
                try_add([q])

        # Pass 2: 2x1 horizontal and 1x2 vertical half-tile strips
        for q in ordered_cells:
            if q in sim or q in wave_targets:
                continue
            right = (q[0] + 1, q[1])
            if right in active_cells and right not in sim and right not in wave_targets:
                if try_add([q, right]):
                    continue
            down = (q[0], q[1] + 1)
            if down in active_cells and down not in sim and down not in wave_targets:
                try_add([q, down])

        # Pass 3: 2x2 seed block (only when no infill step is available)
        if not wave:
            candidates = ([seed_tl] if seed_tl is not None else []) + ordered_cells
            for q in candidates:
                block = list(_window_quadrants(q))
                if all(c in active_cells and c not in sim for c in block):
                    if try_add(block):
                        break

        if not wave:
            break
        sim.update(wave_targets)
        waves.append(wave)

    remaining = [q for q in ordered_cells if q not in sim]
    return waves, remaining


def plan_wavefront(
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    initial_generated: set[Coord],
) -> tuple[list[WavefrontStep], list[Coord]]:
    """Flattened sequential view of `plan_waves` for a rectangular grid."""
    active = {
        (qx, qy)
        for qy in range(min_qy, max_qy + 1)
        for qx in range(min_qx, max_qx + 1)
    }
    waves, remaining = plan_waves(active, initial_generated)
    return [step for wave in waves for step in wave], remaining


def prompt_for_step(step: WavefrontStep) -> str:
    if step.kind == "seed_2x2":
        return SEED_PROMPT
    wx, wy = step.window_tl
    local_targets = {(tx - wx, ty - wy) for tx, ty in step.targets}
    if step.kind == "infill_1x2":
        side = "right" if local_targets == {(1, 0), (1, 1)} else "left"
        return HALF_INFILL_PROMPTS[side]
    if step.kind == "infill_2x1":
        side = "bottom" if local_targets == {(0, 1), (1, 1)} else "top"
        return HALF_INFILL_PROMPTS[side]
    (lx, ly) = next(iter(local_targets))
    corner_name = CORNER_LABELS[(lx, ly)]
    return (
        f"Convert the {corner_name} quadrant of this Munich orthographic image into "
        "<munich_pixel> isometric pixel art seamlessly matching the surrounding "
        "pixel-art quadrants' style, palette, and outlines."
    )


def q_filename(q: Coord) -> str:
    return f"q_{q[0]}_{q[1]}.png"


def _make_lightning_scheduler():
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler.from_config(
        {
            "base_image_seq_len": 256,
            "base_shift": math.log(3),
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }
    )


def _load_stitch_pipeline(
    lora_path: str,
    lightning: str = "none",
    munich_lora_scale: float = 1.0,
    lightning_lora_scale: float = 1.0,
    fuse_lora: bool = True,
):
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.utils import logging as diffusers_logging

    diffusers_logging.set_verbosity_error()

    lora_file = Path(lora_path)
    if not lora_file.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_file}")

    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if lightning != "none":
        if lightning not in LIGHTNING_WEIGHTS:
            raise ValueError(f"Unsupported lightning mode: {lightning!r}")
        kwargs["scheduler"] = _make_lightning_scheduler()

    t0 = time.perf_counter()
    print(f"Loading Qwen/Qwen-Image-Edit-2511 (lightning={lightning}, fuse={fuse_lora})...")
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        **kwargs,
    ).to("cuda")

    if lightning == "none":
        pipe.load_lora_weights(
            str(lora_file.parent),
            weight_name=lora_file.name,
            adapter_name="munich",
        )
        pipe.set_adapters(["munich"], adapter_weights=[munich_lora_scale])
        if fuse_lora:
            pipe.fuse_lora(adapter_names=["munich"], lora_scale=1.0)
            pipe.unload_lora_weights()
    else:
        weight_name, _ = LIGHTNING_WEIGHTS[lightning]
        print(f"Loading Lightning LoRA: {LIGHTNING_REPO}/{weight_name}")
        pipe.load_lora_weights(
            LIGHTNING_REPO,
            weight_name=weight_name,
            adapter_name="lightning",
        )
        pipe.load_lora_weights(
            str(lora_file.parent),
            weight_name=lora_file.name,
            adapter_name="munich",
        )
        pipe.set_adapters(
            ["lightning", "munich"],
            adapter_weights=[lightning_lora_scale, munich_lora_scale],
        )
        if fuse_lora:
            pipe.fuse_lora(adapter_names=["lightning", "munich"], lora_scale=1.0)
            pipe.unload_lora_weights()

    pipe.set_progress_bar_config(disable=True)
    print(f"Pipeline ready in {time.perf_counter() - t0:.1f}s")
    return pipe


@app.cls(
    image=stitch_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=3600,
    scaledown_window=180,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={VOL_MOUNT: vol},
)
class StitchWorker:
    lora_path: str = modal.parameter(default=DEFAULT_LORA_PATH)
    lightning: str = modal.parameter(default="none")
    munich_lora_scale: str = modal.parameter(default="1.0")
    lightning_lora_scale: str = modal.parameter(default="1.0")
    fuse_lora: bool = modal.parameter(default=True)

    @modal.enter()
    def setup(self) -> None:
        vol.reload()
        self.pipe = _load_stitch_pipeline(
            lora_path=self.lora_path,
            lightning=self.lightning,
            munich_lora_scale=float(self.munich_lora_scale),
            lightning_lora_scale=float(self.lightning_lora_scale),
            fuse_lora=self.fuse_lora,
        )

    @modal.method()
    def infer_tile(
        self,
        comp_bytes: bytes,
        prompt: str,
        steps: int,
        guidance_scale: float,
        seed: int,
    ) -> tuple[bytes, float]:
        import torch
        from PIL import Image

        comp = Image.open(io.BytesIO(comp_bytes)).convert("RGB")
        gen = torch.Generator(device="cuda").manual_seed(seed)

        t0 = time.perf_counter()
        pipe_kwargs: dict[str, Any] = {
            "image": [comp],
            "prompt": prompt,
            "negative_prompt": " " if self.lightning != "none" else "",
            "num_inference_steps": steps,
            "true_cfg_scale": guidance_scale,
            "height": 1024,
            "width": 1024,
            "generator": gen,
        }
        if self.lightning != "none":
            pipe_kwargs["guidance_scale"] = 1.0

        out_img = self.pipe(**pipe_kwargs).images[0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        buf = io.BytesIO()
        out_img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), elapsed


def _compute_seam_report_from_quads(
    quads_dir: Path,
    active_cells: set[Coord],
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact 1px seam vs interior L1 ratios streaming 2 quadrant rows at a time (O(row) RAM)."""
    import numpy as np
    from PIL import Image

    cols = max_qx - min_qx + 1
    rows = max_qy - min_qy + 1

    v_diffs: list[list[float]] = [[] for _ in range(max(cols - 1, 0))]
    v_refs: list[list[float]] = [[] for _ in range(max(cols - 1, 0))]
    h_diffs: list[list[float]] = [[] for _ in range(max(rows - 1, 0))]
    h_refs: list[list[float]] = [[] for _ in range(max(rows - 1, 0))]

    prev_row: dict[int, np.ndarray] = {}
    for r in range(rows):
        qy = min_qy + r
        cur_row: dict[int, np.ndarray] = {}
        for c in range(cols):
            qx = min_qx + c
            if (qx, qy) in active_cells:
                cur_row[c] = np.asarray(
                    Image.open(quads_dir / q_filename((qx, qy))).convert("RGB"),
                    dtype=np.float32,
                )
        for c in range(1, cols):
            if (c - 1) in cur_row and c in cur_row:
                left = cur_row[c - 1]
                right = cur_row[c]
                sd = float(np.mean(np.abs(right[:, 0, :] - left[:, -1, :])))
                rd = 0.5 * (
                    float(np.mean(np.abs(left[:, -1, :] - left[:, -2, :])))
                    + float(np.mean(np.abs(right[:, 1, :] - right[:, 0, :])))
                )
                v_diffs[c - 1].append(sd)
                v_refs[c - 1].append(rd)
        if r > 0:
            for c in range(cols):
                if c in prev_row and c in cur_row:
                    top = prev_row[c]
                    bot = cur_row[c]
                    sd = float(np.mean(np.abs(bot[0, :, :] - top[-1, :, :])))
                    rd = 0.5 * (
                        float(np.mean(np.abs(top[-1, :, :] - top[-2, :, :])))
                        + float(np.mean(np.abs(bot[1, :, :] - bot[0, :, :])))
                    )
                    h_diffs[r - 1].append(sd)
                    h_refs[r - 1].append(rd)
        prev_row = cur_row

    seam_metrics: list[dict[str, Any]] = []
    for c in range(1, cols):
        if v_diffs[c - 1]:
            sd = sum(v_diffs[c - 1]) / len(v_diffs[c - 1])
            rd = sum(v_refs[c - 1]) / len(v_refs[c - 1])
            seam_metrics.append(
                {
                    "axis": "vertical",
                    "coord_px": c * 512,
                    "seam_l1": round(sd, 3),
                    "interior_l1": round(rd, 3),
                    "ratio": round(sd / (rd + 1e-6), 3),
                }
            )
    for r in range(1, rows):
        if h_diffs[r - 1]:
            sd = sum(h_diffs[r - 1]) / len(h_diffs[r - 1])
            rd = sum(h_refs[r - 1]) / len(h_refs[r - 1])
            seam_metrics.append(
                {
                    "axis": "horizontal",
                    "coord_px": r * 512,
                    "seam_l1": round(sd, 3),
                    "interior_l1": round(rd, 3),
                    "ratio": round(sd / (rd + 1e-6), 3),
                }
            )

    mean_ratio = round(
        sum(m["ratio"] for m in seam_metrics) / max(len(seam_metrics), 1), 3
    )
    return seam_metrics, mean_ratio


def _build_overview_from_quads(
    src_dir: Path,
    active_cells: set[Coord],
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    out_path: Path,
    max_dim: int = 4096,
) -> tuple[int, int]:
    """Assemble a crisp downscaled overview PNG without ever allocating the full gigapixel canvas."""
    from PIL import Image

    cols = max_qx - min_qx + 1
    rows = max_qy - min_qy + 1
    thumb_px = min(512, max(16, max_dim // max(cols, rows)))
    ov = Image.new("RGB", (cols * thumb_px, rows * thumb_px), (18, 22, 28))
    for q in active_cells:
        ox = (q[0] - min_qx) * thumb_px
        oy = (q[1] - min_qy) * thumb_px
        im = Image.open(src_dir / q_filename(q)).convert("RGB")
        if im.size != (thumb_px, thumb_px):
            im = im.resize((thumb_px, thumb_px), Image.LANCZOS)
        ov.paste(im, (ox, oy))
    ov.save(out_path)
    return ov.size


@app.function(
    image=orchestrator_image,
    cpu=4,
    memory=8192,
    timeout=86400,
    volumes={VOL_MOUNT: vol},
)
def run_stitch(
    job_name: str,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    renders_job: str = "",
    mask_cells: list[list[int]] | None = None,
    seed_qx: int | None = None,
    seed_qy: int | None = None,
    lora_path: str = DEFAULT_LORA_PATH,
    lightning: str = "none",
    munich_lora_scale: float = 1.0,
    lightning_lora_scale: float = 1.0,
    fuse_lora: bool = True,
    steps: int = 0,
    guidance_scale: float = -1.0,
    seed: int = 42,
    workers: int = 1,
    resume: bool = True,
    save_step_debug: bool | None = None,
    save_full_png: bool | None = None,
    pack_quadrants_tar: bool | None = None,
    commit_every: int = 10,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageDraw

    vol.reload()
    job_dir = Path(VOL_MOUNT) / "stitch" / job_name
    renders_base = (
        Path(VOL_MOUNT) / "stitch" / renders_job
        if renders_job
        else job_dir
    )
    renders_dir = renders_base / "renders"
    quads_dir = job_dir / "quadrants"
    steps_dir = job_dir / "steps"
    quads_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    # Auto-extract renders.tar if uploaded as a single archive for speed
    renders_tar = renders_base / "renders.tar"
    if renders_tar.exists() and not any(renders_dir.glob("q_*_*.png")):
        t_tar = time.perf_counter()
        print(f"Extracting {renders_tar} -> {renders_dir} ...")
        with tarfile.open(renders_tar, "r") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".png"):
                    fname = Path(member.name).name
                    if fname.startswith("q_"):
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            (renders_dir / fname).write_bytes(src_f.read())
        vol.commit()
        print(f"Extracted renders.tar in {time.perf_counter() - t_tar:.1f}s")

    # Resolve defaults based on Lightning mode & grid size
    if steps <= 0:
        steps = LIGHTNING_WEIGHTS[lightning][1] if lightning != "none" else 25
    if guidance_scale < 0:
        guidance_scale = 1.0 if lightning != "none" else 4.0

    # Determine active cells (either explicit polygon mask or full rectangle)
    if mask_cells is not None:
        active_cells: set[Coord] = {(int(c[0]), int(c[1])) for c in mask_cells}
    else:
        active_cells = {
            (qx, qy)
            for qy in range(min_qy, max_qy + 1)
            for qx in range(min_qx, max_qx + 1)
        }

    is_small = len(active_cells) <= 64
    if save_step_debug is None:
        save_step_debug = is_small
    if save_full_png is None:
        save_full_png = is_small
    if pack_quadrants_tar is None:
        pack_quadrants_tar = not is_small

    if save_step_debug:
        steps_dir.mkdir(parents=True, exist_ok=True)

    # Check available 3D render quadrants
    available_renders: set[Coord] = set()
    for p in renders_dir.glob("q_*_*.png"):
        parts = p.stem.split("_")
        if len(parts) == 3:
            try:
                available_renders.add((int(parts[1]), int(parts[2])))
            except ValueError:
                pass

    missing_renders = sorted(active_cells - available_renders)
    if missing_renders:
        raise FileNotFoundError(
            f"Missing {len(missing_renders)} 3D render quadrant(s) in {renders_dir}, e.g. {missing_renders[:5]}"
        )

    existing_generated: set[Coord] = set()
    if resume:
        for q in active_cells:
            if (quads_dir / q_filename(q)).exists():
                existing_generated.add(q)

    seed_tl = (seed_qx, seed_qy) if (seed_qx is not None and seed_qy is not None) else None
    waves, remaining = plan_waves(active_cells, existing_generated, available_renders, seed_tl=seed_tl)
    if remaining:
        raise RuntimeError(f"Wavefront planner could not cover quadrants: {remaining[:10]}")

    total_steps = sum(len(w) for w in waves)
    max_wave_width = max((len(w) for w in waves), default=0)
    effective_workers = max(1, min(workers, max_wave_width or 1))

    print(
        f"=== Munich Pixel Stitcher: {job_name} ===\n"
        f"  Grid       : qx=[{min_qx}..{max_qx}] x qy=[{min_qy}..{max_qy}] "
        f"({len(active_cells)} active quads, seed_tl={seed_tl})\n"
        f"  Renders    : {renders_dir}\n"
        f"  Existing   : {len(existing_generated)} quadrant(s)\n"
        f"  Plan       : {total_steps} step(s) across {len(waves)} wave(s) "
        f"(max wave width={max_wave_width}, workers={effective_workers})\n"
        f"  Config     : lightning={lightning}, steps={steps}, true_cfg={guidance_scale}, "
        f"fuse={fuse_lora}, debug={save_step_debug}, full_png={save_full_png}, tar={pack_quadrants_tar}"
    )

    wall_t0 = time.perf_counter()
    gpu_seconds_total = 0.0
    step_counter = 0

    if waves:
        worker_cls = StitchWorker.with_options(max_containers=effective_workers)
        worker = worker_cls(
            lora_path=lora_path,
            lightning=lightning,
            munich_lora_scale=str(munich_lora_scale),
            lightning_lora_scale=str(lightning_lora_scale),
            fuse_lora=fuse_lora,
        )

        def _prep_step(item: tuple[int, WavefrontStep, int]) -> tuple[bytes, str, int, float, int]:
            s_num, step, s_seed = item
            wx, wy = step.window_tl
            comp = Image.new("RGB", (1024, 1024))
            for q in _window_quadrants(step.window_tl):
                lx = (q[0] - wx) * 512
                ly = (q[1] - wy) * 512
                src_path = (
                    quads_dir / q_filename(q)
                    if q in step.context
                    else renders_dir / q_filename(q)
                )
                tile_im = Image.open(src_path).convert("RGB")
                if tile_im.size != (512, 512):
                    tile_im = tile_im.resize((512, 512), Image.LANCZOS)
                comp.paste(tile_im, (lx, ly))

            if save_step_debug:
                comp.save(steps_dir / f"step_{s_num:04d}_{step.kind}_in.png", compress_level=1)

            buf = io.BytesIO()
            comp.save(buf, format="PNG", compress_level=1)
            return (buf.getvalue(), prompt_for_step(step), steps, guidance_scale, s_seed)

        def _save_step(item: tuple[tuple[int, WavefrontStep, int], tuple[bytes, float]]) -> float:
            (s_num, step, _s_seed), (out_bytes, gpu_s) = item
            out_img = Image.open(io.BytesIO(out_bytes)).convert("RGB")
            if save_step_debug:
                out_img.save(steps_dir / f"step_{s_num:04d}_{step.kind}_out.png", compress_level=1)

            wx, wy = step.window_tl
            for tq in step.targets:
                lx = (tq[0] - wx) * 512
                ly = (tq[1] - wy) * 512
                crop = out_img.crop((lx, ly, lx + 512, ly + 512))
                crop.save(quads_dir / q_filename(tq), compress_level=1)
            return gpu_s

        with ThreadPoolExecutor(max_workers=4) as io_pool:
            for w_idx, wave in enumerate(waves, start=1):
                wave_t0 = time.perf_counter()
                step_meta: list[tuple[int, WavefrontStep, int]] = []
                for step in wave:
                    step_counter += 1
                    step_meta.append((step_counter, step, seed + step_counter - 1))

                call_args = list(io_pool.map(_prep_step, step_meta))

                if effective_workers == 1 or len(call_args) == 1:
                    results = [worker.infer_tile.remote(*args) for args in call_args]
                else:
                    results = list(worker.infer_tile.starmap(call_args))

                for gpu_s in io_pool.map(_save_step, zip(step_meta, results)):
                    gpu_seconds_total += gpu_s

                committed = False
                if commit_every <= 1 or w_idx == 1 or w_idx % commit_every == 0 or w_idx == len(waves):
                    vol.commit()
                    committed = True

                elapsed_wall = time.perf_counter() - wall_t0
                pct = 100.0 * step_counter / max(total_steps, 1)
                eta_m = (
                    (elapsed_wall / max(step_counter, 1)) * (total_steps - step_counter) / 60.0
                )
                print(
                    f"Wave {w_idx}/{len(waves)} ({len(wave)} step(s)) in "
                    f"{time.perf_counter() - wave_t0:.1f}s wall"
                    f"{' [committed]' if committed else ''} | "
                    f"progress {step_counter}/{total_steps} ({pct:.1f}%) | "
                    f"GPU={gpu_seconds_total:.1f}s (~${gpu_seconds_total * H100_COST_PER_SEC:.2f}) | "
                    f"ETA {eta_m:.1f}m",
                    flush=True,
                )

    wall_seconds = time.perf_counter() - wall_t0
    cols = max_qx - min_qx + 1
    rows = max_qy - min_qy + 1

    print("Computing streaming seam report across all quadrants...")
    seam_metrics, mean_seam_ratio = _compute_seam_report_from_quads(
        quads_dir, active_cells, min_qx, max_qx, min_qy, max_qy
    )

    print("Building downscaled city overview PNGs...")
    ov_size = _build_overview_from_quads(
        quads_dir, active_cells, min_qx, max_qx, min_qy, max_qy, job_dir / "overview_pixel.png"
    )
    _build_overview_from_quads(
        renders_dir, active_cells, min_qx, max_qx, min_qy, max_qy, job_dir / "overview_3d.png"
    )

    if save_full_png:
        stitched_px = Image.new("RGB", (cols * 512, rows * 512), (18, 22, 28))
        stitched_3d = Image.new("RGB", (cols * 512, rows * 512), (18, 22, 28))
        for q in active_cells:
            ox = (q[0] - min_qx) * 512
            oy = (q[1] - min_qy) * 512
            stitched_px.paste(Image.open(quads_dir / q_filename(q)).convert("RGB"), (ox, oy))
            stitched_3d.paste(Image.open(renders_dir / q_filename(q)).convert("RGB"), (ox, oy))

        stitched_px.save(job_dir / "stitched_pixel.png")
        stitched_3d.save(job_dir / "stitched_3d.png")

        diag = stitched_px.copy()
        draw = ImageDraw.Draw(diag)
        for c in range(1, cols):
            draw.line([(c * 512, 0), (c * 512, rows * 512)], fill=(255, 80, 120), width=1)
        for r in range(1, rows):
            draw.line([(0, r * 512), (cols * 512, r * 512)], fill=(255, 80, 120), width=1)
        diag.save(job_dir / "stitched_pixel_grid_overlay.png")

    if pack_quadrants_tar:
        t_pack = time.perf_counter()
        tar_path = job_dir / "quadrants.tar"
        print(f"Packing {len(active_cells)} quadrants -> {tar_path} ...")
        with tarfile.open(tar_path, "w") as tf:
            for q in sorted(active_cells, key=lambda c: (c[1], c[0])):
                qp = quads_dir / q_filename(q)
                tf.add(qp, arcname=q_filename(q))
        print(f"Packed quadrants.tar in {time.perf_counter() - t_pack:.1f}s")

    avg_gpu_s = gpu_seconds_total / max(total_steps, 1)
    est_cost_usd = gpu_seconds_total * H100_COST_PER_SEC
    report = {
        "job_name": job_name,
        "bounds": {"min_qx": min_qx, "max_qx": max_qx, "min_qy": min_qy, "max_qy": max_qy},
        "active_quads": len(active_cells),
        "size_px": [cols * 512, rows * 512],
        "overview_size_px": list(ov_size),
        "seed_tl": list(seed_tl) if seed_tl is not None else None,
        "lora_path": lora_path,
        "lightning": lightning,
        "munich_lora_scale": munich_lora_scale,
        "lightning_lora_scale": lightning_lora_scale,
        "fuse_lora": fuse_lora,
        "waves_executed": len(waves),
        "steps_executed": total_steps,
        "workers": effective_workers,
        "inference_steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "wall_seconds": round(wall_seconds, 2),
        "gpu_seconds": round(gpu_seconds_total, 2),
        "avg_gpu_sec_per_call": round(avg_gpu_s, 2),
        "est_gpu_cost_usd": round(est_cost_usd, 4),
        "mean_seam_ratio": mean_seam_ratio,
        "seams": seam_metrics,
    }
    (job_dir / "seam_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    print(
        f"Stitch complete! mean_seam_ratio={mean_seam_ratio} | "
        f"avg={avg_gpu_s:.2f}s/call | total_gpu={gpu_seconds_total:.1f}s (~${est_cost_usd:.3f})"
    )
    return report


@app.local_entrypoint()
def main(
    job_name: str,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    renders_job: str = "",
    mask_json: str = "",
    seed_qx: int = 999999,
    seed_qy: int = 999999,
    lora_path: str = DEFAULT_LORA_PATH,
    lightning: str = "none",
    munich_lora_scale: float = 1.0,
    lightning_lora_scale: float = 1.0,
    fuse_lora: bool = True,
    steps: int = 0,
    guidance_scale: float = -1.0,
    seed: int = 42,
    workers: int = 1,
    resume: bool = True,
    save_step_debug: str = "auto",
    save_full_png: str = "auto",
    pack_tar: str = "auto",
    commit_every: int = 10,
    spawn: bool = False,
) -> None:
    def _parse_tri(val: str) -> bool | None:
        v = val.strip().lower()
        if v == "auto":
            return None
        return v in ("1", "true", "yes")

    mask_cells = None
    if mask_json:
        mask_cells = json.loads(Path(mask_json).read_text(encoding="utf-8"))

    call_kwargs = dict(
        job_name=job_name,
        min_qx=min_qx,
        max_qx=max_qx,
        min_qy=min_qy,
        max_qy=max_qy,
        renders_job=renders_job,
        mask_cells=mask_cells,
        seed_qx=None if seed_qx == 999999 else seed_qx,
        seed_qy=None if seed_qy == 999999 else seed_qy,
        lora_path=lora_path,
        lightning=lightning,
        munich_lora_scale=munich_lora_scale,
        lightning_lora_scale=lightning_lora_scale,
        fuse_lora=fuse_lora,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        workers=workers,
        resume=resume,
        save_step_debug=_parse_tri(save_step_debug),
        save_full_png=_parse_tri(save_full_png),
        pack_quadrants_tar=_parse_tri(pack_tar),
        commit_every=commit_every,
    )

    if spawn:
        fc = run_stitch.spawn(**call_kwargs)
        print(f"Spawned detached run_stitch: call_id={fc.object_id}")
        return

    report = run_stitch.remote(**call_kwargs)
    print(json.dumps(report, indent=2))
    print(
        f"Download overview + report + quadrants.tar with:\n"
        f"  uv run --project ml modal volume get --force {VOLUME_NAME} "
        f"/stitch/{job_name}/overview_pixel.png data/stitch/{job_name}/out/overview_pixel.png\n"
        f"  uv run --project ml modal volume get --force {VOLUME_NAME} "
        f"/stitch/{job_name}/seam_report.json data/stitch/{job_name}/out/seam_report.json\n"
        f"  uv run --project ml modal volume get --force {VOLUME_NAME} "
        f"/stitch/{job_name}/quadrants.tar data/stitch/{job_name}/out/quadrants.tar"
    )

