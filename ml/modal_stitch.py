#!/usr/bin/env python3
"""Phase 5 Seamless Multi-Tile Stitching Engine on Modal H100.

Runs our trained Munich Pixel Qwen-Image-Edit-2511 LoRA across a rectangular
quadrant grid `[min_qx..=max_qx] x [min_qy..=max_qy]` using the exact seam-free
wavefront planner from `crates/mp-core/src/rules.rs`:

  1. Seed 2x2 (1024x1024) in an ungenerated corner (or start from locked hero quadrants).
  2. Expand outward with strictly seam-free infill windows:
       - 1x1 corners (3 context quadrants, 1 target quadrant)
       - 1x2 / 2x1 half-tile strips (2 context quadrants, 2 target quadrants)
  3. Extract only the newly generated target quadrant(s) per step, measure exact
     pixel-seam boundary gradients, and assemble the full stitched map.

Quick start:
  1. Upload 512x512 3D render quadrants to Modal Volume:
       uv run --project ml modal volume put munich-pixel-vol \
         data/stitch/altstadt_4x4/renders /stitch/altstadt_4x4/renders
  2. Run seamless stitching on Modal H100:
       uv run --project ml modal run ml/modal_stitch.py \
         --job-name altstadt_4x4 --min-qx -1 --max-qx 2 --min-qy -1 --max-qy 2
  3. Download stitched map & seam diagnostics:
       uv run --project ml modal volume get --force munich-pixel-vol \
         /stitch/altstadt_4x4 data/stitch/altstadt_4x4/out
"""

from __future__ import annotations

import json
import os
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


def _validate_step(targets: list[Coord], generated: set[Coord]) -> WavefrontStep | None:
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


def plan_wavefront(
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    initial_generated: set[Coord],
) -> tuple[list[WavefrontStep], list[Coord]]:
    """Exact Python mirror of `mp_core::rules::plan_rect`."""
    sim = set(initial_generated)
    steps: list[WavefrontStep] = []
    rect_cells = [
        (qx, qy)
        for qy in range(min_qy, max_qy + 1)
        for qx in range(min_qx, max_qx + 1)
    ]

    def try_commit(targets: list[Coord]) -> bool:
        step = _validate_step(targets, sim)
        if step is None:
            return False
        sim.update(step.targets)
        steps.append(step)
        return True

    while True:
        progressed = False
        # Pass 1: 1x1 corners (3 context quadrants — highest coherence)
        for q in rect_cells:
            if q not in sim and try_commit([q]):
                progressed = True
        if progressed:
            continue

        # Pass 2: 2x1 horizontal and 1x2 vertical half-tile strips
        for q in rect_cells:
            if q in sim:
                continue
            right = (q[0] + 1, q[1])
            if right[0] <= max_qx and right not in sim and try_commit([q, right]):
                progressed = True
                break
            down = (q[0], q[1] + 1)
            if down[1] <= max_qy and down not in sim and try_commit([q, down]):
                progressed = True
                break
        if progressed:
            continue

        # Pass 3: 2x2 seed block
        for q in rect_cells:
            if q[0] + 1 > max_qx or q[1] + 1 > max_qy:
                continue
            block = list(_window_quadrants(q))
            if all(c not in sim for c in block) and try_commit(block):
                progressed = True
                break
        if not progressed:
            break

    remaining = [q for q in rect_cells if q not in sim]
    return steps, remaining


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
    # infill_1x1 (3 context quadrants + 1 target corner)
    (lx, ly) = next(iter(local_targets))
    corner_name = CORNER_LABELS[(lx, ly)]
    return (
        f"Convert the {corner_name} quadrant of this Munich orthographic image into "
        "<munich_pixel> isometric pixel art seamlessly matching the surrounding "
        "pixel-art quadrants' style, palette, and outlines."
    )


def q_filename(q: Coord) -> str:
    return f"q_{q[0]}_{q[1]}.png"


@app.function(
    image=stitch_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def run_stitch(
    job_name: str,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    lora_path: str = DEFAULT_LORA_PATH,
    steps: int = 25,
    guidance_scale: float = 4.0,
    seed: int = 42,
    resume: bool = True,
) -> str:
    import numpy as np
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image, ImageDraw

    vol.reload()
    job_dir = Path(VOL_MOUNT) / "stitch" / job_name
    renders_dir = job_dir / "renders"
    quads_dir = job_dir / "quadrants"
    steps_dir = job_dir / "steps"
    quads_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    # Verify all 3D render quadrants exist
    missing_renders = []
    for qy in range(min_qy, max_qy + 1):
        for qx in range(min_qx, max_qx + 1):
            p = renders_dir / q_filename((qx, qy))
            if not p.exists():
                missing_renders.append(str(p))
    if missing_renders:
        raise FileNotFoundError(
            f"Missing {len(missing_renders)} 3D render quadrant(s), e.g. {missing_renders[:3]}"
        )

    existing_generated: set[Coord] = set()
    if resume:
        for qy in range(min_qy, max_qy + 1):
            for qx in range(min_qx, max_qx + 1):
                if (quads_dir / q_filename((qx, qy))).exists():
                    existing_generated.add((qx, qy))

    plan, remaining = plan_wavefront(min_qx, max_qx, min_qy, max_qy, existing_generated)
    if remaining:
        raise RuntimeError(f"Wavefront planner could not cover quadrants: {remaining}")

    print(
        f"=== Munich Pixel Phase 5 Stitcher: {job_name} ===\n"
        f"  Grid      : qx=[{min_qx}..{max_qx}] x qy=[{min_qy}..{max_qy}] "
        f"({(max_qx - min_qx + 1) * 512}x{(max_qy - min_qy + 1) * 512} px)\n"
        f"  Existing  : {len(existing_generated)} quadrant(s)\n"
        f"  Planned   : {len(plan)} seam-free step(s)\n"
        f"  LoRA      : {lora_path}"
    )

    if plan:
        lora_file = Path(lora_path)
        if not lora_file.exists():
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_file}")

        print(f"Loading Qwen/Qwen-Image-Edit-2511 from cache ({os.environ['HF_HOME']})...")
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            "Qwen/Qwen-Image-Edit-2511",
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)

        for idx, step in enumerate(plan, start=1):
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

            prompt = prompt_for_step(step)
            step_seed = seed + idx - 1
            print(
                f"[{idx}/{len(plan)}] {step.kind} win=({wx},{wy}) "
                f"targets={list(step.targets)} ctx={len(step.context)} seed={step_seed}"
            )
            comp.save(steps_dir / f"step_{idx:03d}_{step.kind}_in.png")

            gen = torch.Generator(device="cuda").manual_seed(step_seed)
            out_img = pipe(
                image=[comp],
                prompt=prompt,
                negative_prompt="",
                num_inference_steps=steps,
                true_cfg_scale=guidance_scale,
                height=1024,
                width=1024,
                generator=gen,
            ).images[0]
            out_img.save(steps_dir / f"step_{idx:03d}_{step.kind}_out.png")

            # Extract ONLY the newly generated target quadrant(s) so locked context never drifts
            for tq in step.targets:
                lx = (tq[0] - wx) * 512
                ly = (tq[1] - wy) * 512
                crop = out_img.crop((lx, ly, lx + 512, ly + 512))
                crop.save(quads_dir / q_filename(tq))

            vol.commit()

    # Assemble full stitched pixel & 3D maps (raw zero-feathering hard cut)
    cols = max_qx - min_qx + 1
    rows = max_qy - min_qy + 1
    stitched_px = Image.new("RGB", (cols * 512, rows * 512))
    stitched_3d = Image.new("RGB", (cols * 512, rows * 512))
    for qy in range(min_qy, max_qy + 1):
        for qx in range(min_qx, max_qx + 1):
            ox = (qx - min_qx) * 512
            oy = (qy - min_qy) * 512
            stitched_px.paste(Image.open(quads_dir / q_filename((qx, qy))).convert("RGB"), (ox, oy))
            stitched_3d.paste(Image.open(renders_dir / q_filename((qx, qy))).convert("RGB"), (ox, oy))

    stitched_px.save(job_dir / "stitched_pixel.png")
    stitched_3d.save(job_dir / "stitched_3d.png")

    # Compute exact seam discontinuity ratio along every internal 512px quadrant boundary
    arr = np.asarray(stitched_px, dtype=np.float32)
    seam_metrics: list[dict[str, Any]] = []
    for c in range(1, cols):
        x = c * 512
        seam_diff = float(np.mean(np.abs(arr[:, x, :] - arr[:, x - 1, :])))
        ref_diff = float(
            0.5 * (
                np.mean(np.abs(arr[:, x - 1, :] - arr[:, x - 2, :]))
                + np.mean(np.abs(arr[:, x + 1, :] - arr[:, x, :]))
            )
        )
        seam_metrics.append(
            {
                "axis": "vertical",
                "coord_px": x,
                "seam_l1": round(seam_diff, 3),
                "interior_l1": round(ref_diff, 3),
                "ratio": round(seam_diff / (ref_diff + 1e-6), 3),
            }
        )
    for r in range(1, rows):
        y = r * 512
        seam_diff = float(np.mean(np.abs(arr[y, :, :] - arr[y - 1, :, :])))
        ref_diff = float(
            0.5 * (
                np.mean(np.abs(arr[y - 1, :, :] - arr[y - 2, :, :]))
                + np.mean(np.abs(arr[y + 1, :, :] - arr[y, :, :]))
            )
        )
        seam_metrics.append(
            {
                "axis": "horizontal",
                "coord_px": y,
                "seam_l1": round(seam_diff, 3),
                "interior_l1": round(ref_diff, 3),
                "ratio": round(seam_diff / (ref_diff + 1e-6), 3),
            }
        )

    # Diagnostic grid overlay showing exact quadrant boundaries
    diag = stitched_px.copy()
    draw = ImageDraw.Draw(diag)
    for c in range(1, cols):
        draw.line([(c * 512, 0), (c * 512, rows * 512)], fill=(255, 80, 120), width=1)
    for r in range(1, rows):
        draw.line([(0, r * 512), (cols * 512, r * 512)], fill=(255, 80, 120), width=1)
    diag.save(job_dir / "stitched_pixel_grid_overlay.png")

    report = {
        "job_name": job_name,
        "bounds": {"min_qx": min_qx, "max_qx": max_qx, "min_qy": min_qy, "max_qy": max_qy},
        "size_px": [cols * 512, rows * 512],
        "lora_path": lora_path,
        "steps_executed": len(plan),
        "inference_steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "mean_seam_ratio": round(
            sum(m["ratio"] for m in seam_metrics) / max(len(seam_metrics), 1), 3
        ),
        "seams": seam_metrics,
    }
    (job_dir / "seam_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    print(f"Stitch complete! Mean seam gradient ratio = {report['mean_seam_ratio']} (1.00 = invisible seam)")
    return str(job_dir)


@app.local_entrypoint()
def main(
    job_name: str,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    lora_path: str = DEFAULT_LORA_PATH,
    steps: int = 25,
    guidance_scale: float = 4.0,
    seed: int = 42,
    resume: bool = True,
) -> None:
    out_dir = run_stitch.remote(
        job_name=job_name,
        min_qx=min_qx,
        max_qx=max_qx,
        min_qy=min_qy,
        max_qy=max_qy,
        lora_path=lora_path,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        resume=resume,
    )
    print(f"Finished! Artifacts on Modal Volume '{VOLUME_NAME}' at: {out_dir}")
    print(f"Download with:\n  uv run --project ml modal volume get --force {VOLUME_NAME} /stitch/{job_name} data/stitch/{job_name}/out")
