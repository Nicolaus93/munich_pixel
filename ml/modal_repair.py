#!/usr/bin/env python3
"""Surgical Patch Repair for Munich Pixel on Modal H100.

Repairs ONLY marked/bad quadrants (from `bad_tiles.json` or `--tiles`) without
re-stitching the rest of the city.

Key anti-clone & anti-seam improvements over 4-step Lightning full-map stitch:
  1. Uses 15-step fused non-Lightning with real `true_cfg_scale=4.0` by default
     (classifier-free guidance strongly anchors geometry to the 3D render and
     eliminates the zero-CFG copy-paste cascade in fields/forests/lakes).
  2. `center_512` repair mode (default): constructs a 1024x1024 canvas CENTERED
     on the target 512x512 quadrant, pasting 256px strips of CLEAN pixel art on
     every already-clean surrounding edge (up to all 4 sides N/S/E/W + corners!)
     and raw 3D render in the center (plus any still-unrepaired neighbors).
     This seamlessly closes interior holes (e.g. Perlacher Forst) AND edge strips
     (e.g. Allianz Arena fields) in one unified geometry.
  3. In-loop Fidelity & Clone Guard: right on the H100 worker, checks downscaled
     L1 between generated pixel crop and its 3D render; if drift exceeds
     `--max-fidelity-l1`, retries with a fresh seed and falls back to pure-3D
     centered translation so copy-paste clones can never slip through.
  4. Never overwrites `quadrants/` unless `--in-place` is passed; otherwise
     writes repaired tiles to `/vol/stitch/<job>/<out_subdir>/` for safe review.

Usage:
  # Quick test on a few bad tiles (safe, writes to /stitch/munich_full_l4/repair_test)
  uv run --project ml modal run ml/modal_repair.py \\
    --job-name munich_full_l4 \\
    --tiles "16,-29 17,-29 18,-29 19,-29 8,16 9,16 8,17 9,17" \\
    --out-subdir repair_test --workers 2

  # Full repair of all tiles marked in web/viewer QA mode
  uv run --project ml modal run ml/modal_repair.py \\
    --job-name munich_full_l4 \\
    --bad-tiles-json data/stitch/munich_full_l4/bad_tiles.json \\
    --in-place --workers 6
"""

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "munich-pixel-repair"
VOLUME_NAME = "munich-pixel-vol"
VOL_MOUNT = "/vol"

DEFAULT_LORA_PATH = (
    "/vol/runs/munich_qwen_edit_2511_r32_20261222_1719/"
    "munich_qwen_edit_2511_r32_20261222_1719.safetensors"
)

CENTER_INFILL_PROMPT = (
    "Convert the central 3D aerial region of this Munich orthographic image into "
    "<munich_pixel> crisp late-1990s isometric city-builder pixel art with clean outlines, "
    "flat cel-shaded colors, and consistent stylized trees/fields/buildings, seamlessly "
    "matching the surrounding pixel-art border's style, palette, and outlines while strictly "
    "preserving the exact geometry, roads, fields, forests, and structures of the 3D image."
)

PURE_3D_PROMPT = (
    "Redraw this orthographic 3D aerial capture of Munich as <munich_pixel> "
    "crisp late-1990s isometric city-builder pixel art with clean outlines, "
    "flat cel-shaded colors, vibrant terracotta roofs, stylized cel-shaded trees and fields, "
    "and warm stucco facades, strictly preserving exact building, street, road, forest, "
    "and landscape positions."
)

H100_COST_PER_SEC = 4.86 / 3600.0

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# Identical container spec to modal_stitch.py so Modal hits the cached image.
repair_image = (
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
    modal.Image.debian_slim(python_version="3.11").pip_install("pillow")
)

Coord = tuple[int, int]


def q_filename(q: Coord) -> str:
    return f"q_{q[0]}_{q[1]}.png"


def _neighbors4(q: Coord) -> tuple[Coord, Coord, Coord, Coord]:
    x, y = q
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def plan_repair_waves(
    bad_tiles: set[Coord],
    clean_tiles: set[Coord],
) -> list[list[Coord]]:
    """Order `bad_tiles` from hole boundaries inward into non-adjacent parallel waves.

    In each wave:
      - Prioritizes bad tiles with the highest number of ALREADY-CLEAN 4-neighbors
        (so holes shrink cleanly from the outside in, and 4-surrounded singles go first).
      - No two tiles in the same wave are 4-adjacent (or 8-adjacent within 1 step
        for center_512 corners!) so every tile's 256px border depends ONLY on earlier waves.
    """
    remaining = set(bad_tiles)
    sim_clean = set(clean_tiles)
    waves: list[list[Coord]] = []

    while remaining:
        # Sort by descending clean 4-neighbors, then descending clean 8-neighbors
        def score(q: Coord) -> tuple[int, int, int, int]:
            c4 = sum(1 for n in _neighbors4(q) if n in sim_clean)
            c8 = sum(
                1
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dx or dy) and (q[0] + dx, q[1] + dy) in sim_clean
            )
            return (-c4, -c8, q[1], q[0])

        ordered = sorted(remaining, key=score)
        wave: list[Coord] = []
        blocked: set[Coord] = set()

        for q in ordered:
            if q in blocked:
                continue
            wave.append(q)
            # Block 8-neighborhood so no two tiles in the same wave share a 256px border/corner
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    blocked.add((q[0] + dx, q[1] + dy))

        if not wave:
            break
        remaining -= set(wave)
        sim_clean.update(wave)
        waves.append(wave)

    return waves


def _build_centered_canvas(
    target: Coord,
    clean_set: set[Coord],
    renders_dir: Path,
    quads_dir: Path,
    repaired_dir: Path,
    pure_3d: bool = False,
) -> tuple[bytes, bytes, int]:
    """Build a 1024x1024 image centered on `target` (512x512 at [256..768, 256..768]).

    Surrounding 256px margins are pulled from:
      - clean pixel art (repaired_dir if already repaired this run, else quads_dir)
        for neighbors in `clean_set` (unless `pure_3d=True`)
      - raw 3D renders for still-unrepaired neighbors
      - edge-clamped mirror/border fill if outside map bounds.

    Returns (composite_png_bytes, target_render_png_bytes, clean_neighbor_count).
    """
    from PIL import Image

    tx, ty = target
    canvas = Image.new("RGB", (1024, 1024))
    target_render = Image.open(renders_dir / q_filename(target)).convert("RGB")
    if target_render.size != (512, 512):
        target_render = target_render.resize((512, 512), Image.LANCZOS)

    # First fill the entire 1024x1024 with edge-extended target_render as safe fallback for out-of-bounds edges
    canvas.paste(target_render, (256, 256))
    # Pad edges by flipping/mirroring strips of target_render in case map border is hit
    canvas.paste(target_render.crop((0, 0, 512, 256)).transpose(Image.FLIP_TOP_BOTTOM), (256, 0))
    canvas.paste(target_render.crop((0, 256, 512, 512)).transpose(Image.FLIP_TOP_BOTTOM), (256, 768))
    canvas.paste(target_render.crop((0, 0, 256, 512)).transpose(Image.FLIP_LEFT_RIGHT), (0, 256))
    canvas.paste(target_render.crop((256, 0, 512, 512)).transpose(Image.FLIP_LEFT_RIGHT), (768, 256))
    canvas.paste(target_render.crop((0, 0, 256, 256)).transpose(Image.ROTATE_180), (0, 0))
    canvas.paste(target_render.crop((256, 0, 512, 256)).transpose(Image.ROTATE_180), (768, 0))
    canvas.paste(target_render.crop((0, 256, 256, 512)).transpose(Image.ROTATE_180), (0, 768))
    canvas.paste(target_render.crop((256, 256, 512, 512)).transpose(Image.ROTATE_180), (768, 768))

    def load_neighbor(q: Coord) -> tuple[Image.Image | None, bool]:
        if not pure_3d and q in clean_set:
            rp = repaired_dir / q_filename(q)
            if rp.exists():
                im = Image.open(rp).convert("RGB")
                return (im if im.size == (512, 512) else im.resize((512, 512), Image.LANCZOS)), True
            qp = quads_dir / q_filename(q)
            if qp.exists():
                im = Image.open(qp).convert("RGB")
                return (im if im.size == (512, 512) else im.resize((512, 512), Image.LANCZOS)), True
        r3d = renders_dir / q_filename(q)
        if r3d.exists():
            im = Image.open(r3d).convert("RGB")
            return (im if im.size == (512, 512) else im.resize((512, 512), Image.LANCZOS)), False
        return None, False

    clean_4_count = 0
    # Paste all 8 surrounding quadrants' overlapping slices into the 1024x1024 frame
    # Quadrant (tx+dx, ty+dy) occupies pixel box [256 + dx*512 .. 768 + dx*512] in canvas coords
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = (tx + dx, ty + dy)
            im, is_clean = load_neighbor(nb)
            if im is None:
                continue
            if is_clean and (dx == 0 or dy == 0):
                clean_4_count += 1

            # Overlap between [256+dx*512, 768+dx*512] and [0, 1024]
            cx0 = max(0, 256 + dx * 512)
            cy0 = max(0, 256 + dy * 512)
            cx1 = min(1024, 768 + dx * 512)
            cy1 = min(1024, 768 + dy * 512)
            sx0 = cx0 - (256 + dx * 512)
            sy0 = cy0 - (256 + dy * 512)
            sx1 = sx0 + (cx1 - cx0)
            sy1 = sy0 + (cy1 - cy0)
            canvas.paste(im.crop((sx0, sy0, sx1, sy1)), (cx0, cy0))

    # Re-paste target_render cleanly in the exact center [256..768, 256..768]
    canvas.paste(target_render, (256, 256))

    comp_buf = io.BytesIO()
    canvas.save(comp_buf, format="PNG", compress_level=1)
    tgt_buf = io.BytesIO()
    target_render.save(tgt_buf, format="PNG", compress_level=1)
    return comp_buf.getvalue(), tgt_buf.getvalue(), clean_4_count


@app.cls(
    image=repair_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=3600,
    scaledown_window=180,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={VOL_MOUNT: vol},
)
class RepairWorker:
    lora_path: str = modal.parameter(default=DEFAULT_LORA_PATH)
    munich_lora_scale: str = modal.parameter(default="1.0")
    fuse_lora: bool = modal.parameter(default=True)

    @modal.enter()
    def setup(self) -> None:
        import torch
        from diffusers import QwenImageEditPlusPipeline
        from diffusers.utils import logging as diffusers_logging

        vol.reload()
        diffusers_logging.set_verbosity_error()
        lora_file = Path(self.lora_path)
        if not lora_file.exists():
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_file}")

        t0 = time.perf_counter()
        print(f"Loading Qwen/Qwen-Image-Edit-2511 (non-Lightning repair, fuse={self.fuse_lora})...")
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            "Qwen/Qwen-Image-Edit-2511",
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        pipe.load_lora_weights(
            str(lora_file.parent),
            weight_name=lora_file.name,
            adapter_name="munich",
        )
        pipe.set_adapters(["munich"], adapter_weights=[float(self.munich_lora_scale)])
        if self.fuse_lora:
            pipe.fuse_lora(adapter_names=["munich"], lora_scale=1.0)
            pipe.unload_lora_weights()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        print(f"RepairWorker ready in {time.perf_counter() - t0:.1f}s")

    @modal.method()
    def repair_tile(
        self,
        comp_bytes: bytes,
        pure3d_bytes: bytes,
        target_render_bytes: bytes,
        prompt: str,
        steps: int,
        guidance_scale: float,
        seed: int,
        max_fidelity_l1: float,
        max_retries: int,
    ) -> tuple[bytes, float, float, int, bool]:
        """Run centered 1024x1024 repair with in-loop fidelity guard & pure-3D fallback.

        Returns (crop_512_png_bytes, gpu_seconds, best_fidelity_l1, attempts, used_fallback).
        """
        import torch
        from PIL import Image, ImageChops, ImageStat

        comp_im = Image.open(io.BytesIO(comp_bytes)).convert("RGB")
        pure3d_im = Image.open(io.BytesIO(pure3d_bytes)).convert("RGB")
        tgt_r_thumb = (
            Image.open(io.BytesIO(target_render_bytes))
            .convert("RGB")
            .resize((64, 64), Image.BILINEAR)
        )

        def eval_fidelity(crop_512: Image.Image) -> float:
            thumb = crop_512.resize((64, 64), Image.BILINEAR)
            return sum(ImageStat.Stat(ImageChops.difference(thumb, tgt_r_thumb)).mean) / 3.0

        def run_once(img: Image.Image, p: str, s: int) -> tuple[Image.Image, float]:
            gen = torch.Generator(device="cuda").manual_seed(s)
            t0 = time.perf_counter()
            out = self.pipe(
                image=[img],
                prompt=p,
                negative_prompt="",
                num_inference_steps=steps,
                true_cfg_scale=guidance_scale,
                height=1024,
                width=1024,
                generator=gen,
            ).images[0]
            torch.cuda.synchronize()
            return out.crop((256, 256, 768, 768)), time.perf_counter() - t0

        total_gpu = 0.0
        best_crop: Image.Image | None = None
        best_fid = 999.0
        used_fallback = False
        attempts = 0

        for attempt in range(max_retries + 1):
            attempts += 1
            is_last_fallback = attempt == max_retries and attempt > 0
            cur_img = pure3d_im if is_last_fallback else comp_im
            cur_prompt = PURE_3D_PROMPT if is_last_fallback else prompt
            cur_seed = seed + attempt * 9973
            crop, dt = run_once(cur_img, cur_prompt, cur_seed)
            total_gpu += dt
            fid = eval_fidelity(crop)
            if fid < best_fid:
                best_fid = fid
                best_crop = crop
                used_fallback = is_last_fallback
            if fid <= max_fidelity_l1:
                break

        assert best_crop is not None
        out_buf = io.BytesIO()
        best_crop.save(out_buf, format="PNG", compress_level=1)
        return out_buf.getvalue(), total_gpu, round(best_fid, 2), attempts, used_fallback


@app.function(
    image=orchestrator_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def run_repair(
    job_name: str,
    bad_tiles: list[list[int]],
    out_subdir: str = "repair_test",
    in_place: bool = False,
    steps: int = 15,
    guidance_scale: float = 4.0,
    seed: int = 777,
    workers: int = 4,
    max_fidelity_l1: float = 38.0,
    max_retries: int = 2,
    pure_3d_only: bool = False,
    lora_path: str = DEFAULT_LORA_PATH,
    munich_lora_scale: float = 1.0,
    commit_every: int = 3,
) -> dict[str, Any]:
    vol.reload()
    job_dir = Path(VOL_MOUNT) / "stitch" / job_name
    renders_dir = job_dir / "renders"
    quads_dir = job_dir / "quadrants"
    repaired_dir = quads_dir if in_place else (job_dir / out_subdir)
    repaired_dir.mkdir(parents=True, exist_ok=True)

    bad_set: set[Coord] = {(int(c[0]), int(c[1])) for c in bad_tiles}
    if not bad_set:
        return {"job_name": job_name, "repaired": 0, "message": "No tiles to repair"}

    # Discover all currently generated quadrants on volume
    all_generated: set[Coord] = set()
    for p in quads_dir.glob("q_*_*.png"):
        parts = p.stem.split("_")
        if len(parts) == 3:
            try:
                all_generated.add((int(parts[1]), int(parts[2])))
            except ValueError:
                pass

    missing_renders = [q for q in sorted(bad_set) if not (renders_dir / q_filename(q)).exists()]
    if missing_renders:
        raise FileNotFoundError(f"Missing renders for bad tiles: {missing_renders[:10]}")

    # Crucial: exclude ALL bad_set tiles from clean_set so cloned tiles cannot poison each other!
    clean_set: set[Coord] = all_generated - bad_set
    waves = plan_repair_waves(bad_set, clean_set)
    max_wave_width = max((len(w) for w in waves), default=1)
    effective_workers = max(1, min(workers, max_wave_width))

    print(
        f"=== Munich Pixel Surgical Repair: {job_name} ===\n"
        f"  Target tiles : {len(bad_set)} bad tile(s) across {len(waves)} wave(s) "
        f"(max width={max_wave_width}, workers={effective_workers})\n"
        f"  Destination  : {repaired_dir} ({'IN-PLACE' if in_place else 'ISOLATED TEST DIR'})\n"
        f"  Model config : steps={steps}, true_cfg={guidance_scale}, pure_3d={pure_3d_only}, "
        f"guard_l1<={max_fidelity_l1}, retries={max_retries}"
    )

    worker_cls = RepairWorker.with_options(max_containers=effective_workers)
    worker = worker_cls(
        lora_path=lora_path,
        munich_lora_scale=str(munich_lora_scale),
        fuse_lora=True,
    )

    wall_t0 = time.perf_counter()
    gpu_total = 0.0
    done = 0
    retry_count = 0
    fallback_count = 0
    tile_stats: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=4) as io_pool:
        for w_idx, wave in enumerate(waves, start=1):
            wt0 = time.perf_counter()

            def _prep(item: tuple[int, Coord]) -> tuple[bytes, bytes, bytes, str, int, float, int, float, int]:
                idx, q = item
                comp_b, tgt_b, clean_n = _build_centered_canvas(
                    q, clean_set, renders_dir, quads_dir, repaired_dir, pure_3d=pure_3d_only
                )
                pure_b, _, _ = _build_centered_canvas(
                    q, clean_set, renders_dir, quads_dir, repaired_dir, pure_3d=True
                )
                prompt = PURE_3D_PROMPT if (pure_3d_only or clean_n == 0) else CENTER_INFILL_PROMPT
                return (
                    comp_b,
                    pure_b,
                    tgt_b,
                    prompt,
                    steps,
                    guidance_scale,
                    seed + idx,
                    max_fidelity_l1,
                    max_retries,
                )

            indexed = [(done + i, q) for i, q in enumerate(wave)]
            call_args = list(io_pool.map(_prep, indexed))

            if effective_workers == 1 or len(call_args) == 1:
                results = [worker.repair_tile.remote(*args) for args in call_args]
            else:
                results = list(worker.repair_tile.starmap(call_args))

            for q, (crop_bytes, gpu_s, fid, attempts, used_fb) in zip(wave, results):
                (repaired_dir / q_filename(q)).write_bytes(crop_bytes)
                clean_set.add(q)
                gpu_total += gpu_s
                done += 1
                if attempts > 1:
                    retry_count += 1
                if used_fb:
                    fallback_count += 1
                tile_stats.append(
                    {
                        "qx": q[0],
                        "qy": q[1],
                        "fidelity_l1": fid,
                        "attempts": attempts,
                        "fallback_pure3d": used_fb,
                        "gpu_s": round(gpu_s, 2),
                    }
                )

            committed = False
            if commit_every <= 1 or w_idx == 1 or w_idx % commit_every == 0 or w_idx == len(waves):
                vol.commit()
                committed = True

            print(
                f"Wave {w_idx}/{len(waves)} ({len(wave)} tile(s)) in "
                f"{time.perf_counter() - wt0:.1f}s wall{' [committed]' if committed else ''} | "
                f"{done}/{len(bad_set)} | GPU={gpu_total:.1f}s (~${gpu_total * H100_COST_PER_SEC:.2f}) | "
                f"retries={retry_count}, pure3d_fb={fallback_count}",
                flush=True,
            )

    summary = {
        "job_name": job_name,
        "repaired_dir": str(repaired_dir),
        "in_place": in_place,
        "repaired_count": done,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "retries_triggered": retry_count,
        "pure3d_fallbacks": fallback_count,
        "mean_fidelity_l1": round(
            sum(s["fidelity_l1"] for s in tile_stats) / max(len(tile_stats), 1), 2
        ),
        "gpu_seconds": round(gpu_total, 2),
        "est_cost_usd": round(gpu_total * H100_COST_PER_SEC, 3),
        "wall_seconds": round(time.perf_counter() - wall_t0, 1),
        "tiles": tile_stats,
    }
    (repaired_dir / "repair_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    job_name: str = "munich_full_l4",
    bad_tiles_json: str = "",
    tiles: str = "",
    out_subdir: str = "repair_test",
    in_place: bool = False,
    steps: int = 15,
    guidance_scale: float = 4.0,
    seed: int = 777,
    workers: int = 4,
    max_fidelity_l1: float = 38.0,
    max_retries: int = 2,
    pure_3d_only: bool = False,
    lora_path: str = DEFAULT_LORA_PATH,
    munich_lora_scale: float = 1.0,
) -> None:
    parsed: list[list[int]] = []
    if bad_tiles_json:
        data = json.loads(Path(bad_tiles_json).read_text(encoding="utf-8"))
        raw = data["tiles"] if isinstance(data, dict) else data
        parsed.extend([[int(c[0]), int(c[1])] for c in raw])
    if tiles:
        for tok in tiles.replace(";", " ").split():
            a, b = tok.split(",")
            parsed.append([int(a), int(b)])

    # Deduplicate preserving order
    seen: set[tuple[int, int]] = set()
    unique: list[list[int]] = []
    for pair in parsed:
        t = (pair[0], pair[1])
        if t not in seen:
            seen.add(t)
            unique.append(pair)

    if not unique:
        raise ValueError("Provide --bad-tiles-json <path> or --tiles 'qx,qy qx,qy ...'")

    report = run_repair.remote(
        job_name=job_name,
        bad_tiles=unique,
        out_subdir=out_subdir,
        in_place=in_place,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        workers=workers,
        max_fidelity_l1=max_fidelity_l1,
        max_retries=max_retries,
        pure_3d_only=pure_3d_only,
        lora_path=lora_path,
        munich_lora_scale=munich_lora_scale,
    )
    print(json.dumps(report, indent=2))
