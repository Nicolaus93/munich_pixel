#!/usr/bin/env python3
"""Phase 4 Dataset Packager: convert the 50 golden Munich seed pairs into an
ostris/ai-toolkit paired image-editing dataset (full-tile + seamless infill).

Directory layout created under `data/golden/train_pack/`:
    train/
      control/<sample>.png     # Input 3D render (or half-pixel/half-3D infill)
      target/<sample>.png      # Target Munich Pixel art
      target/<sample>.txt      # Matching edit instruction with trigger token
    val/
      control/<sample>.png     # Held-out validation 3D renders
      target/<sample>.png      # Held-out validation pixel art (ground truth)
      target/<sample>.txt
    manifest.json

Usage:
    uv run --project ml python ml/prepare_dataset.py
    uv run --project ml python ml/prepare_dataset.py --no-infill
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from seeds import SEED_TILES

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC_DIR = REPO_ROOT / "data" / "golden" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "golden" / "train_pack"

TRIGGER = "<munich_pixel>"

# 4 diverse held-out validation tiles spanning historic, river, park, and modern
DEFAULT_VAL_IDS: tuple[str, ...] = (
    "viktualienmarkt_alter_peter",
    "isar_deutsches_museum",
    "nymphenburg_schloss",
    "highlight_towers_nord",
)

FULL_PROMPT = (
    f"Redraw this orthographic 3D aerial capture of Munich as {TRIGGER} "
    "crisp late-1990s isometric city-builder pixel art with clean outlines, "
    "flat cel-shaded colors, vibrant terracotta roofs, and warm stucco facades, "
    "preserving exact building, street, and landscape positions."
)

INFILL_DIRECTIONS: tuple[tuple[str, str], ...] = (
    (
        "right",
        f"Convert the right half of this Munich orthographic image into {TRIGGER} "
        "isometric pixel art seamlessly matching the left half's style, palette, and outlines.",
    ),
    (
        "left",
        f"Convert the left half of this Munich orthographic image into {TRIGGER} "
        "isometric pixel art seamlessly matching the right half's style, palette, and outlines.",
    ),
    (
        "bottom",
        f"Convert the bottom half of this Munich orthographic image into {TRIGGER} "
        "isometric pixel art seamlessly matching the top half's style, palette, and outlines.",
    ),
    (
        "top",
        f"Convert the top half of this Munich orthographic image into {TRIGGER} "
        "isometric pixel art seamlessly matching the bottom half's style, palette, and outlines.",
    ),
)


def make_infill_control(render_img: Image.Image, pixel_img: Image.Image, fill_side: str) -> Image.Image:
    """Compose a 50/50 split image: half already pixel art, half raw 3D render."""
    w, h = render_img.size
    out = pixel_img.copy()
    if fill_side == "right":
        out.paste(render_img.crop((w // 2, 0, w, h)), (w // 2, 0))
    elif fill_side == "left":
        out.paste(render_img.crop((0, 0, w // 2, h)), (0, 0))
    elif fill_side == "bottom":
        out.paste(render_img.crop((0, h // 2, w, h)), (0, h // 2))
    elif fill_side == "top":
        out.paste(render_img.crop((0, 0, w, h // 2)), (0, 0))
    else:
        raise ValueError(f"Unknown fill_side: {fill_side}")
    return out


def prepare_pack(
    src_dir: Path,
    out_dir: Path,
    val_ids: set[str],
    include_infill: bool = True,
    infill_sides: int = 2,
) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)

    train_ctrl = out_dir / "train" / "control"
    train_tgt = out_dir / "train" / "target"
    val_ctrl = out_dir / "val" / "control"
    val_tgt = out_dir / "val" / "target"
    for p in (train_ctrl, train_tgt, val_ctrl, val_tgt):
        p.mkdir(parents=True, exist_ok=True)

    train_full_count = 0
    train_infill_count = 0
    val_count = 0
    val_records: list[dict] = []

    available_seeds = [
        s
        for s in SEED_TILES
        if (src_dir / f"{s.id}_render.png").exists()
        and (src_dir / f"{s.id}_pixel.png").exists()
    ]
    if not available_seeds:
        raise FileNotFoundError(f"No <id>_render.png + <id>_pixel.png pairs found in {src_dir}")

    for idx, seed in enumerate(available_seeds):
        render_p = src_dir / f"{seed.id}_render.png"
        pixel_p = src_dir / f"{seed.id}_pixel.png"

        if seed.id in val_ids:
            shutil.copy2(render_p, val_ctrl / f"{seed.id}.png")
            shutil.copy2(pixel_p, val_tgt / f"{seed.id}.png")
            (val_tgt / f"{seed.id}.txt").write_text(FULL_PROMPT + "\n", encoding="utf-8")
            val_count += 1
            val_records.append(
                {
                    "id": seed.id,
                    "category": seed.category,
                    "control_rel": f"val/control/{seed.id}.png",
                    "target_rel": f"val/target/{seed.id}.png",
                    "prompt": FULL_PROMPT,
                }
            )
            continue

        # 1. Full-tile pair
        shutil.copy2(render_p, train_ctrl / f"{seed.id}.png")
        shutil.copy2(pixel_p, train_tgt / f"{seed.id}.png")
        (train_tgt / f"{seed.id}.txt").write_text(FULL_PROMPT + "\n", encoding="utf-8")
        train_full_count += 1

        # 2. Optional half-tile infill pairs for seamless city stitching (Phase 5)
        if include_infill and infill_sides > 0:
            render_im = Image.open(render_p).convert("RGB")
            pixel_im = Image.open(pixel_p).convert("RGB")
            # Rotate through all 4 directions across tiles evenly if infill_sides < 4
            chosen = [
                INFILL_DIRECTIONS[(idx * infill_sides + k) % len(INFILL_DIRECTIONS)]
                for k in range(min(infill_sides, len(INFILL_DIRECTIONS)))
            ]
            for side, prompt in chosen:
                stem = f"{seed.id}__infill_{side}"
                infill_im = make_infill_control(render_im, pixel_im, side)
                infill_im.save(train_ctrl / f"{stem}.png")
                shutil.copy2(pixel_p, train_tgt / f"{stem}.png")
                (train_tgt / f"{stem}.txt").write_text(prompt + "\n", encoding="utf-8")
                train_infill_count += 1

    manifest = {
        "trigger_word": TRIGGER,
        "source_dir": str(src_dir.relative_to(REPO_ROOT)),
        "total_source_pairs": len(available_seeds),
        "train_full_pairs": train_full_count,
        "train_infill_pairs": train_infill_count,
        "train_total_pairs": train_full_count + train_infill_count,
        "val_pairs": val_count,
        "include_infill": include_infill,
        "infill_sides_per_tile": infill_sides if include_infill else 0,
        "full_prompt": FULL_PROMPT,
        "val_samples": val_records,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package Munich Pixel golden seeds for ostris/ai-toolkit LoRA training"
    )
    parser.add_argument("--src-dir", default=str(DEFAULT_SRC_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--val-ids",
        nargs="+",
        default=list(DEFAULT_VAL_IDS),
        help="Tile IDs held out for visual validation previews",
    )
    parser.add_argument(
        "--no-infill",
        action="store_true",
        help="Disable synthetic 50/50 half-tile infill pairs",
    )
    parser.add_argument(
        "--infill-sides",
        type=int,
        default=2,
        choices=[1, 2, 4],
        help="Number of infill directions per training tile (default: 2, balanced across L/R/T/B)",
    )
    args = parser.parse_args()

    manifest = prepare_pack(
        src_dir=Path(args.src_dir),
        out_dir=Path(args.out_dir),
        val_ids=set(args.val_ids),
        include_infill=not args.no_infill,
        infill_sides=args.infill_sides,
    )
    print(
        f"Prepared training pack in {args.out_dir}:\n"
        f"  Source golden pairs : {manifest['total_source_pairs']}\n"
        f"  Train full pairs    : {manifest['train_full_pairs']}\n"
        f"  Train infill pairs  : {manifest['train_infill_pairs']}\n"
        f"  Train TOTAL pairs   : {manifest['train_total_pairs']}\n"
        f"  Held-out val pairs  : {manifest['val_pairs']} ({', '.join(v['id'] for v in manifest['val_samples'])})"
    )


if __name__ == "__main__":
    main()
