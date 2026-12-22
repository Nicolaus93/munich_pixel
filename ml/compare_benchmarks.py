#!/usr/bin/env python3
"""Build visual + quantitative A/B comparisons across stitcher benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
STITCH_DIR = ROOT / "data" / "stitch"
OUT_DIR = STITCH_DIR / "benchmark_compare"

H100_COST_PER_SEC = 4.86 / 3600.0

RUNS = [
    ("25-step baseline", "altstadt_4x4", 27.0),
    ("15-step fused", "bench_altstadt_15step", None),
    ("8-step Lightning", "bench_altstadt_l8", None),
    ("4-step Lightning", "bench_altstadt_l4", None),
]


def load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font_lg = load_font(26)
    font_sm = load_font(18)

    loaded: list[tuple[str, Image.Image, dict]] = []
    for label, job, fallback_sec in RUNS:
        out_dir = STITCH_DIR / job / "out"
        img_path = out_dir / "stitched_pixel.png"
        rep_path = out_dir / "seam_report.json"
        if not img_path.exists():
            print(f"[SKIP] Missing {img_path}")
            continue
        img = Image.open(img_path).convert("RGB")
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
        if "avg_gpu_sec_per_call" not in rep and fallback_sec is not None:
            rep["avg_gpu_sec_per_call"] = fallback_sec
        loaded.append((label, img, rep))

    if len(loaded) < 2:
        raise SystemExit("Need at least 2 completed benchmark runs to compare.")

    base_arr = np.asarray(loaded[0][1], dtype=np.float32)
    base_sec = float(loaded[0][2].get("avg_gpu_sec_per_call", 27.0))

    summary_rows = []
    for label, img, rep in loaded:
        arr = np.asarray(img, dtype=np.float32)
        l1_vs_base = float(np.mean(np.abs(arr - base_arr)))
        corr = float(np.corrcoef(arr.reshape(-1), base_arr.reshape(-1))[0, 1])
        sec = float(rep.get("avg_gpu_sec_per_call", base_sec))
        speedup = base_sec / max(sec, 1e-6)
        seam_ratio = float(rep.get("mean_seam_ratio", 0.0))
        summary_rows.append(
            {
                "label": label,
                "avg_sec_per_call": round(sec, 2),
                "speedup": round(speedup, 2),
                "seam_ratio": round(seam_ratio, 3),
                "l1_vs_25step": round(l1_vs_base, 2),
                "corr_vs_25step": round(corr, 4),
                "cost_102_calls_usd": round(102 * sec * H100_COST_PER_SEC, 2),
                "cost_480_calls_usd": round(480 * sec * H100_COST_PER_SEC, 2),
                "cost_1560_calls_usd": round(1560 * sec * H100_COST_PER_SEC, 2),
            }
        )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_rows, indent=2))

    # 1. Full 2048x2048 overview strip (downscaled to 768x768 each)
    tile_sz = 768
    pad = 20
    header = 80
    n = len(loaded)
    full_strip = Image.new(
        "RGB", (n * tile_sz + (n + 1) * pad, tile_sz + header + pad), (18, 22, 28)
    )
    draw = ImageDraw.Draw(full_strip)
    for i, ((label, img, _), row) in enumerate(zip(loaded, summary_rows)):
        x = pad + i * (tile_sz + pad)
        thumb = img.resize((tile_sz, tile_sz), Image.LANCZOS)
        full_strip.paste(thumb, (x, header))
        draw.text((x, 12), label, fill=(245, 240, 225), font=font_lg)
        sub = f"{row['avg_sec_per_call']}s/call ({row['speedup']}x) | seam {row['seam_ratio']}"
        draw.text((x, 46), sub, fill=(160, 210, 195), font=font_sm)
    full_strip.save(OUT_DIR / "overview_strip.png")

    # 2. Native 1:1 pixel zoom crops (no resampling!) across key landmarks + seams:
    #    - Marienplatz + Neues Rathaus around (1024, 1024) seam intersection!
    #    - Frauenkirche area around (420, 720)
    crops = [
        ("crop_marienplatz_seam_1to1.png", (768, 768, 1280, 1280), "1:1 Zoom @ Marienplatz (512px cross-seam at center)"),
        ("crop_frauenkirche_1to1.png", (256, 640, 768, 1152), "1:1 Zoom @ Frauenkirche / Altstadt West"),
    ]
    for fname, box, title in crops:
        cw = box[2] - box[0]
        ch = box[3] - box[1]
        panel = Image.new(
            "RGB", (n * cw + (n + 1) * pad, ch + header + 34 + pad), (18, 22, 28)
        )
        d = ImageDraw.Draw(panel)
        d.text((pad, 10), title, fill=(255, 215, 130), font=font_lg)
        for i, ((label, img, _), row) in enumerate(zip(loaded, summary_rows)):
            x = pad + i * (cw + pad)
            crop = img.crop(box)
            panel.paste(crop, (x, header + 34))
            d.text((x, 48), label, fill=(245, 240, 225), font=font_lg)
            sub = f"{row['avg_sec_per_call']}s/call ({row['speedup']}x) | L1={row['l1_vs_25step']}"
            d.text((x, 82), sub, fill=(160, 210, 195), font=font_sm)
        panel.save(OUT_DIR / fname)

    print(f"Saved comparison sheets to {OUT_DIR}")


if __name__ == "__main__":
    main()
