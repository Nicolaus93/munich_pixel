#!/usr/bin/env python3
"""Build a self-contained Cloudflare Pages static bundle for Munich Pixel.

Streams 512x512 WebP Deep Zoom tiles directly from 512x512 quadrant PNGs in low RAM
(no multi-GB intermediate mosaic or PNG pyramid), builds the production Vite viewer
(with local QA controls hidden), writes immutable edge-caching `_headers`, and verifies
Cloudflare Pages Free-tier limits (< 20,000 files, < 25 MiB/file).

Result: ~4,050 files (~350-550 MiB) in `data/deploy_cf/site/`, ready for:
    npx wrangler pages deploy data/deploy_cf/site --project-name munich-pixel
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BG_COLOR = (18, 22, 30)


def dzi_max_level(width: int, height: int) -> int:
    return math.ceil(math.log2(max(width, height, 1)))


def dzi_level_size(width: int, height: int, level: int, max_level: int) -> tuple[int, int]:
    shift = max(0, max_level - level)
    denom = 1 << shift
    return max(1, (width + denom - 1) // denom), max(1, (height + denom - 1) // denom)


def load_quad_row(
    quads_dir: Path,
    min_qx: int,
    cols: int,
    qy: int,
    qpx: int,
    pool: ThreadPoolExecutor,
) -> Image.Image:
    strip = Image.new("RGB", (cols * qpx, qpx), BG_COLOR)

    def _load(c: int) -> tuple[int, Image.Image | None]:
        p = quads_dir / f"q_{min_qx + c}_{qy}.png"
        if not p.exists():
            return c, None
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (qpx, qpx):
                rgb = rgb.resize((qpx, qpx), Image.Resampling.LANCZOS)
            return c, rgb

    for c, img in pool.map(_load, range(cols)):
        if img is not None:
            strip.paste(img, (c * qpx, 0))
    return strip


def crop_from_3_strips(
    prev_s: Image.Image | None,
    curr_s: Image.Image,
    next_s: Image.Image | None,
    row_idx: int,
    strip_h: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> Image.Image:
    """Crop [x0:x1, y0:y1] spanning up to prev/curr/next horizontal strips."""
    curr_y0 = row_idx * strip_h
    curr_y1 = curr_y0 + strip_h
    out = Image.new("RGB", (x1 - x0, y1 - y0), BG_COLOR)

    # Top overlap from prev strip
    if y0 < curr_y0 and prev_s is not None:
        sy0 = y0 - (curr_y0 - strip_h)
        sy1 = min(y1, curr_y0) - (curr_y0 - strip_h)
        part = prev_s.crop((x0, sy0, x1, sy1))
        out.paste(part, (0, 0))

    # Main portion from curr strip
    my0 = max(y0, curr_y0)
    my1 = min(y1, curr_y1)
    if my1 > my0:
        part = curr_s.crop((x0, my0 - curr_y0, x1, my1 - curr_y0))
        out.paste(part, (0, my0 - y0))

    # Bottom overlap from next strip
    if y1 > curr_y1 and next_s is not None:
        sy0 = max(y0, curr_y1) - curr_y1
        sy1 = y1 - curr_y1
        part = next_s.crop((x0, sy0, x1, sy1))
        out.paste(part, (0, max(y0, curr_y1) - y0))

    return out


def save_webp(img: Image.Image, path: Path, quality: int, lossless: bool) -> int:
    if lossless:
        img.save(path, format="WEBP", lossless=True, quality=80, method=4)
    else:
        img.save(path, format="WEBP", quality=quality, method=4)
    return path.stat().st_size


def export_streaming_512_webp_dzi(
    quads_dir: Path,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
    out_dzi_dir: Path,
    base_meta_path: Path,
    title: str,
    quality: int,
    lossless: bool,
    workers: int,
) -> tuple[int, int]:
    qpx = 512
    tile_size = 512
    overlap = 1
    cols = max_qx - min_qx + 1
    rows = max_qy - min_qy + 1
    width = cols * qpx
    height = rows * qpx
    max_level = dzi_max_level(width, height)

    files_dir = out_dzi_dir / "munich_files"
    if files_dir.exists():
        shutil.rmtree(files_dir)
    files_dir.mkdir(parents=True, exist_ok=True)

    dir_max = files_dir / str(max_level)
    dir_max.mkdir(parents=True, exist_ok=True)

    half_w = width // 2
    half_h = height // 2
    half_img = Image.new("RGB", (half_w, half_h), BG_COLOR)

    total_tiles = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        prev_s: Image.Image | None = None
        curr_s = load_quad_row(quads_dir, min_qx, cols, min_qy, qpx, pool)

        for r in range(rows):
            next_s = (
                load_quad_row(quads_dir, min_qx, cols, min_qy + r + 1, qpx, pool)
                if r + 1 < rows
                else None
            )

            # Emit max_level tiles for this row (1 tile row per quadrant row since tile_size == 512)
            def _write_col(col: int) -> int:
                x0 = 0 if col == 0 else max(0, col * tile_size - overlap)
                y0 = 0 if r == 0 else max(0, r * tile_size - overlap)
                x1 = min(width, (col + 1) * tile_size + overlap)
                y1 = min(height, (r + 1) * tile_size + overlap)
                tile = crop_from_3_strips(prev_s, curr_s, next_s, r, qpx, x0, y0, x1, y1)
                return save_webp(tile, dir_max / f"{col}_{r}.webp", quality, lossless)

            sizes = list(pool.map(_write_col, range(cols)))
            total_tiles += len(sizes)
            total_bytes += sum(sizes)

            # Downsample strip 2x into in-memory half-resolution canvas (~285 MB RGB for 15360x12800)
            half_strip = curr_s.resize((half_w, qpx // 2), Image.Resampling.BILINEAR)
            half_img.paste(half_strip, (0, r * (qpx // 2)))

            prev_s = curr_s
            if next_s is not None:
                curr_s = next_s

            if (r + 1) % 10 == 0 or r + 1 == rows:
                print(f"      level {max_level}: row {r + 1}/{rows} ({total_tiles:,} tiles, {total_bytes / 1e6:.1f} MB)")

        # Emit levels max_level - 1 down to 0 from half_img
        cur_img = half_img
        for level in range(max_level - 1, -1, -1):
            lw, lh = dzi_level_size(width, height, level, max_level)
            if cur_img.size != (lw, lh):
                cur_img = cur_img.resize((lw, lh), Image.Resampling.BILINEAR)

            ldir = files_dir / str(level)
            ldir.mkdir(parents=True, exist_ok=True)
            tcols = (lw + tile_size - 1) // tile_size
            trows = (lh + tile_size - 1) // tile_size
            coords = [(c, r) for r in range(trows) for c in range(tcols)]

            def _write_lower(cr: tuple[int, int]) -> int:
                c, tr = cr
                x0 = 0 if c == 0 else max(0, c * tile_size - overlap)
                y0 = 0 if tr == 0 else max(0, tr * tile_size - overlap)
                x1 = min(lw, (c + 1) * tile_size + overlap)
                y1 = min(lh, (tr + 1) * tile_size + overlap)
                tile = cur_img.crop((x0, y0, x1, y1))
                return save_webp(tile, ldir / f"{c}_{tr}.webp", quality, lossless)

            sizes = list(pool.map(_write_lower, coords))
            total_tiles += len(sizes)
            total_bytes += sum(sizes)

    # Write munich.dzi descriptor
    dzi_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008"\n'
        f'  Format="webp" Overlap="{overlap}" TileSize="{tile_size}">\n'
        f'  <Size Height="{height}" Width="{width}"/>\n'
        "</Image>\n"
    )
    (out_dzi_dir / "munich.dzi").write_text(dzi_xml, encoding="utf-8")

    # Derive map_meta.json from existing local export metadata
    meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    meta["title"] = title
    meta["width"] = width
    meta["height"] = height
    meta["tile_size"] = tile_size
    meta["overlap"] = overlap
    meta["format"] = "webp"
    meta["dzi"] = "munich.dzi"
    meta["compare_dzi"] = None
    (out_dzi_dir / "map_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    return total_tiles, total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Cloudflare Pages static bundle for Munich Pixel")
    parser.add_argument("--quads-dir", default="data/stitch/munich_full_l4/out/quadrants")
    parser.add_argument("--base-meta", default="web/viewer/public/dzi/map_meta.json")
    parser.add_argument("--min-qx", type=int, default=-36)
    parser.add_argument("--max-qx", type=int, default=23)
    parser.add_argument("--min-qy", type=int, default=-30)
    parser.add_argument("--max-qy", type=int, default=19)
    parser.add_argument("--quality", type=int, default=92, help="WebP quality (ignored if --lossless)")
    parser.add_argument("--lossless", action="store_true", help="Use lossless WebP instead of lossy")
    parser.add_argument("--title", default="Munich Pixel — Full Metro (30,720 × 25,600)")
    parser.add_argument("--out-dir", default="data/deploy_cf")
    parser.add_argument("--skip-dzi", action="store_true", help="Reuse existing WebP DZI tiles, only rebuild viewer UI")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_root = REPO_ROOT / args.out_dir
    site_dir = out_root / "site"
    site_dzi_dir = site_dir / "dzi"

    # Clean leftover temporary dzi_png if present
    old_png = out_root / "dzi_png"
    if old_png.exists():
        shutil.rmtree(old_png)

    # 1. Build lightweight production viewer (skip copying 4.8 GB public/dzi/)
    print("[1/3] Building production Vite viewer (without public/dzi/)...")
    env = os.environ.copy()
    env["VITE_SKIP_PUBLIC_DIR"] = "1"
    subprocess.run(
        ["npm", "--prefix", str(REPO_ROOT / "web" / "viewer"), "run", "build"],
        check=True,
        env=env,
    )

    site_dir.mkdir(parents=True, exist_ok=True)
    for item in site_dir.iterdir():
        if args.skip_dzi and item.name == "dzi":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    dist_dir = REPO_ROOT / "web" / "viewer" / "dist"
    for item in dist_dir.iterdir():
        if item.name == "dzi":
            continue
        dst = site_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    og_src = REPO_ROOT / "web" / "viewer" / "og-image.jpg"
    if og_src.exists():
        shutil.copy2(og_src, site_dir / "og-image.jpg")

    # 2. Stream-export pixel-only 512x512 WebP DZI pyramid directly from quadrants
    if not args.skip_dzi:
        mode_desc = "lossless WebP" if args.lossless else f"WebP q={args.quality}"
        print(f"[2/3] Streaming 512x512 {mode_desc} DZI pyramid across {args.workers} workers...")
        t_dzi = time.perf_counter()
        site_dzi_dir.mkdir(parents=True, exist_ok=True)
        total_tiles, total_bytes = export_streaming_512_webp_dzi(
            quads_dir=REPO_ROOT / args.quads_dir,
            min_qx=args.min_qx,
            max_qx=args.max_qx,
            min_qy=args.min_qy,
            max_qy=args.max_qy,
            out_dzi_dir=site_dzi_dir,
            base_meta_path=REPO_ROOT / args.base_meta,
            title=args.title,
            quality=args.quality,
            lossless=args.lossless,
            workers=args.workers,
        )
        print(
            f"      Exported {total_tiles:,} WebP tiles ({total_bytes / 1e6:.1f} MB) "
            f"in {time.perf_counter() - t_dzi:.1f}s"
        )

    # 3. Write Cloudflare Pages _headers for global edge caching & verify limits
    print("[3/3] Writing Cloudflare Pages _headers and verifying limits...")
    headers_content = (
        "/dzi/munich_files/*\n"
        "  Cache-Control: public, max-age=31536000, immutable\n"
        "\n"
        "/dzi/*.dzi\n"
        "  Content-Type: application/xml; charset=utf-8\n"
        "  Cache-Control: public, max-age=3600\n"
        "\n"
        "/dzi/map_meta.json\n"
        "  Cache-Control: public, max-age=3600\n"
        "\n"
        "/assets/*\n"
        "  Cache-Control: public, max-age=31536000, immutable\n"
    )
    (site_dir / "_headers").write_text(headers_content, encoding="utf-8")

    all_files = [p for p in site_dir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    max_file = max(all_files, key=lambda p: p.stat().st_size)
    max_mb = max_file.stat().st_size / (1024 * 1024)

    print(
        f"\nCloudflare Pages bundle ready in {time.perf_counter() - t0:.1f}s -> {site_dir}\n"
        f"  Total files : {len(all_files):,} / 20,000 Free limit\n"
        f"  Total size  : {total_bytes / (1024 * 1024):.1f} MiB\n"
        f"  Largest file: {max_mb:.2f} MiB / 25.00 MiB limit ({max_file.relative_to(site_dir)})\n"
    )
    if len(all_files) >= 20000:
        raise RuntimeError(f"Exceeds Cloudflare Pages Free 20,000 file limit ({len(all_files)})")
    if max_mb >= 25.0:
        raise RuntimeError(f"Exceeds Cloudflare Pages 25 MiB per-file limit ({max_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
