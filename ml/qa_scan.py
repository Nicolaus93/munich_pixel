#!/usr/bin/env python3
"""Automated QA scanner for Munich Pixel stitched quadrants.

Computes per-quadrant anomaly scores across all quadrants in a stitch job:
  - fidelity_l1 : Downscaled RGB L1 between 3D render and generated pixel tile
                  (detects hallucinations, ignored 3D geometry, copy-paste drift)
  - clone_score : How much closer a pixel tile is to an adjacent pixel neighbor
                  than their 3D renders are to each other (detects copy-paste
                  clone cascades like repeated soccer fields / lakes / buildings)
  - seam_ratio  : Worst 1px boundary seam-vs-interior L1 ratio among its 4 edges
                  (detects sharp style flips & misaligned roads/highways)

Outputs a compact JSON consumed directly by the web/viewer QA overlay mode.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

REPO_ROOT = Path(__file__).resolve().parent.parent


def mean_l1(a: Image.Image, b: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3.0


def scan_job(
    renders_dir: Path,
    quads_dir: Path,
    min_qx: int,
    max_qx: int,
    min_qy: int,
    max_qy: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Pass 1: load 64x64 thumbnails + 2px edge strips for O(1)-ish RAM (~60 MB total)
    r_thumbs: dict[tuple[int, int], Image.Image] = {}
    p_thumbs: dict[tuple[int, int], Image.Image] = {}
    strips: dict[tuple[int, int], dict[str, Image.Image]] = {}

    for qy in range(min_qy, max_qy + 1):
        for qx in range(min_qx, max_qx + 1):
            rp = renders_dir / f"q_{qx}_{qy}.png"
            pp = quads_dir / f"q_{qx}_{qy}.png"
            if not rp.exists() or not pp.exists():
                continue
            with Image.open(rp) as rim:
                r_thumbs[(qx, qy)] = rim.convert("RGB").resize((64, 64), Image.BILINEAR)
            with Image.open(pp) as pim:
                rgb = pim.convert("RGB")
                p_thumbs[(qx, qy)] = rgb.resize((64, 64), Image.BILINEAR)
                w, h = rgb.size
                strips[(qx, qy)] = {
                    "l0": rgb.crop((0, 0, 1, h)),
                    "l1": rgb.crop((1, 0, 2, h)),
                    "r0": rgb.crop((w - 1, 0, w, h)),
                    "r1": rgb.crop((w - 2, 0, w - 1, h)),
                    "t0": rgb.crop((0, 0, w, 1)),
                    "t1": rgb.crop((0, 1, w, 2)),
                    "b0": rgb.crop((0, h - 1, w, h)),
                    "b1": rgb.crop((0, h - 2, w, h - 1)),
                }

    # Pass 2: compute per-edge seam ratios once
    h_seams: dict[tuple[int, int], float] = {}  # between (qx, qy) and (qx+1, qy)
    v_seams: dict[tuple[int, int], float] = {}  # between (qx, qy) and (qx, qy+1)

    for (qx, qy), st in strips.items():
        right = (qx + 1, qy)
        if right in strips:
            rst = strips[right]
            sd = mean_l1(st["r0"], rst["l0"])
            rd = 0.5 * (mean_l1(st["r1"], st["r0"]) + mean_l1(rst["l0"], rst["l1"]))
            h_seams[(qx, qy)] = sd / max(rd, 3.0)
        down = (qx, qy + 1)
        if down in strips:
            dst = strips[down]
            sd = mean_l1(st["b0"], dst["t0"])
            rd = 0.5 * (mean_l1(st["b1"], st["b0"]) + mean_l1(dst["t0"], dst["t1"]))
            v_seams[(qx, qy)] = sd / max(rd, 3.0)

    # Pass 3: per-quadrant metrics & severity classification
    tiles: dict[str, dict[str, Any]] = {}
    high_list: list[list[int]] = []
    med_list: list[list[int]] = []

    for (qx, qy), p_im in p_thumbs.items():
        r_im = r_thumbs[(qx, qy)]
        fidelity = mean_l1(r_im, p_im)

        # Clone detection: pixel tile unusually close to a neighbor whose render differs
        best_clone = 0.0
        min_p_nb = 999.0
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (qx + dx, qy + dy)
            if nb not in p_thumbs:
                continue
            pd = mean_l1(p_im, p_thumbs[nb])
            rd = mean_l1(r_im, r_thumbs[nb])
            if pd < min_p_nb:
                min_p_nb = pd
            if pd < 26.0 and rd > pd + 5.0:
                # Score boosts sharply when pd is very small while rd is large
                score = (rd - pd) * (26.0 / max(pd, 6.0))
                if score > best_clone:
                    best_clone = score

        # Worst seam ratio across its 4 edges
        edge_ratios: list[float] = []
        if (qx - 1, qy) in h_seams:
            edge_ratios.append(h_seams[(qx - 1, qy)])
        if (qx, qy) in h_seams:
            edge_ratios.append(h_seams[(qx, qy)])
        if (qx, qy - 1) in v_seams:
            edge_ratios.append(v_seams[(qx, qy - 1)])
        if (qx, qy) in v_seams:
            edge_ratios.append(v_seams[(qx, qy)])
        max_seam = max(edge_ratios) if edge_ratios else 1.0
        mean_seam = sum(edge_ratios) / len(edge_ratios) if edge_ratios else 1.0

        reasons: list[str] = []
        if best_clone >= 22.0 or (min_p_nb < 16.0 and fidelity > 36.0):
            reasons.append("clone")
        if fidelity >= 44.0:
            reasons.append("drift")
        if max_seam >= 2.8 and mean_seam >= 2.1:
            reasons.append("seam")

        if (
            best_clone >= 30.0
            or fidelity >= 46.0
            or (best_clone >= 18.0 and fidelity >= 38.0)
            or (max_seam >= 3.4 and mean_seam >= 2.3)
        ):
            severity = "high"
            high_list.append([qx, qy])
        elif (
            best_clone >= 16.0
            or fidelity >= 39.0
            or (max_seam >= 2.6 and mean_seam >= 2.0)
        ):
            severity = "medium"
            med_list.append([qx, qy])
        else:
            severity = "ok"

        tiles[f"{qx},{qy}"] = {
            "f": round(fidelity, 1),
            "c": round(best_clone, 1),
            "s": round(max_seam, 2),
            "sm": round(mean_seam, 2),
            "sev": severity,
            "r": reasons,
        }

    # Sort flagged lists spatially (clustered top-to-bottom, left-to-right for easy touring)
    high_list.sort(key=lambda xy: (xy[1] // 4, xy[0] // 4, xy[1], xy[0]))
    med_list.sort(key=lambda xy: (xy[1] // 4, xy[0] // 4, xy[1], xy[0]))

    elapsed = time.perf_counter() - t0
    return {
        "bounds": {
            "min_qx": min_qx,
            "max_qx": max_qx,
            "min_qy": min_qy,
            "max_qy": max_qy,
        },
        "total_quads": len(tiles),
        "high_count": len(high_list),
        "medium_count": len(med_list),
        "elapsed_s": round(elapsed, 2),
        "high": high_list,
        "medium": med_list,
        "tiles": tiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated QA scanner for Munich Pixel quadrants")
    parser.add_argument("--renders-dir", default="data/stitch/munich_full_l4/renders")
    parser.add_argument("--quads-dir", default="data/stitch/munich_full_l4/out/quadrants")
    parser.add_argument("--min-qx", type=int, default=-36)
    parser.add_argument("--max-qx", type=int, default=23)
    parser.add_argument("--min-qy", type=int, default=-30)
    parser.add_argument("--max-qy", type=int, default=19)
    parser.add_argument("--out", default="web/viewer/public/dzi/qa_scores.json")
    args = parser.parse_args()

    result = scan_job(
        renders_dir=REPO_ROOT / args.renders_dir,
        quads_dir=REPO_ROOT / args.quads_dir,
        min_qx=args.min_qx,
        max_qx=args.max_qx,
        min_qy=args.min_qy,
        max_qy=args.max_qy,
    )
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print(
        f"QA scan complete in {result['elapsed_s']}s: "
        f"{result['total_quads']} quads -> {result['high_count']} high, "
        f"{result['medium_count']} medium -> {out_path}"
    )


if __name__ == "__main__":
    main()
