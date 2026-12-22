#!/usr/bin/env python3
"""Phase 3 CLI: prepare 1024x1024 Munich seed renders, generate pixel-art golden
pairs via Gemini (Nano Banana 3 / Pro), and build an interactive QA review gallery.

Usage examples:
    uv run --project ml python ml/seed_generate.py prepare --tier hero
    uv run --project ml python ml/seed_generate.py generate --tier hero --max-cost 0.25
    uv run --project ml python ml/seed_generate.py generate --tier core --style-ref data/golden/candidates/altstadt_marienplatz_pixel.png --max-cost 2.50
    uv run --project ml python ml/seed_generate.py gallery
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from prompts import build_seed_prompt
from seeds import SEED_TILES, SeedTile, select_seeds

REPO_ROOT = Path(__file__).resolve().parent.parent
QUADRANTS_DIR = REPO_ROOT / "data" / "renders" / "quadrants"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "golden" / "candidates"

# Conservative per-1K-image standard API estimates (USD) for client-side budget guard
MODEL_EST_COST_1K: dict[str, float] = {
    "gemini-nano-banana-3": 0.036,
    "gemini-nano-banana-2.1": 0.036,
    "gemini-3.1-flash-image": 0.070,
    "gemini-3.1-flash-lite-image": 0.030,
    "gemini-3-pro-image": 0.138,
    "gemini-2.5-flash-image": 0.042,
}


def stitch_2x2_from_quadrants(qx: int, qy: int, out_path: Path) -> bool:
    """Assemble a pixel-exact 1024x1024 2x2 tile from cached 512x512 quadrant PNGs."""
    paths = [
        QUADRANTS_DIR / f"q_{qx + dx}_{qy + dy}.png"
        for dy in (0, 1)
        for dx in (0, 1)
    ]
    if not all(p.exists() for p in paths):
        return False

    imgs = [Image.open(p).convert("RGBA") for p in paths]
    qpx = imgs[0].width
    canvas = Image.new("RGBA", (qpx * 2, qpx * 2))
    canvas.paste(imgs[0], (0, 0))
    canvas.paste(imgs[1], (qpx, 0))
    canvas.paste(imgs[2], (0, qpx))
    canvas.paste(imgs[3], (qpx, qpx))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return True


def ensure_seed_render(seed: SeedTile, out_dir: Path, force: bool = False) -> Path:
    """Return path to `<id>_render.png`, stitching from quadrants or invoking munich-pixel."""
    render_path = out_dir / f"{seed.id}_render.png"
    if render_path.exists() and not force:
        return render_path

    if stitch_2x2_from_quadrants(seed.qx, seed.qy, render_path):
        return render_path

    # Fallback: invoke Rust renderer directly
    bin_path = REPO_ROOT / "target" / "release" / "munich-pixel"
    if not bin_path.exists():
        raise FileNotFoundError(
            f"Missing quadrant PNGs for ({seed.qx}, {seed.qy}) and {bin_path} not built."
        )
    cmd = [
        str(bin_path),
        "render",
        "--qx",
        str(seed.qx),
        "--qy",
        str(seed.qy),
        "--out",
        str(render_path),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return render_path


def make_compare_strip(render_path: Path, pixel_path: Path, compare_path: Path) -> None:
    """Save a 2048x1024 side-by-side comparison PNG (3D render left, pixel art right)."""
    left = Image.open(render_path).convert("RGB")
    right = Image.open(pixel_path).convert("RGB")
    if right.size != left.size:
        right = right.resize(left.size, Image.Resampling.NEAREST)
    w, h = left.size
    strip = Image.new("RGB", (w * 2, h))
    strip.paste(left, (0, 0))
    strip.paste(right, (w, 0))
    strip.save(compare_path)


def cmd_prepare(args: argparse.Namespace) -> None:
    seeds = select_seeds(tier=args.tier, ids=args.ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, seed in enumerate(seeds, 1):
        path = ensure_seed_render(seed, out_dir, force=args.force)
        print(
            f"  [{idx:>2}/{len(seeds)}] ready  {seed.id:<32} q=({seed.qx:>3},{seed.qy:>3}) -> {path.relative_to(REPO_ROOT)}"
        )
    print(f"Prepared {len(seeds)} seed 3D renders in {out_dir}.")


def cmd_generate(args: argparse.Namespace) -> None:
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Error: GEMINI_API_KEY not found in environment or .env")

    from google import genai
    from google.genai import types

    seeds = select_seeds(tier=args.tier, ids=args.ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    style_refs: list[tuple[Path, Image.Image]] = []
    for ref_str in args.style_ref or []:
        ref_path = Path(ref_str)
        if not ref_path.exists():
            sys.exit(f"Error: style reference not found: {ref_path}")
        style_refs.append((ref_path, Image.open(ref_path).convert("RGB")))

    est_per_img = MODEL_EST_COST_1K.get(args.model, 0.05)
    todo = [
        s
        for s in seeds
        if args.force or not (out_dir / f"{s.id}_pixel.png").exists()
    ]
    projected_cost = len(todo) * est_per_img

    print(
        f"Model: {args.model} | Seeds selected: {len(seeds)} ({len(todo)} to generate, "
        f"{len(seeds) - len(todo)} cached) | Style refs: {len(style_refs)}"
    )
    print(
        f"Estimated spend: ~${projected_cost:.2f} (budget cap: ${args.max_cost:.2f})"
    )
    if projected_cost > args.max_cost:
        sys.exit(
            f"Aborted: estimated cost ${projected_cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. "
            f"Pass a higher --max-cost or select fewer tiles."
        )
    if args.dry_run:
        print("Dry run complete — no API calls made.")
        return

    client = genai.Client(api_key=api_key)
    spent_est = 0.0
    generated_count = 0

    for idx, seed in enumerate(seeds, 1):
        render_path = ensure_seed_render(seed, out_dir, force=False)
        pixel_path = out_dir / f"{seed.id}_pixel.png"
        compare_path = out_dir / f"{seed.id}_compare.png"
        meta_path = out_dir / f"{seed.id}_meta.json"

        if pixel_path.exists() and not args.force:
            print(f"  [{idx:>2}/{len(seeds)}] cached  {seed.id}")
            continue

        if spent_est + est_per_img > args.max_cost + 1e-6:
            print(
                f"Stopped before {seed.id}: budget cap ${args.max_cost:.2f} reached "
                f"(estimated spend ${spent_est:.2f})."
            )
            break

        prompt = build_seed_prompt(
            region_hint=seed.hint,
            has_style_refs=bool(style_refs),
            prompt_mode=args.prompt_mode,
        )
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]

        render_img = Image.open(render_path).convert("RGB")
        contents: list[object] = [img for _, img in style_refs]
        contents.append(render_img)
        contents.append(prompt)

        t0 = time.monotonic()
        last_err: Exception | None = None
        response = None
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=args.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(
                            aspect_ratio="1:1",
                            image_size="1K",
                        ),
                    ),
                )
                break
            except Exception as exc:
                last_err = exc
                wait_s = 3 * attempt
                print(
                    f"  [retry {attempt}/3] {seed.id}: {exc} — sleeping {wait_s}s ..."
                )
                time.sleep(wait_s)

        if response is None:
            raise RuntimeError(f"Failed to generate {seed.id}: {last_err}")

        saved = False
        for part in response.parts or []:
            if part.inline_data is not None:
                out_img = part.as_image()
                out_img.save(pixel_path)
                # Ensure exact 1024x1024 RGB PNG on disk
                checked = Image.open(pixel_path).convert("RGB")
                if checked.size != render_img.size:
                    checked = checked.resize(
                        render_img.size, Image.Resampling.NEAREST
                    )
                    checked.save(pixel_path)
                saved = True
                break

        if not saved:
            text_parts = [p.text for p in (response.parts or []) if getattr(p, "text", None)]
            raise RuntimeError(
                f"Model returned no image for {seed.id}. Text: {' | '.join(text_parts)}"
            )

        make_compare_strip(render_path, pixel_path, compare_path)
        elapsed = time.monotonic() - t0
        spent_est += est_per_img
        generated_count += 1

        usage = getattr(response, "usage_metadata", None)
        usage_dict = {
            "prompt_token_count": getattr(usage, "prompt_token_count", None),
            "candidates_token_count": getattr(usage, "candidates_token_count", None),
            "total_token_count": getattr(usage, "total_token_count", None),
        }
        meta = {
            "id": seed.id,
            "qx": seed.qx,
            "qy": seed.qy,
            "category": seed.category,
            "tier": seed.tier,
            "model": args.model,
            "prompt_mode": args.prompt_mode,
            "prompt_hash": prompt_hash,
            "style_refs": [str(p) for p, _ in style_refs],
            "elapsed_sec": round(elapsed, 2),
            "usage": usage_dict,
            "est_cost_usd": est_per_img,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        print(
            f"  [{idx:>2}/{len(seeds)}] done    {seed.id:<30} ({elapsed:.1f}s | "
            f"tokens={usage_dict['total_token_count']} | cum~${spent_est:.2f})"
        )

    print(
        f"Finished: generated {generated_count} tile(s), estimated spend ~${spent_est:.2f}."
    )
    build_review_gallery(out_dir)


def _make_genai_client():
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Error: GEMINI_API_KEY not found in environment or .env")
    from google import genai

    return genai.Client(api_key=api_key)


def _upload_png_with_retry(client, path: Path, display_name: str):
    from google.genai import types

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            return client.files.upload(
                file=str(path),
                config=types.UploadFileConfig(
                    display_name=display_name,
                    mime_type="image/png",
                ),
            )
        except Exception as exc:
            last_err = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed uploading {path}: {last_err}")


def cmd_batch_submit(args: argparse.Namespace) -> None:
    from google.genai import types

    seeds = select_seeds(tier=args.tier, ids=args.ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "_batch_state.json"

    if state_path.exists() and not args.force:
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        prev_state = prev.get("state", "UNKNOWN")
        if prev_state not in {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }:
            sys.exit(
                f"Existing active batch job recorded in {state_path}: "
                f"{prev.get('job_name')} (state={prev_state}). "
                f"Run batch-status / batch-fetch or pass --force to submit a new job."
            )

    style_ref_paths: list[Path] = []
    for ref_str in args.style_ref or []:
        ref_path = Path(ref_str)
        if not ref_path.exists():
            sys.exit(f"Error: style reference not found: {ref_path}")
        style_ref_paths.append(ref_path)

    todo = [
        s
        for s in seeds
        if args.force or not (out_dir / f"{s.id}_pixel.png").exists()
    ]
    if not todo:
        print(f"All {len(seeds)} selected tile(s) already have _pixel.png in {out_dir}.")
        return

    missing_renders = [
        s.id for s in todo if not (out_dir / f"{s.id}_render.png").exists()
    ]
    if missing_renders:
        sys.exit(
            f"Error: {len(missing_renders)} tile(s) missing _render.png in {out_dir}: "
            f"{missing_renders[:5]}"
        )

    est_per_img = MODEL_EST_COST_1K.get(args.model, 0.05) * 0.5
    projected_cost = len(todo) * est_per_img
    print(
        f"[BATCH 50% OFF] Model: {args.model} | Tiles: {len(todo)} to submit "
        f"({len(seeds) - len(todo)} already cached) | Style refs: {len(style_ref_paths)}"
    )
    print(
        f"Estimated batch spend: ~${projected_cost:.2f} (budget cap: ${args.max_cost:.2f})"
    )
    if projected_cost > args.max_cost:
        sys.exit(
            f"Aborted: estimated batch cost ${projected_cost:.2f} exceeds "
            f"--max-cost ${args.max_cost:.2f}."
        )
    if args.dry_run:
        print("Dry run complete — no uploads or batch jobs created.")
        return

    client = _make_genai_client()

    print(f"Uploading {len(style_ref_paths)} style reference PNG(s)...")
    style_ref_parts: list[dict[str, object]] = []
    for p in style_ref_paths:
        up = _upload_png_with_retry(client, p, display_name=f"style_ref_{p.stem}")
        style_ref_parts.append(
            {"fileData": {"fileUri": up.uri, "mimeType": up.mime_type or "image/png"}}
        )

    jsonl_path = out_dir / "_batch_requests.jsonl"
    prompt_hashes: dict[str, str] = {}
    print(f"Uploading {len(todo)} target render PNG(s) and building JSONL...")
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, seed in enumerate(todo, 1):
            render_path = out_dir / f"{seed.id}_render.png"
            up = _upload_png_with_retry(
                client, render_path, display_name=f"render_{seed.id}"
            )
            prompt = build_seed_prompt(
                region_hint=seed.hint,
                has_style_refs=bool(style_ref_parts),
                prompt_mode=args.prompt_mode,
            )
            prompt_hashes[seed.id] = hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest()[:12]

            parts = [
                *style_ref_parts,
                {
                    "fileData": {
                        "fileUri": up.uri,
                        "mimeType": up.mime_type or "image/png",
                    }
                },
                {"text": prompt},
            ]
            row = {
                "key": seed.id,
                "request": {
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {
                        "responseModalities": ["IMAGE"],
                        "imageConfig": {
                            "aspectRatio": "1:1",
                            "imageSize": "1K",
                        },
                    },
                },
            }
            fh.write(json.dumps(row) + "\n")
            if idx % 10 == 0 or idx == len(todo):
                print(f"  uploaded {idx}/{len(todo)} renders")

    display_name = args.display_name or f"munich-pixel-{args.tier}-{len(todo)}t"
    jsonl_up = client.files.upload(
        file=str(jsonl_path),
        config=types.UploadFileConfig(
            display_name=display_name,
            mime_type="jsonl",
        ),
    )
    print(f"Uploaded JSONL: {jsonl_up.name} ({jsonl_path.stat().st_size} bytes)")

    batch_job = client.batches.create(
        model=args.model,
        src=jsonl_up.name,
        config={"display_name": display_name},
    )
    state_name = getattr(batch_job.state, "name", str(batch_job.state))
    state = {
        "job_name": batch_job.name,
        "display_name": display_name,
        "state": state_name,
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "style_refs": [str(p) for p in style_ref_paths],
        "tile_ids": [s.id for s in todo],
        "prompt_hashes": prompt_hashes,
        "est_per_img_usd": est_per_img,
        "est_total_usd": round(projected_cost, 3),
        "jsonl_file_name": jsonl_up.name,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"Submitted batch job: {batch_job.name}")
    print(f"Initial state: {state_name} | Saved state -> {state_path}")


def _resolve_batch_job(out_dir: Path, job_name_arg: str | None) -> tuple[str, dict]:
    state_path = out_dir / "_batch_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {}
    )
    job_name = job_name_arg or state.get("job_name")
    if not job_name:
        sys.exit(
            f"Error: no --job-name provided and {state_path} not found."
        )
    return job_name, state


def cmd_batch_status(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    job_name, state = _resolve_batch_job(out_dir, args.job_name)
    client = _make_genai_client()
    job = client.batches.get(name=job_name)
    state_name = getattr(job.state, "name", str(job.state))
    stats = getattr(job, "batch_stats", None)
    dest = getattr(job, "dest", None)
    print(f"Job:   {job.name}")
    print(f"State: {state_name}")
    if stats is not None:
        print(f"Stats: {stats}")
    if dest is not None and getattr(dest, "file_name", None):
        print(f"Dest:  {dest.file_name}")
    if getattr(job, "error", None):
        print(f"Error: {job.error}")

    if state:
        state["state"] = state_name
        state["checked_at"] = datetime.now(timezone.utc).isoformat()
        (out_dir / "_batch_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )


def cmd_batch_fetch(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    job_name, state = _resolve_batch_job(out_dir, args.job_name)
    client = _make_genai_client()
    job = client.batches.get(name=job_name)
    state_name = getattr(job.state, "name", str(job.state))
    print(f"Job: {job.name} | State: {state_name}")
    if state_name != "JOB_STATE_SUCCEEDED":
        sys.exit(f"Job is not succeeded yet (state={state_name}).")

    dest_file = getattr(getattr(job, "dest", None), "file_name", None)
    if not dest_file:
        sys.exit("Error: batch job succeeded but dest.file_name is empty.")

    print(f"Downloading batch output {dest_file} ...")
    raw_bytes = client.files.download(file=dest_file)
    seed_by_id = {s.id: s for s in SEED_TILES}
    est_per_img = float(
        state.get("est_per_img_usd", MODEL_EST_COST_1K.get("gemini-nano-banana-3", 0.036) * 0.5)
    )
    prompt_hashes = state.get("prompt_hashes", {})
    model_name = state.get("model", "gemini-nano-banana-3")
    prompt_mode = state.get("prompt_mode", "g3d")
    style_refs = state.get("style_refs", [])

    saved_count = 0
    failed: list[tuple[str, str]] = []

    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        key = str(entry.get("key", ""))
        if "response" not in entry:
            failed.append((key, f"status={entry.get('status')}"))
            continue

        resp = entry["response"]
        cands = resp.get("candidates") or []
        if not cands:
            failed.append((key, "no candidates"))
            continue

        parts = (cands[0].get("content") or {}).get("parts") or []
        img_b64 = None
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                img_b64 = inline["data"]
                break

        if not img_b64:
            reason = cands[0].get("finishReason", "no inlineData")
            failed.append((key, str(reason)))
            continue

        render_path = out_dir / f"{key}_render.png"
        pixel_path = out_dir / f"{key}_pixel.png"
        compare_path = out_dir / f"{key}_compare.png"
        meta_path = out_dir / f"{key}_meta.json"

        img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
        if render_path.exists():
            ref_size = Image.open(render_path).size
            if img.size != ref_size:
                img = img.resize(ref_size, Image.Resampling.NEAREST)
        img.save(pixel_path)
        if render_path.exists():
            make_compare_strip(render_path, pixel_path, compare_path)

        usage_raw = resp.get("usageMetadata") or {}
        usage_dict = {
            "prompt_token_count": usage_raw.get("promptTokenCount"),
            "candidates_token_count": usage_raw.get("candidatesTokenCount"),
            "total_token_count": usage_raw.get("totalTokenCount"),
        }
        seed = seed_by_id.get(key)
        meta = {
            "id": key,
            "qx": seed.qx if seed else None,
            "qy": seed.qy if seed else None,
            "category": seed.category if seed else None,
            "tier": seed.tier if seed else None,
            "model": model_name,
            "prompt_mode": prompt_mode,
            "prompt_hash": prompt_hashes.get(key),
            "style_refs": style_refs,
            "batch_job": job.name,
            "usage": usage_dict,
            "est_cost_usd": round(est_per_img, 4),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        saved_count += 1

    print(f"Saved {saved_count} pixel tile(s) to {out_dir}. Failed: {len(failed)}")
    for k, reason in failed:
        print(f"  FAILED {k}: {reason}")
    if state:
        state["state"] = state_name
        state["fetched_at"] = datetime.now(timezone.utc).isoformat()
        state["saved_count"] = saved_count
        state["failed"] = failed
        (out_dir / "_batch_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )
    build_review_gallery(out_dir)


def build_review_gallery(out_dir: Path) -> Path:
    """Write a self-contained HTML side-by-side & overlay-slider QA gallery."""
    cards: list[str] = []
    sub_name = out_dir.name
    for seed in SEED_TILES:
        render_p = out_dir / f"{seed.id}_render.png"
        pixel_p = out_dir / f"{seed.id}_pixel.png"
        if not (render_p.exists() and pixel_p.exists()):
            continue
        meta_p = out_dir / f"{seed.id}_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        model = html.escape(str(meta.get("model", "")))
        rel_r = f"{sub_name}/{render_p.name}"
        rel_p = f"{sub_name}/{pixel_p.name}"
        cards.append(
            f"""
            <article class="card" data-id="{html.escape(seed.id)}" data-cat="{html.escape(seed.category)}">
              <header>
                <div><strong>{html.escape(seed.id)}</strong> <span class="tag">{html.escape(seed.category)}</span> <span class="tag">{html.escape(seed.tier)}</span></div>
                <div class="meta">q=({seed.qx}, {seed.qy}) · {model}</div>
              </header>
              <div class="pair">
                <figure><img src="{rel_r}" loading="lazy" /><figcaption>3D Render</figcaption></figure>
                <figure><img src="{rel_p}" loading="lazy" /><figcaption>Pixel Art</figcaption></figure>
              </div>
              <div class="overlay-wrap">
                <div class="overlay-box">
                  <img class="base" src="{rel_r}" loading="lazy" />
                  <img class="top" src="{rel_p}" loading="lazy" style="opacity:1" />
                </div>
                <label>Alignment Blend: <input type="range" min="0" max="100" value="100" oninput="this.closest('.overlay-wrap').querySelector('.top').style.opacity = this.value/100" /></label>
              </div>
            </article>
            """
        )

    gallery_path = out_dir.parent / "review.html"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Munich Pixel — Phase 3 Golden Seed QA Gallery</title>
<style>
  body {{ margin: 0; background: #14181f; color: #e6edf3; font-family: system-ui, sans-serif; padding: 20px; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  p.sub {{ margin: 0 0 20px; color: #9aa7b8; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(640px, 1fr)); gap: 18px; }}
  .card {{ background: #1c222b; border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; padding: 12px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 13px; }}
  .tag {{ background: rgba(88,166,255,0.16); color: #9ecbff; padding: 2px 6px; border-radius: 999px; font-size: 11px; margin-left: 4px; }}
  .meta {{ color: #8b949e; font-family: ui-monospace, monospace; font-size: 11px; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  figure {{ margin: 0; }}
  figure img {{ width: 100%; display: block; border-radius: 6px; image-rendering: pixelated; }}
  figcaption {{ font-size: 11px; color: #8b949e; margin-top: 4px; text-align: center; }}
  .overlay-wrap {{ margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 10px; }}
  .overlay-box {{ position: relative; width: 100%; aspect-ratio: 1/1; overflow: hidden; border-radius: 6px; }}
  .overlay-box img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; image-rendering: pixelated; }}
  label {{ display: flex; align-items: center; gap: 10px; margin-top: 6px; font-size: 12px; color: #b8c4d0; }}
  input[type=range] {{ flex: 1; }}
</style>
</head>
<body>
  <h1>Munich Pixel — Phase 3 Golden Seed QA Gallery ({len(cards)} pairs)</h1>
  <p class="sub">Use the alignment slider under each pair to verify pixel-exact geometric lock between the 3D render and generated pixel art.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    gallery_path.write_text(page, encoding="utf-8")
    print(f"Updated QA review gallery ({len(cards)} pairs) -> {gallery_path}")
    return gallery_path


def cmd_gallery(args: argparse.Namespace) -> None:
    build_review_gallery(Path(args.out_dir))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Munich Pixel Phase 3 — Golden Seed Generator & QA Gallery"
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Directory for candidate renders and generated pixel art",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Assemble 1024x1024 3D seed renders")
    p_prep.add_argument("--tier", default="hero", choices=["hero", "core", "all"])
    p_prep.add_argument("--ids", nargs="+", help="Explicit seed IDs to prepare")
    p_prep.add_argument("--force", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_gen = sub.add_parser("generate", help="Generate pixel-art pairs via Gemini API")
    p_gen.add_argument("--tier", default="hero", choices=["hero", "core", "all"])
    p_gen.add_argument("--ids", nargs="+", help="Explicit seed IDs to generate")
    p_gen.add_argument("--model", default="gemini-nano-banana-3")
    p_gen.add_argument(
        "--prompt-mode",
        default="lod2",
        choices=["lod2", "g3d"],
        help="Prompt strategy: lod2 (open-data LoD2+OSM) or g3d (Google Photorealistic 3D Tiles)",
    )
    p_gen.add_argument(
        "--style-ref",
        action="append",
        help="Optional approved pixel-art image(s) to anchor palette and pixel scale",
    )
    p_gen.add_argument("--max-cost", type=float, default=1.00)
    p_gen.add_argument("--force", action="store_true")
    p_gen.add_argument("--dry-run", action="store_true")
    p_gen.set_defaults(func=cmd_generate)

    p_bs = sub.add_parser(
        "batch-submit",
        help="Submit a 50%-off Gemini Batch API job for missing tiles",
    )
    p_bs.add_argument("--tier", default="core", choices=["hero", "core", "all"])
    p_bs.add_argument("--ids", nargs="+", help="Explicit seed IDs to include")
    p_bs.add_argument("--model", default="gemini-nano-banana-3")
    p_bs.add_argument("--prompt-mode", default="g3d", choices=["lod2", "g3d"])
    p_bs.add_argument("--style-ref", action="append")
    p_bs.add_argument("--display-name", default=None)
    p_bs.add_argument("--max-cost", type=float, default=1.50)
    p_bs.add_argument("--force", action="store_true")
    p_bs.add_argument("--dry-run", action="store_true")
    p_bs.set_defaults(func=cmd_batch_submit)

    p_bst = sub.add_parser("batch-status", help="Check status of submitted Gemini Batch job")
    p_bst.add_argument("--job-name", default=None)
    p_bst.set_defaults(func=cmd_batch_status)

    p_bf = sub.add_parser(
        "batch-fetch",
        help="Download and decode completed Gemini Batch job outputs",
    )
    p_bf.add_argument("--job-name", default=None)
    p_bf.set_defaults(func=cmd_batch_fetch)

    p_gal = sub.add_parser("gallery", help="Build interactive QA gallery review.html")
    p_gal.set_defaults(func=cmd_gallery)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
