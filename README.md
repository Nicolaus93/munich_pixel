# Munich Pixel

A zoomable **786-megapixel** (`30,720 × 25,600 px`, `60 × 50` = `3,000` quadrants) isometric pixel-art map of Full Metro Munich in the style of late-90s / early-2000s city builders (*SimCity 2000*, *RollerCoaster Tycoon*), inspired by [`cannoneyed/isometric-nyc`](https://github.com/cannoneyed/isometric-nyc).

Covers `9.6 km` E–W × `16.0 km` N–S across all **33 Munich landmarks** — from Allianz Arena & BMW Welt / Olympiapark in the north to Tierpark Hellabrunn & Perlacher Forst in the south, and Schloss Nymphenburg / Pasing in the west to Messe München / Riemer Park in the east.

---

## Architecture

- **Rust Workspace (`crates/`):**
  - `mp-core` — `EPSG:25832` (UTM 32N) ↔ 2:1 orthographic isometric quadrant projection (`512×512` quadrants / `1024×1024` `2×2` generation windows), SQLite state store (`rusqlite`), seam-free legality validator, wavefront strip planner, and a streaming multi-threaded **Deep Zoom Image (DZI)** pyramid exporter (`crates/mp-core/src/dzi.rs`).
  - `mp-geo` — Parallel streaming `quick-xml` parser for Bavaria LDBV LoD2 CityGML (`CC BY 4.0`), 3D planar polygon triangulation (`earcutr` with courtyard hole support), global smooth ground heightfield (`terrain.mpterrain`), and zstd-compressed 250 m spatial mesh chunks.
  - `mp-render` — Native headless `wgpu` (Vulkan / software fallback) orthographic isometric renderer featuring world-snapped `2048×2048` 3×3 PCF shadows, Munich architectural materials, OSM ground context, 3D tree canopies, and padded `2×` SSAA crease outlines.
  - `mp-cli` — `munich-pixel` CLI binary tying ingestion, planning, rendering, seam verification, and streaming DZI export together.
- **Google Photorealistic 3D Tiles Capture (`tools/g3d/`):**
  - Headless Playwright + Three.js (`3d-tiles-renderer`) orthographic capture harness (`tools/g3d/capture.mjs`) that renders exact `1024×1024` (`2×2` quadrant) North-up `30°`-elevation 3D aerial tiles and slices them directly into `512×512` `q_<qx>_<qy>.png` quadrants.
- **Python ML & Cloud Stitching Layer (`ml/`):**
  - `ml/seeds.py`, `ml/prompts.py`, `ml/seed_generate.py` — 50 curated Munich seed locations + Gemini golden pixel-art pair generator & HTML review gallery.
  - `ml/prepare_dataset.py` — Packages golden 3D→pixel pairs + 50/50 directional infill pairs for `ostris/ai-toolkit`.
  - `ml/modal_train.py`, `ml/modal_eval.py` — Serverless H100 LoRA fine-tuning (`Qwen/Qwen-Image-Edit-2511`, rank 32, trigger `<munich_pixel>`) and held-out validation on Modal.
  - `ml/modal_stitch.py` — Multi-GPU Modal H100 radial center-outward seam-free wavefront stitcher (seeded at Marienplatz `(0, 0)`, fused LoRA + optional `lightx2v/Qwen-Image-Edit-2511-Lightning` 4-step/8-step acceleration, resumable volume commits).
  - `ml/qa_scan.py` — Automated per-quadrant anomaly scanner (`fidelity_l1`, neighbor `clone_score`, 4-edge `seam_ratio`) outputting `qa_scores.json` for the interactive viewer.
  - `ml/modal_repair.py` — Surgical patch repair engine on Modal H100: repairs only user-flagged tiles using centered `1024×1024` 4-sided clean-border infill, `15-step` non-Lightning fused LoRA with `true_cfg_scale=4.0`, and an in-loop fidelity guard with pure-3D fallback.
- **Interactive Gigapixel Map & QA Viewer (`web/viewer/`):**
  - Vite + TypeScript + OpenSeaDragon viewer with crisp nearest-neighbor pixel zoom, 33 searchable Munich landmarks, live 3D comparison swipe/blend (`C`), and an integrated **QA Tile-Marking Mode (`Q`)** backed by a 60 FPS canvas overlay and local `/api/marked-tiles` persistence.

---

## Configuration

All map geometry, camera angles, scale, and Munich landmarks live in [`config/munich.toml`](config/munich.toml):

- **CRS:** `EPSG:25832` (ETRS89 / UTM Zone 32N) + `DHHN2016` elevation
- **Origin `(0, 0)`:** Marienplatz (`E 691603.2, N 5334752.7, Z 515.0`)
- **Projection:** Orthographic North-up (`azimuth_deg = 0.0°`, `elevation_deg = 30.0°`, classic `2:1` foreshortening)
- **Scale:** `512 px` per `160 m` E–W × `320 m` N–S quadrant (`0.3125 m/px`; `320 m × 640 m` per `1024×1024` `2×2` tile)
- **Full Metro Munich Footprint:** `qx ∈ [-36, 23]` (`60` cols) × `qy ∈ [-30, 19]` (`50` rows) = `3,000` quadrants (`30,720 × 25,600 px`, `786 MP`)

---

## Prerequisites & Setup

### System Tools
- **Rust** (Edition 2024 / `rustc >= 1.85`)
- **Node.js** (`>= 20`) + `npm`
- **Python** (`>= 3.11`) + [`uv`](https://docs.astral.sh/uv/)
- **Modal CLI** account (`uv run --project ml modal setup`) for cloud H100 training, stitching, and surgical repair
- Optional (for the offline Rust `wgpu` renderer): Vulkan-capable GPU or Mesa `lavapipe`, plus `curl`

### Install Dependencies & Build

```bash
# 1. Build optimized Rust CLI & run workspace unit tests
cargo test --workspace
cargo build --release

# 2. Install Python ML dependencies (Modal, Pillow, python-dotenv, PyYAML, etc.)
uv sync --project ml
uv run --project ml modal setup

# 3. Install Google 3D Tiles capture dependencies (Playwright + Three.js)
npm --prefix tools/g3d install

# 4. Install OpenSeaDragon web viewer dependencies
npm --prefix web/viewer install
```

### API Keys (`.env`, gitignored)

Create a `.env` file in the repository root (never committed):

```bash
GOOGLE_MAPS_API_KEY=...   # Google Map Tiles API (Photorealistic 3D Tiles)
GEMINI_API_KEY=...        # Gemini API (Phase 3 golden seed generation only)
```

---

## Full End-to-End Pipeline

### Stage 1 — Capture Orthographic 3D Base Quadrants (`tools/g3d/capture.mjs`)

Generate a serpentine manifest of `2×2` blocks covering Full Metro Munich (`qx ∈ [-36, 23], qy ∈ [-30, 19]` → `750` `2×2` blocks = `3,000` `512×512` quadrants) and capture directly into `data/stitch/munich_full_l4/renders/`:

```bash
# 1. Generate serpentine 2x2 capture manifest (750 blocks -> 3,000 quadrants)
python3 - <<'PY'
import json
from pathlib import Path
blocks = []
for row_idx, qy in enumerate(range(-30, 20, 2)):
    qxs = list(range(-36, 24, 2))
    if row_idx % 2 == 1:
        qxs.reverse()
    for qx in qxs:
        blocks.append({"id": f"b_{qx}_{qy}", "qx": qx, "qy": qy})
out = Path("data/stitch/munich_full_l4/capture_manifest.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(blocks))
print(f"Wrote {len(blocks)} blocks ({len(blocks)*4} quadrants) -> {out}")
PY

# 2. Capture all 3D quadrants (resumable via --skip-existing)
node tools/g3d/capture.mjs \
  --key-file .env \
  --manifest data/stitch/munich_full_l4/capture_manifest.json \
  --quads-dir data/stitch/munich_full_l4/renders \
  --size 1024 --dpr 2 --skip-existing
```

---

### Stage 2 — Golden Seed Dataset & LoRA Fine-Tuning (`ml/`)

Generate 50 curated Munich golden 3D→pixel training pairs via Gemini, package full-tile + 50/50 directional infill examples, and train the `Qwen/Qwen-Image-Edit-2511` LoRA (`<munich_pixel>`) on Modal H100:

```bash
# 1. Prepare 1024x1024 seed renders & generate golden pixel-art pairs (budget-guarded)
uv run --project ml python ml/seed_generate.py prepare --tier all
uv run --project ml python ml/seed_generate.py generate --tier hero --max-cost 0.50
uv run --project ml python ml/seed_generate.py generate \
  --tier core \
  --style-ref data/golden/candidates/altstadt_marienplatz_pixel.png \
  --max-cost 3.00
uv run --project ml python ml/seed_generate.py gallery

# 2. Package approved pairs into ostris/ai-toolkit format (full + 50/50 infill)
uv run --project ml python ml/prepare_dataset.py

# 3. Upload training pack to Modal Volume
uv run --project ml modal volume put munich-pixel-vol \
  data/golden/train_pack /dataset

# 4. Fine-tune Qwen/Qwen-Image-Edit-2511 LoRA (rank 32, 2000 steps) on Modal H100
uv run --project ml modal run --detach ml/modal_train.py \
  --model qwen-edit-2511 --steps 2000

# 5. (Optional) Evaluate trained LoRA on held-out validation tiles
uv run --project ml modal run ml/modal_eval.py
```

---

### Stage 3 — City-Scale Seamless Wavefront Stitching (`ml/modal_stitch.py`)

Pack the `3,000` 3D base quadrants into a tar archive (fast single-file upload to Modal Volume), run radial center-outward wavefront stitching seeded at Marienplatz `(0, 0)` across parallel H100 workers, and download the stitched quadrants:

```bash
# 1. Pack & upload 3D base renders to Modal Volume
tar -cf data/stitch/munich_full_l4/renders.tar \
  -C data/stitch/munich_full_l4/renders .
uv run --project ml modal volume put --force munich-pixel-vol \
  data/stitch/munich_full_l4/renders.tar \
  /stitch/munich_full_l4/renders.tar

# 2. Launch multi-GPU H100 radial wavefront stitching (4-step Lightning, resumable)
uv run --project ml modal run --detach ml/modal_stitch.py \
  --job-name munich_full_l4 \
  --renders-job munich_full_l4 \
  --min-qx -36 --max-qx 23 --min-qy -30 --max-qy 19 \
  --seed-qx 0 --seed-qy 0 \
  --lightning 4step --workers 8 --commit-every 5

# 3. Download stitched quadrants & seam report
uv run --project ml modal volume get --force munich-pixel-vol \
  /stitch/munich_full_l4/quadrants data/stitch/munich_full_l4/out/quadrants
uv run --project ml modal volume get --force munich-pixel-vol \
  /stitch/munich_full_l4/seam_report.json data/stitch/munich_full_l4/out/seam_report.json
```

---

### Stage 4 — Streaming DZI Export & Interactive Viewer (`mp-cli` + `web/viewer`)

Export both the `30,720 × 25,600 px` pixel-art map (`munich.dzi`) and the companion 3D comparison pyramid (`compare.dzi`) directly from `512×512` quadrants using the streaming low-RAM Rust exporter (~20–25 s per 786 MP pyramid):

```bash
# Export 786 MP pixel-art + 3D compare DZI pyramids into web/viewer/public/dzi/
./target/release/munich-pixel export-dzi \
  --quads-dir data/stitch/munich_full_l4/out/quadrants \
  --compare-quads-dir data/stitch/munich_full_l4/renders \
  --out-dir web/viewer/public/dzi \
  --name munich \
  --title "Munich Pixel — Full Metro (30,720×25,600)"

# Start the interactive OpenSeaDragon viewer (http://127.0.0.1:5173/)
npm --prefix web/viewer run dev
```

---

### Stage 5 — Automated QA Scan, Interactive Tile-Marking & Surgical Patch Repair

Fast 4-step zero-CFG Lightning stitching can occasionally drift or clone-cascade on low-structure regions (large forests, open fields, lakes). You can find, mark, and surgically repair **only** those tiles without re-stitching the city:

```bash
# 1. Run automated QA anomaly scan (~2s for 3,000 quadrants)
#    Computes fidelity_l1, clone_score, and 4-edge seam_ratio -> qa_scores.json
uv run --project ml python ml/qa_scan.py \
  --renders-dir data/stitch/munich_full_l4/renders \
  --quads-dir data/stitch/munich_full_l4/out/quadrants \
  --min-qx -36 --max-qx 23 --min-qy -30 --max-qy 19 \
  --out web/viewer/public/dzi/qa_scores.json
```

2. Open `http://127.0.0.1:5173/` and press **`Q`** to enter **QA Tile-Marking Mode**:
   - Inspect flagged red (`high`) and amber (`medium`) tiles using **`[` / `]`** to tour anomalies and **`C`** to swipe/compare against the 3D source.
   - **Click** any quadrant to toggle marking; **`Shift+Drag`** to box-mark; **`Alt+Drag`** to box-unmark.
   - Click **Save `bad_tiles.json`** (also auto-saved via Vite's `/api/marked-tiles` endpoint to `data/stitch/munich_full_l4/bad_tiles.json`).

3. Run **15-step `CFG=4.0` surgical patch repair** on Modal H100 (centered `1024×1024` 4-sided 256 px clean-border infill + in-loop fidelity guard + non-8-adjacent parallel waves):

```bash
# Repair marked tiles safely into /stitch/munich_full_l4/repair_pass1/
# (or pass --in-place to update /stitch/munich_full_l4/quadrants directly)
uv run --project ml modal run --detach ml/modal_repair.py \
  --job-name munich_full_l4 \
  --bad-tiles-json data/stitch/munich_full_l4/bad_tiles.json \
  --out-subdir repair_pass1 \
  --steps 15 --guidance-scale 4.0 --max-fidelity-l1 40.0 --workers 6

# Download repaired quadrants, back up originals, and merge into local quadrants/
uv run --project ml modal volume get --force munich-pixel-vol \
  /stitch/munich_full_l4/repair_pass1 data/stitch/munich_full_l4/repair_pass1

mkdir -p data/stitch/munich_full_l4/backup_pre_repair
for f in data/stitch/munich_full_l4/repair_pass1/q_*.png; do
  base="$(basename "$f")"
  cp -n "data/stitch/munich_full_l4/out/quadrants/$base" "data/stitch/munich_full_l4/backup_pre_repair/$base"
  cp -f "$f" "data/stitch/munich_full_l4/out/quadrants/$base"
done

# Re-export the DZI pyramid and refresh QA scores
./target/release/munich-pixel export-dzi \
  --quads-dir data/stitch/munich_full_l4/out/quadrants \
  --compare-quads-dir data/stitch/munich_full_l4/renders \
  --out-dir web/viewer/public/dzi \
  --name munich \
  --title "Munich Pixel — Full Metro (30,720×25,600)"

uv run --project ml python ml/qa_scan.py
```

Repeat Stage 5 as needed until all remaining edge cases are clean.

---

### Stage 6 — Publish Static Site to Cloudflare Pages (`tools/build_cf_site.py`)

Bundle the production viewer (with local QA controls hidden) alongside a pixel-only `512×512` WebP (`q=92`) Deep Zoom pyramid (`4,038` files, `~400 MiB` — well within Cloudflare Pages' Free tier of `20,000` files, `25 MiB`/file, and unlimited static bandwidth) and deploy with Wrangler:

```bash
# 1. Stream-build 512x512 WebP DZI + production Vite bundle + edge-caching _headers
python3 tools/build_cf_site.py --quality 92

# 2. Deploy to Cloudflare Pages (first deploy creates the project; subsequent deploys deduplicate unchanged tiles)
npx wrangler pages project create munich-pixel --production-branch main
npx wrangler pages deploy data/deploy_cf/site --project-name munich-pixel --branch main
```

Live map: **`https://munich-pixel.pages.dev`**

---

## Cost Breakdown (786 MP Full Metro Munich)

Observed API and cloud GPU costs for the complete `30,720 × 25,600 px` (`3,000`-quadrant) Munich build, using Modal H100 SXM5 all-in pricing (`~$4.86/hr` = GPU + 4 vCPU + 48 GB RAM):

| Stage | Workload | Runtime | Observed / Est. Cost |
| --- | --- | --- | ---: |
| **1. 3D Base Capture** | `750` `2×2` blocks (`3,000` quadrants) via Google Photorealistic 3D Tiles | ~20 min local | **$0.00*** |
| **2a. Golden Seed Pairs** | `50` Munich `1024×1024` pairs via Gemini Batch API (`$0.018–$0.036`/tile) | ~10 min async | **$0.97** *(~$2 w/ prompt tests)* |
| **2b. LoRA Fine-Tuning** | `Qwen/Qwen-Image-Edit-2511` rank 32, `2,000` steps on `1× H100` | ~3h 10m | **~$15.40** |
| **3. Full-Metro Stitch** | `3,000` quadrants (`~2,945` calls), `4-step Lightning` on `4–8× H100` | ~30–40 min wall | **~$10–$12** |
| **4. Streaming DZI Export** | `munich.dzi` + `compare.dzi` (`32,060` tiles total) via Rust CLI | ~45s local | **$0.00** |
| **5. QA Scan & Surgical Repair** | Local `qa_scan.py` (`2s`) + `115` tiles repaired (`15-step CFG=4.0`, `6× H100`) | ~11 min wall (`2,720s` GPU) | **$3.67** |
| **Total (End-to-End)** | **Complete 786 MP map + trained LoRA + Pass 1 repair** | | **~$30–$33** |

*\*`tools/g3d/capture.mjs` reuses a single persistent browser/tileset session across blocks, consuming only a handful of Google Map Tiles root requests — well within Google Maps Platform's monthly free tier (`1,000` free root requests/month; `$6 / 1,000` thereafter).*

### Unit Economics & Scaling Tips
- **Re-stitching without retraining:** Once the LoRA is trained, generating a full `3,000`-quadrant (`786 MP`) city costs **`~$10–$12`** (`~$0.0035/quadrant`, `~$0.014/MP`) with `4-step Lightning`.
- **Why Hybrid 4-Step + Surgical Repair:** Stitching all `3,000` quadrants directly at `15-step CFG=4.0` (no Lightning) takes `~5.5×` longer (`~$55–$65`). Running `4-step Lightning` city-wide and repairing only the ~3–5% drifting tiles with `15-step CFG=4.0` (`~$0.032/repaired tile`, including automatic fidelity-guard retries) cuts inference cost by **~70%** while keeping geometry locked.
- **Worker sizing:** Use `--workers 6` to `8` for the wide middle waves and `--workers 4` for smaller regions or tail waves to minimize container startup/idle overhead.

---

## Viewer Keyboard Shortcuts

| Key / Action | Effect |
| --- | --- |
| `C` | Toggle 3D Aerial Comparison (split wipe or opacity blend) |
| `G` | Toggle quadrant coordinate grid (`qx, qy`) |
| `Q` | Toggle **QA Tile-Marking Mode** (overlay + floating inspector) |
| `[` / `]` | Jump to previous / next flagged QA anomaly |
| `Click` (in QA mode) | Mark / unmark a single quadrant |
| `Shift+Drag` (in QA mode) | Box-mark a rectangular patch of quadrants |
| `Alt+Drag` (in QA mode) | Box-unmark a rectangular patch of quadrants |
| `1` / `0` | Jump to 1:1 native pixel zoom / fit entire city |
| `L` | Toggle landmarks sidebar |
| `/` | Focus landmark search |

---

## Optional: Offline Open-Data Renderer (Bavaria LDBV LoD2 + OSM + Native `wgpu`)

If you want to render Munich 100% offline from open government CityGML + OpenStreetMap data instead of Google Photorealistic 3D Tiles, the Rust workspace includes a complete native `wgpu` pipeline:

```bash
# 1. Initialize SQLite database, pilot quadrants, and Munich landmarks
./target/release/munich-pixel init

# 2. Download & ingest Bavaria LDBV LoD2 CityGML 2km x 2km tiles (presets: core, inner, ring, full)
./target/release/munich-pixel fetch-lod2 --preset ring
./target/release/munich-pixel ingest assets/lod2/*.gml

# 3. Fetch & bake Munich OpenStreetMap ground context + 3D trees
./target/release/munich-pixel fetch-osm
./target/release/munich-pixel ingest-osm assets/muenchen.osm.pbf

# 4. Inspect DB / cache status, render tiles, and verify subpixel seams
./target/release/munich-pixel status
./target/release/munich-pixel render --qx -1 --qy -1 --save-quadrants
./target/release/munich-pixel render-all --overview-scale 8
./target/release/munich-pixel verify-seams --qx -1 --qy 0
./target/release/munich-pixel plan --min-qx -2 --max-qx 2 --min-qy -2 --max-qy 2
```

---

## Project Status

- [x] **Phase 0:** Rust workspace, UTM↔isometric projection math (North-up `0°` azimuth, `30°` elevation), SQLite quadrant store, seam-free legality rules & strip planner
- [x] **Phase 1:** Parallel Bavaria CityGML LoD2 ingestion, 3D triangulation, zstd spatial mesh cache & global terrain grid
- [x] **Phase 2:** Headless native `wgpu` orthographic renderer + Google Photorealistic 3D Tiles headless capture (`tools/g3d/capture.mjs`)
- [x] **Phase 3:** Munich art direction & 50-tile golden seed dataset (`ml/seed_generate.py`)
- [x] **Phase 4:** Omni-infill dataset builder (`ml/prepare_dataset.py`) & `Qwen/Qwen-Image-Edit-2511` LoRA fine-tuning on Modal H100 (`ml/modal_train.py`)
- [x] **Phase 5:** Multi-GPU radial wavefront stitching (`ml/modal_stitch.py`), automated QA scanner (`ml/qa_scan.py`), interactive QA Tile-Marking Mode (`web/viewer`), and 15-step CFG surgical patch repair (`ml/modal_repair.py`)
- [x] **Phase 6:** Full Metro Munich generation (`3,000` quadrants, `30,720 × 25,600 px`, `786 MP`, all 33 landmarks) + Pass 1 surgical repair (115 tiles)
- [x] **Phase 7:** Streaming Rust Deep Zoom (DZI) pyramid exporter (`crates/mp-core/src/dzi.rs`) & interactive OpenSeaDragon gigapixel viewer (`web/viewer`)

---

## Data Attribution & License

- **Code:** MIT License
- **3D Building Data (Offline Pipeline):** Bayerische Vermessungsverwaltung – Landesamt für Digitalisierung, Breitband und Vermessung (LDBV), *3D-Gebäudemodelle (LoD2)*, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Ground & Foliage Context:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, licensed under [ODbL](https://opendatacommons.org/licenses/odbl/).
- **Photorealistic 3D Aerial Base:** Google Maps Platform Map Tiles API (Photorealistic 3D Tiles).
- **Base Image-Edit Backbone:** `Qwen/Qwen-Image-Edit-2511` (Apache 2.0) & `lightx2v/Qwen-Image-Edit-2511-Lightning`.
- **Inspiration:** Andy Coenen's [Isometric NYC](https://cannoneyed.com/projects/isometric-nyc).
