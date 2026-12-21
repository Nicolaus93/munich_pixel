# Munich Pixel — Project Plan

An interactive, zoomable isometric pixel-art map of Munich in the style of late-90s / early-2000s city builders (*SimCity 2000*, *RollerCoaster Tycoon*), inspired by [`cannoneyed/isometric-nyc`](https://github.com/cannoneyed/isometric-nyc) and built cleanly from scratch with a **Rust core** and a **Python ML layer** on top of **Bavaria LDBV Open Data (`CC BY 4.0`)**.

---

## 1. Locked-In Architecture Decisions

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **3D City Data** | **Bavaria LDBV Open Data (Option B, `CC BY 4.0`)** | 100% free, legal to cache/process/publish, survey-grade `EPSG:25832` coordinates. Initial tiles already downloaded in `assets/`. |
| **Repository** | **Clean Munich-first repo** | No NYC legacy cruft; built with strict `CLI → Library → Application` modularity from day one. |
| **Core Stack** | **Rust** (`rustc 1.95`, Cargo workspace) | Fast streaming CityGML parsing, native headless GPU rendering (`wgpu`), SQLite state management, seam rules, parallel image/DZI processing, and local Studio HTTP server (`axum`). |
| **ML Stack** | **Python** (`uv`, `ml/`) | Strictly scoped to frontier seed generation, LoRA fine-tuning (`Qwen/Image-Edit` via Oxen.ai / cloud GPU), and Modal/GPU inference server. |
| **Frontend UI** | **TypeScript + Vite** (`pnpm`) | Thin UI layer for the local Generation Studio + public **OpenSeaDragon** gigapixel map viewer. |

### Already Downloaded Data (`assets/`)
Two adjacent 2 km × 2 km LDBV LoD2 CityGML tiles (`ETRS89 / UTM 32N`, `DHHN2016` elevation) are already on disk, giving a **4 km × 2 km (`8 km²`)** pilot footprint right across central Munich:

| File | LDBV Tile ID | Size | UTM 32N Bounds (Easting × Northing) | Coverage |
| :--- | :--- | :--- | :--- | :--- |
| `assets/innenstadt.gml` | `LoD2_32_690_5334_2_BY` | 162 MB | `689,944–692,066` × `5,333,950–5,336,041` | Altstadt, Marienplatz, Frauenkirche, Hauptbahnhof, Stachus, Sendlinger Tor, Residenz, Odeonsplatz |
| `assets/lehel.gml` | `LoD2_32_692_5334_2_BY` | 121 MB | `691,970–694,019` × `5,333,962–5,336,013` | Lehel, Isar, Praterinsel, Deutsches Museum, Maximilianeum, Friedensengel, Hofgarten, southern Englischer Garten, Haidhausen |

#### Recommended Complementary LDBV Open Data (Same Portal, `CC BY 4.0`)
Because LoD2 CityGML buildings are untextured ("whitebox"), enriching the Rust 3D renderer with open ground/context layers is what prevents image-model hallucinations:
1. **DOP20** (20 cm true-orthophoto GeoTIFFs for `690_5334` and `692_5334`) — draped onto terrain & roofs so the renderer outputs authentic roof colors, streets, courtyards, parks, and the turquoise Isar.
2. **DGM1** (1 m digital terrain model) — accurate Isar embankment & elevation relief instead of a flat ground plane.
3. **OpenStreetMap vector extract** (or LDBV tree/water layers) — water masks (Isar, Eisbach, canals), park footprints, and procedural low-poly tree canopies so parks aren't flat green textures.

---

## 2. System Architecture: Rust Core + Python ML

Using Rust for everything except ML training/inference gives a major advantage over the original Python + headless-browser Three.js stack: **zero browser flakiness**, **instant CityGML ingestion**, **sub-second GPU tile rendering via `wgpu`**, and **one clean binary** for CLI, pipeline, and local Studio server.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         RUST WORKSPACE (Core)                           │
│                                                                         │
│  [CityGML + DOP20 + DGM1 + OSM]                                         │
│         │                                                               │
│         ▼                                                               │
│  crates/geo      Streaming quick-xml CityGML parser + earcutr           │
│                  triangulation + spatial tile cache (.mpchunk)          │
│         │                                                               │
│         ▼                                                               │
│  crates/render   Headless wgpu (Vulkan) orthographic isometric renderer │
│                  (DOP20 drape, semantic roof/wall shading, shadows, AO) │
│         │                                                               │
│         ▼                                                               │
│  crates/core     UTM32N <-> Grid math, SQLite store (rusqlite),         │
│                  seam-free rules, strip planner, omni-infill masker,    │
│                  water color tools, parallel DZI/WebP exporter (rayon)  │
│         │                                                               │
│         ├──► crates/cli     `munich-pixel` CLI (ingest/render/gen/dzi)  │
│         └──► crates/studio  Axum HTTP API + local QA/Generation web UI  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP (JSON + base64 PNG)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      PYTHON ML LAYER (`ml/`, uv)                        │
│                                                                         │
│  • seed_generate.py   Frontier model calls (Gemini / Nano Banana Pro)   │
│  • train_lora.py      Oxen.ai / GPU LoRA fine-tuning (Qwen/Image-Edit)  │
│  • inference_modal.py Serverless GPU HTTP server (`/edit`)              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Grid & Camera Specification
- **Coordinate System:** Native **ETRS89 / UTM Zone 32N (`EPSG:25832`)** in meters — matches LDBV data directly with zero projection drift.
- **Grid Origin `(0, 0)`:** Marienplatz (`E 691,580 m, N 5,334,820 m` approx., exact anchor locked in `config/munich.toml`).
- **Camera Projection:** True orthographic isometric camera:
  - Azimuth: `45°` (looking from South-West toward North-East, or configurable once in `config/munich.toml` before rendering).
  - Elevation: `30°` (classic **2:1 pixel-art isometric ratio**) or `35.264°` (true isometric) — locked before Phase 2.
  - Sun direction: Fixed warm daylight from South-West/West so building faces have distinct lit vs. shaded sides + crisp cast shadows.
- **Quadrant Unit:** `512 × 512 px` atomic tile indexed by `(qx, qy)`.
- **Generation Window:** `2 × 2` quadrants (`1024 × 1024 px`) per model call.

### Seam-Free "Omni-Infill" Rules
Every generated tile is stored in SQLite (`data/munich.db`) with status (`empty`, `rendered`, `generated`, `flagged`, `starred`, `locked`) and semantic tags (`has_water`, `has_park`, `is_landmark`).
- **Seed (`2 × 2`):** Legal only when touching **no** previously generated quadrants (used for hero landmark anchors).
- **Infill (`1 × 2`, `2 × 1`, `1 × 1`):** Legal when adjacent to already-generated quadrants along shared edges. Rust composites the existing pixel-art quadrants with the newly rendered 3D quadrants into a single `1024 × 1024` masked input and sends it to the Python/Modal inference endpoint.

---

## 3. Repository Layout

```text
munich_pixel/
├── PLAN.md
├── Cargo.toml                     # Rust workspace manifest
├── config/
│   └── munich.toml                # Origin (UTM32N), camera angles, scale, pilot bounds, landmarks
├── assets/                        # (gitignored) Raw LDBV downloads: innenstadt.gml, lehel.gml, DOP20, DGM1
├── crates/
│   ├── mp-core/                   # Config, UTM<->grid math, SQLite DB, seam rules, planner, infill compositor, DZI export
│   ├── mp-geo/                    # Streaming CityGML LoD2 parser, triangulation, semantic styling, mesh cache
│   ├── mp-render/                 # Headless wgpu orthographic isometric renderer (WGSL shaders + shadow maps)
│   ├── mp-cli/                    # `munich-pixel` CLI binary (ingest, render, dataset, generate, export-dzi)
│   └── mp-studio/                 # Axum backend for local Generation & QA Studio + bounds editor
├── ml/                            # Python ML workspace (managed by `uv`)
│   ├── pyproject.toml
│   ├── seed_generate.py           # Frontier model seed generation (Gemini / Nano Banana Pro)
│   ├── train_oxen.py              # Upload omni-infill dataset & trigger Qwen/Image-Edit fine-tune
│   └── inference_modal.py         # Modal serverless GPU `/edit` endpoint for fine-tuned LoRA
├── web/                           # TypeScript frontends (`pnpm`)
│   ├── studio/                    # Local quadrant grid, selection, queue, water fixer, PNG export/import
│   └── viewer/                    # Public React + OpenSeaDragon gigapixel viewer with Munich landmarks
├── data/                          # (gitignored) munich.db, cache/, renders/, generations/, datasets/, dzi/
└── tasks/                         # Small, self-contained milestone specs
```

---

## 4. Phased Implementation Plan

### Phase 0 — Workspace Bootstrap & Core Domain (`mp-core`, `mp-cli`)
- [x] Initialize Cargo workspace (`mp-core`, `mp-geo`, `mp-cli`), `.gitignore` (ignoring `assets/`, `data/`, `target/`), and `config/munich.toml`.
- [x] Implement metric UTM 32N ↔ isometric grid `(qx, qy)` coordinate transforms in `mp-core`.
- [x] Implement SQLite schema (`quadrants`, `generation_jobs`, `landmarks`) via `rusqlite`.
- [x] Implement and unit-test seam-free generation legality rules (`2×2`, `1×2`, `2×1`, `1×1`) and the rectangular strip planner.
- [x] Wire up `munich-pixel init`, `status`, and `plan` CLI commands.

### Phase 1 — CityGML Ingestion & Binary Mesh Cache (`mp-geo`)
- [x] Build a streaming `quick-xml` parser for Bavaria LDBV CityGML 1.0 (`bldg:Building`, `bldg:WallSurface`, `bldg:RoofSurface`, `bldg:GroundSurface`, `bldg:function`, `bldg:roofType`, `bldg:measuredHeight`).
- [x] Triangulate arbitrary 3D polygons (projected onto each polygon's local plane + `earcutr`, supporting interior holes).
- [x] Bake parsed geometry from `assets/innenstadt.gml` and `assets/lehel.gml` into spatially indexed binary chunks (`data/cache/`) so rendering loads in milliseconds instead of re-parsing 283 MB of XML.
- [x] Add pure-Rust **OpenStreetMap (`.osm.pbf`)** ingestion (`munich-pixel fetch-osm` + `munich-pixel ingest-osm`) with exact WGS84 → `EPSG:25832` projection, per-chunk `768×768` anti-aliased semantic ground maps (Isar/Eisbach water, gravel banks, parks, woodland, plazas, roads, rail/tram, bridges), 3D tree canopies (`foliage_*.mpchunk`), and automatic SQLite `has_water`/`has_park` tagging.
- [x] CLI command: `munich-pixel ingest assets/*.gml` (prints building count, bounds, height stats, and landmark sanity checks like Frauenkirche ~99 m).

### Phase 2 — Headless Native Orthographic Renderer (`mp-render`)
- [x] Build a headless `wgpu` renderer (Vulkan on AMD RADV, with software fallback) rendering any `(qx, qy)` 2×2 window directly to a deterministic `1024 × 1024` PNG.
- [x] **Architectural Shading Pass (critical for Option B):**
  - [x] Semantic material palette derived from `bldg:roofType` & `bldg:function` (terracotta pitched roofs, patina copper/slate spires for churches/civic buildings, flat gravel roofs, warm pastel/ochre/cream Munich facades + storey rhythm).
  - [x] Global smooth terrain heightfield (`terrain.mpterrain`) capturing the 26 m elevation drop from the Gasteig/Haidhausen bluff down to the Isar valley.
  - [x] Directional sunlight + world-snapped `2048 × 2048` 3×3 PCF shadow map + `2×` SSAA normal/depth/building-ID crease outlines.
  - [x] Seamless chunk-stitched **OSM ground texture atlas** (turquoise Isar with water ripple/glint, gravel banks, Munich parks, cobblestone plazas, street hierarchy, rail/tram tracks, bridges) + **3D low-poly tree canopies** casting real shadows.
- [x] Pixel-exact seam test (`munich-pixel verify-seams`): verified horizontal and vertical overlap alignment across adjacent `2×2` renders.
- [x] CLI commands: `munich-pixel render --qx <QX> --qy <QY> [--save-quadrants]` and `munich-pixel verify-seams`.

### Phase 3 — Munich Art Direction & Golden Seed Dataset (`ml/`)
- [ ] Initialize Python `uv` workspace in `ml/`.
- [ ] Render **40–80 diverse `1024 × 1024` tiles** across `innenstadt.gml` + `lehel.gml` covering:
  - Altstadt terracotta gabled roofs & Marienplatz / Viktualienmarkt
  - Gründerzeit perimeter blocks & inner courtyards (Lehel, Haidhausen)
  - Isar river, gravel banks, Praterinsel & bridges
  - Hofgarten & southern Englischer Garten tree canopies
  - Hauptbahnhof rail tracks & wide boulevards (Maximilianstraße, Ludwigstraße)
- [ ] Run `ml/seed_generate.py` against a frontier image model (Gemini / Nano Banana Pro) to establish the cohesive Munich isometric pixel-art style; cherry-pick only the cleanest pairs into `data/golden/`.

### Phase 4 — Omni-Infill Dataset Builder & Fine-Tuning (`mp-core` + `ml/`)
- [ ] Implement `munich-pixel build-dataset` in Rust (`image` + `rayon`) to expand the 40–80 golden pairs into multi-mask **omni-infill training pairs** (full `2×2`, half-tile horizontal/vertical, `1×1` corner, and 3-quadrant L-shape masks).
- [ ] Fine-tune **Qwen/Image-Edit** LoRA via `ml/train_oxen.py` (Oxen.ai) or rented GPU.
- [ ] Deploy the fine-tuned LoRA behind `ml/inference_modal.py` (or a local/rented GPU HTTP server) exposing a simple `POST /edit` JSON/PNG API.
- [ ] Validate seam invisibility, Munich roof/facade consistency, Isar water color, and park trees on held-out tiles; rebalance dataset if needed.

### Phase 5 — Local Generation Studio & QA Micro-Tools (`mp-studio` + `web/studio`)
- [ ] Build `mp-studio` (Rust `axum` server reading/writing `data/munich.db` and calling the renderer & Python inference HTTP endpoint).
- [ ] Build a fast local web UI (`web/studio`) with:
  - Zoomable quadrant grid colored by status (`empty`, `rendered`, `generated`, `flagged`, `starred`, `locked`)
  - Seam-rule-validated selection (`2×2`, `1×2`, `2×1`, `1×1`)
  - One-click **Render 3D**, **Generate (LoRA / Frontier)**, and **+Prompt / -Prompt** overrides
  - **Strip Planner (`Gen Rect`)** + background job queue with retries
  - **QA Micro-Tools:** Flag/star workflow, seam-overlay inspection, palette-locked **Isar water fixer**, and **PNG export/import** for manual touch-ups in Aseprite/Affinity
  - Lightweight Munich map overlay for defining/editing the final export polygon

### Phase 6 — Pilot Generation (`innenstadt.gml` + `lehel.gml`)
- [ ] Start with a tight **Altstadt core** (~80–150 quadrants) before expanding across the full 4 km × 2 km downloaded extent.
- [ ] **Anchor Hero Landmarks First** (generate via frontier model / optional manual pixel polish, then `lock` in SQLite):
  - Marienplatz & Neues Rathaus
  - Frauenkirche
  - Residenz, Hofgarten & Odeonsplatz
  - Viktualienmarkt & Alter Peter
  - Karlsplatz (Stachus) & Sendlinger Tor
  - Deutsches Museum, Praterinsel & Maximilianeum
- [ ] Run parallel staggered infill batches outward from locked landmarks via Modal/GPU.
- [ ] Complete manual QA pass on tree canopies (Hofgarten, Englischer Garten, Isarauen) and Isar banks.

### Phase 7 — Deep Zoom Export & Interactive Web Viewer (`mp-core` + `web/viewer`)
- [ ] Implement `munich-pixel export-dzi` in Rust (`rayon` + `image`/`webp`) to clip the stitched map to the boundary polygon and emit a multi-level Deep Zoom Image (DZI) pyramid.
- [ ] Build `web/viewer` (React + **OpenSeaDragon**) with:
  - Crisp nearest-neighbor zoom for pixel art
  - Curated Munich landmark jump menu + URL permalinks
  - Smooth pan/zoom on desktop and mobile
- [ ] Deploy static DZI tiles (e.g., Cloudflare R2) and host the viewer.

### Phase 8 — Future Expansion (Mittlerer Ring & Beyond)
- [ ] Download additional LDBV LoD2 + DOP20 tiles for Maxvorstadt, Schwabing, Englischer Garten, Glockenbach, Theresienwiese, Olympiapark, and Schloss Nymphenburg.
- [ ] Re-run `munich-pixel ingest` and continue seamless outward infill from the existing pilot border.

---

## 5. Key Munich-Specific Challenges & Mitigations

| Challenge | Detail | Mitigation |
| :--- | :--- | :--- |
| **Untextured LoD2 Geometry** | LDBV CityGML provides clean walls/roofs + semantics, not facade photos. | Drape free **LDBV DOP20** orthophotos onto terrain & roofs, color-code by `bldg:roofType`/`bldg:function`, and add crisp shadows + AO in `mp-render`. |
| **Dense Tree Canopies** | Hofgarten, Englischer Garten, and Isarauen are dense forests (the #1 failure mode in `isometric-nyc`). | Add procedural canopy geometry in `mp-render`, over-represent parks in golden training data, and allow manual edit re-import. |
| **Iconic Landmarks** | Fine-tuned LoRAs soften unique silhouettes (Frauenkirche onion domes, Neues Rathaus spire, Maximilianeum). | Generate hero landmarks first with the frontier model (or hand-polish), lock them in SQLite, and infill outward. |
| **Isar Water Consistency** | River hue can drift between batches. | Tag river quadrants in SQLite and use a palette-locked water correction tool in `mp-studio`. |

---

## 6. Rough Cost & Scale Estimates

| Milestone | Area | Quadrants (512 px) | Est. Compute / API Cost |
| :--- | :--- | :--- | :--- |
| **Altstadt Core Sub-pilot** | ~1.5 km² | ~60–100 | ~\$20–40 (seed pairs + 1–2 LoRA runs) |
| **Full Downloaded Assets (`innenstadt` + `lehel`)** | 8 km² (4 × 2 km) | ~300–500 | ~\$35–70 (additional GPU inference) |
| **Mittlerer Ring Expansion** | ~45 km² | ~1,500–2,500 | ~\$80–160 (parallel GPU inference) |
