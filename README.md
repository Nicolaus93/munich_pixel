# Munich Pixel

An open-data, zoomable isometric pixel-art map of Munich in the style of late-90s / early-2000s city builders (*SimCity 2000*, *RollerCoaster Tycoon*), inspired by [`cannoneyed/isometric-nyc`](https://github.com/cannoneyed/isometric-nyc).

Built with a **Rust core** (streaming CityGML ingestion, headless `wgpu` orthographic rendering, SQLite quadrant store, seam-free generation planner) on top of **Bavaria LDBV Open Data (`CC BY 4.0`)**, paired with a lightweight **Python ML layer** for fine-tuning and image generation.

---

## Architecture

- **Rust Workspace (`crates/`):**
  - `mp-core` — `EPSG:25832` (UTM 32N) ↔ 2:1 isometric quadrant projection (`512×512` quadrants / `1024×1024` `2×2` generation windows), SQLite state store (`rusqlite`), seam-free legality validator, and wavefront strip planner.
  - `mp-geo` — Parallel streaming `quick-xml` parser for Bavaria LDBV LoD2 CityGML, 3D planar polygon triangulation (`earcutr` with courtyard hole support), global smooth ground heightfield (`terrain.mpterrain`), and zstd-compressed 250 m spatial mesh chunks.
  - `mp-render` — Native headless `wgpu` (Vulkan / software fallback) orthographic isometric renderer featuring a world-snapped `2048×2048` 3×3 PCF shadow map, semantic Munich architectural materials (terracotta pitched roofs, patina copper/slate spires, pastel Altstadt/Gründerzeit facades), and a padded `2×` SSAA crease-outline resolve pass for subpixel-exact tile seams.
  - `mp-cli` — `munich-pixel` CLI binary tying ingestion, planning, rendering, and verification together.
- **Python ML Layer (`ml/`, planned Phase 3–4):** Frontier seed generation, `Qwen/Image-Edit` LoRA fine-tuning, and serverless GPU inference.
- **Web Frontends (`web/`, planned Phase 5 & 7):** Local Generation & QA Studio and public OpenSeaDragon gigapixel map viewer.

See [PLAN.md](PLAN.md) for the full roadmap and phase checklist.

---

## Quick Start

### Prerequisites
- **Rust** (Edition 2024 / `rustc >= 1.85`)
- A Vulkan-capable GPU (or Mesa `lavapipe` software Vulkan fallback)
- `curl` (used by `fetch-lod2` and `fetch-osm` to download Bavaria LDBV LoD2 `CC BY 4.0` tiles and BBBike Munich OSM extracts automatically)

### Build & Run

```bash
# Run unit tests
cargo test --workspace

# Build optimized CLI binary
cargo build --release

# 1. Initialize data directories, SQLite database, pilot quadrants, and Munich landmarks
./target/release/munich-pixel init

# 2. Download Bavaria LDBV LoD2 CityGML 2km x 2km tiles (presets: core, inner, ring, full)
./target/release/munich-pixel fetch-lod2 --preset ring

# 3. Ingest Bavaria LDBV LoD2 CityGML files into spatial binary mesh chunks + terrain
./target/release/munich-pixel ingest assets/lod2/*.gml

# 4. Fetch Munich OpenStreetMap extract and bake per-chunk ground maps + 3D trees + DB tags
./target/release/munich-pixel fetch-osm
./target/release/munich-pixel ingest-osm assets/muenchen.osm.pbf

# 5. Inspect database, landmarks, mesh cache, and OSM cache stats
./target/release/munich-pixel status

# 6. Render a single 1024x1024 (2x2 quadrant) isometric tile (e.g. Frauenkirche & Marienplatz)
./target/release/munich-pixel render --qx -1 --qy -1 --save-quadrants

# 7. Batch-render the entire ingested city, stitch an overview mosaic, and generate viewer.html
./target/release/munich-pixel render-all --overview-scale 8

# 8. Verify pixel alignment across overlapping horizontal and vertical 2x2 renders
./target/release/munich-pixel verify-seams --qx -1 --qy 0

# 9. Preview a seam-free generation strip plan for a quadrant rectangle
./target/release/munich-pixel plan --min-qx -2 --max-qx 2 --min-qy -2 --max-qy 2
```

Rendered quadrants (`data/renders/quadrants/`), the stitched overview (`data/renders/munich_overview.png`), and the interactive pan/zoom map (`data/renders/viewer.html`) are saved under `data/renders/` (gitignored along with `assets/` and `data/`).

---

## Configuration

All map geometry, camera angles, scale, pilot bounds, and Munich landmarks are defined in [`config/munich.toml`](config/munich.toml):

- **CRS:** `EPSG:25832` (ETRS89 / UTM Zone 32N) + `DHHN2016` elevation
- **Origin `(0, 0)`:** Marienplatz (`E 691603.2, N 5334752.7, Z 515.0`)
- **Projection:** Orthographic `45°` azimuth, `30°` elevation (classic `2:1` pixel-art isometric ratio)
- **Scale:** `512 px` per `160 m` quadrant (`0.3125 m/px`; `320 m` per `1024×1024` `2×2` tile)

---

## Project Status

- [x] **Phase 0:** Rust workspace, UTM↔isometric projection math, SQLite quadrant store, seam-free legality rules & strip planner
- [x] **Phase 1:** Parallel Bavaria CityGML LoD2 ingestion, 3D triangulation, zstd spatial mesh cache & global terrain grid
- [x] **Phase 2:** Headless native `wgpu` orthographic renderer with world-snapped shadows, Munich semantic palette, OSM ground context (Isar, parks, plazas, roads, rail/tram, bridges), 3D tree canopies, `2×` SSAA crease outlines & seam verification
- [ ] **Phase 3:** Munich art direction & golden seed dataset (`ml/`)
- [ ] **Phase 4:** Omni-infill dataset builder & `Qwen/Image-Edit` LoRA fine-tuning
- [ ] **Phase 5:** Local Generation & QA Studio (`mp-studio` + `web/studio`)
- [ ] **Phase 6:** Pilot generation (Altstadt-Lehel)
- [ ] **Phase 7:** Deep Zoom (DZI) export & OpenSeaDragon viewer (`web/viewer`)

---

## Data Attribution & License

- **Code:** MIT License
- **3D Building Data:** Bayerische Vermessungsverwaltung – Landesamt für Digitalisierung, Breitband und Vermessung (LDBV), *3D-Gebäudemodelle (LoD2)*, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Ground & Foliage Context:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, licensed under [ODbL](https://opendatacommons.org/licenses/odbl/).
- **Inspiration:** Andy Coenen's [Isometric NYC](https://cannoneyed.com/projects/isometric-nyc).
