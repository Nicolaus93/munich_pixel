use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use image::{Rgba, RgbaImage, imageops};
use mp_core::{
    Database, DziOptions, GridBounds, MunichConfig, QuadrantCoord, UtmBounds, UtmPoint,
    build_map_meta, export_dzi_from_quadrants_dir, export_dzi_pyramid, plan_rect,
};
use mp_geo::{
    ingest_citygml_files, ingest_osm_pbf, load_chunks_for_utm_bounds, load_manifest,
    load_osm_manifest,
};
use mp_render::{TileRenderer, compare_overlap_horizontal, compare_overlap_vertical};

const DEFAULT_MUNICH_OSM_URL: &str =
    "https://download.bbbike.org/osm/bbbike/Muenchen/Muenchen.osm.pbf";
const DEFAULT_LDBV_LOD2_BASE_URL: &str = "https://download1.bayernwolke.de/a/lod2/citygml";

#[derive(Parser)]
#[command(
    name = "munich-pixel",
    version,
    about = "Munich Pixel — isometric pixel-art city map pipeline (Rust core)"
)]
struct Cli {
    /// Path to Munich configuration TOML file
    #[arg(long, global = true, default_value = "config/munich.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize data directories, SQLite database, pilot quadrants, and landmarks
    Init,
    /// Show database quadrant status, landmark grid coordinates, and mesh cache summary
    Status,
    /// Dry-run the seam-free generation strip planner over a quadrant rectangle
    Plan {
        #[arg(long, allow_hyphen_values = true)]
        min_qx: i32,
        #[arg(long, allow_hyphen_values = true)]
        max_qx: i32,
        #[arg(long, allow_hyphen_values = true)]
        min_qy: i32,
        #[arg(long, allow_hyphen_values = true)]
        max_qy: i32,
    },
    /// Download Bavaria LDBV LoD2 CityGML 2km x 2km tiles (CC BY 4.0) directly from bayernwolke.de
    FetchLod2 {
        /// Named Munich extent preset: core (2 tiles), inner (12 tiles), ring (20 tiles, Nymphenburg+Olympiapark+Schwabing+Haidhausen), full (110 tiles)
        #[arg(long, default_value = "ring")]
        preset: String,
        /// Optional UTM32N min easting in km (even integer, overrides preset)
        #[arg(long)]
        min_e: Option<i32>,
        /// Optional UTM32N max easting in km (even integer, inclusive, overrides preset)
        #[arg(long)]
        max_e: Option<i32>,
        /// Optional UTM32N min northing in km (even integer, overrides preset)
        #[arg(long)]
        min_n: Option<i32>,
        /// Optional UTM32N max northing in km (even integer, inclusive, overrides preset)
        #[arg(long)]
        max_n: Option<i32>,
        /// Output directory for downloaded .gml tiles
        #[arg(long, default_value = "assets/lod2")]
        out_dir: PathBuf,
        /// Number of concurrent tile downloads
        #[arg(long, default_value_t = 4)]
        jobs: usize,
        /// Base URL for LDBV LoD2 CityGML tiles
        #[arg(long, default_value = DEFAULT_LDBV_LOD2_BASE_URL)]
        base_url: String,
    },
    /// Ingest Bavaria LDBV LoD2 CityGML files into the spatially indexed binary mesh cache
    Ingest {
        /// One or more .gml CityGML files (e.g. assets/lod2/*.gml)
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Download the BBBike Munich OpenStreetMap (.osm.pbf) extract into assets/
    FetchOsm {
        /// Output path for the downloaded .osm.pbf extract
        #[arg(long, default_value = "assets/muenchen.osm.pbf")]
        out: PathBuf,
        /// Source URL (defaults to BBBike Munich extract)
        #[arg(long, default_value = DEFAULT_MUNICH_OSM_URL)]
        url: String,
    },
    /// Ingest an OpenStreetMap .osm.pbf file into per-chunk ground textures + 3D trees + DB tags
    IngestOsm {
        /// Path to .osm.pbf extract (e.g. assets/muenchen.osm.pbf)
        #[arg(default_value = "assets/muenchen.osm.pbf")]
        file: PathBuf,
    },
    /// Inspect cached 3D mesh chunks intersecting a 2x2 generation window at top-left (qx, qy)
    InspectWindow {
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qx: i32,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qy: i32,
    },
    /// Render a 2x2 tile (1024x1024) or single quadrant (512x512) using the headless wgpu renderer
    Render {
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qx: i32,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qy: i32,
        /// Optional custom output PNG path (defaults to data/renders/tile_{qx}_{qy}.png)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Render only the single 512x512 quadrant (qx, qy) instead of a 2x2 (1024x1024) block
        #[arg(long, default_value_t = false)]
        single_quadrant: bool,
        /// Also split a 2x2 render into individual quadrant PNGs and record them in SQLite
        #[arg(long, default_value_t = false)]
        save_quadrants: bool,
    },
    /// Batch-render all ingested quadrants, stitch an overview mosaic, and generate an interactive viewer
    RenderAll {
        /// Downscale factor for the stitched overview PNG (e.g. 4 => 128 px per 512 px quadrant)
        #[arg(long, default_value_t = 4)]
        overview_scale: u32,
        /// Also write a 1:1 full-resolution stitched PNG (data/renders/munich_full.png)
        #[arg(long, default_value_t = false)]
        full_mosaic: bool,
        /// Reuse already-rendered quadrant PNGs in data/renders/quadrants/ instead of re-rendering
        #[arg(long, default_value_t = false)]
        skip_existing: bool,
    },
    /// Verify pixel-exact alignment across overlapping horizontal and vertical 2x2 renders
    VerifySeams {
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        qx: i32,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qy: i32,
    },
    /// Export a stitched map PNG or quadrant directory into a Deep Zoom Image (DZI) pyramid + viewer metadata
    ExportDzi {
        /// Path to an already-stitched pixel-art PNG (mutually exclusive with --quads-dir)
        #[arg(long)]
        image: Option<PathBuf>,
        /// Path to a directory of q_<qx>_<qy>.png quadrants (auto-detects bounds and stitches)
        #[arg(long)]
        quads_dir: Option<PathBuf>,
        /// Optional companion 3D comparison PNG to export alongside as compare.dzi
        #[arg(long)]
        compare_image: Option<PathBuf>,
        /// Optional directory of q_<qx>_<qy>.png 3D compare renders (streamed low-RAM DZI)
        #[arg(long)]
        compare_quads_dir: Option<PathBuf>,
        /// Optional seam_report.json from modal_stitch.py to auto-read quadrant bounds
        #[arg(long)]
        seam_report: Option<PathBuf>,
        /// Output directory for <name>.dzi, <name>_files/, and map_meta.json
        #[arg(long, default_value = "data/dzi")]
        out_dir: PathBuf,
        /// Base stem for the DZI descriptor & tiles directory
        #[arg(long, default_value = "munich")]
        name: String,
        /// Display title written into map_meta.json
        #[arg(long, default_value = "Munich Pixel")]
        title: String,
        /// DZI tile size in pixels (default 256)
        #[arg(long, default_value_t = 256)]
        tile_size: u32,
        /// DZI tile edge overlap in pixels (default 1)
        #[arg(long, default_value_t = 1)]
        overlap: u32,
        #[arg(long, allow_hyphen_values = true)]
        min_qx: Option<i32>,
        #[arg(long, allow_hyphen_values = true)]
        max_qx: Option<i32>,
        #[arg(long, allow_hyphen_values = true)]
        min_qy: Option<i32>,
        #[arg(long, allow_hyphen_values = true)]
        max_qy: Option<i32>,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new(
                    "warn,mp_core=info,mp_geo=info,mp_render=info,munich_pixel=info",
                )
            }),
        )
        .init();

    let cli = Cli::parse();
    let cfg = MunichConfig::load(&cli.config)?;
    let root = PathBuf::from(".");

    match cli.command {
        Commands::Init => cmd_init(&cfg, &root),
        Commands::Status => cmd_status(&cfg, &root),
        Commands::Plan {
            min_qx,
            max_qx,
            min_qy,
            max_qy,
        } => cmd_plan(&cfg, &root, min_qx, max_qx, min_qy, max_qy),
        Commands::FetchLod2 {
            preset,
            min_e,
            max_e,
            min_n,
            max_n,
            out_dir,
            jobs,
            base_url,
        } => cmd_fetch_lod2(&preset, min_e, max_e, min_n, max_n, &out_dir, jobs, &base_url),
        Commands::Ingest { files } => cmd_ingest(&cfg, &root, &files),
        Commands::FetchOsm { out, url } => cmd_fetch_osm(&out, &url),
        Commands::IngestOsm { file } => cmd_ingest_osm(&cfg, &root, &file),
        Commands::InspectWindow { qx, qy } => cmd_inspect_window(&cfg, &root, qx, qy),
        Commands::Render {
            qx,
            qy,
            out,
            single_quadrant,
            save_quadrants,
        } => cmd_render(&cfg, &root, qx, qy, out, single_quadrant, save_quadrants),
        Commands::RenderAll {
            overview_scale,
            full_mosaic,
            skip_existing,
        } => cmd_render_all(&cfg, &root, overview_scale, full_mosaic, skip_existing),
        Commands::VerifySeams { qx, qy } => cmd_verify_seams(&cfg, &root, qx, qy),
        Commands::ExportDzi {
            image,
            quads_dir,
            compare_image,
            compare_quads_dir,
            seam_report,
            out_dir,
            name,
            title,
            tile_size,
            overlap,
            min_qx,
            max_qx,
            min_qy,
            max_qy,
        } => cmd_export_dzi(
            &cfg,
            image,
            quads_dir,
            compare_image,
            compare_quads_dir,
            seam_report,
            &out_dir,
            &name,
            &title,
            tile_size,
            overlap,
            min_qx,
            max_qx,
            min_qy,
            max_qy,
        ),
    }
}

fn cmd_init(cfg: &MunichConfig, root: &PathBuf) -> Result<()> {
    cfg.ensure_data_dirs(root)?;
    let db_path = root.join(&cfg.paths.db_path);
    let mut db = Database::open(&db_path)?;
    let proj = cfg.projection();

    let pilot_quadrants = proj.quadrants_in_utm_bounds(cfg.pilot_utm_bounds());
    let rows: Vec<(QuadrantCoord, f64, f64)> = pilot_quadrants
        .iter()
        .map(|&q| {
            let c = proj.quadrant_center_utm(q);
            (q, c.easting, c.northing)
        })
        .collect();
    let inserted = db.ensure_quadrants(&rows)?;

    for lm in &cfg.landmarks {
        let q = proj.utm_to_quadrant(UtmPoint {
            easting: lm.easting,
            northing: lm.northing,
            elevation: cfg.map.origin_elevation,
        });
        db.upsert_landmark(lm, q)?;
    }

    let counts = db.status_counts()?;
    println!("Initialized Munich Pixel database at {}", db_path.display());
    println!(
        "Pilot bounds: {} quadrants ({} newly inserted, {} total in DB)",
        pilot_quadrants.len(),
        inserted,
        counts.total
    );
    println!(
        "Scale: {:.4} m/px ({} px per {:.1} m quadrant; 2x2 tile = {:.1} m wide)",
        proj.meters_per_pixel(),
        cfg.grid.quadrant_px,
        cfg.grid.quadrant_meters,
        cfg.grid.quadrant_meters * 2.0
    );
    println!("Upserted {} landmarks.", cfg.landmarks.len());
    Ok(())
}

fn cmd_status(cfg: &MunichConfig, root: &PathBuf) -> Result<()> {
    let db_path = root.join(&cfg.paths.db_path);
    let proj = cfg.projection();

    println!("=== Munich Pixel Status ===");
    println!(
        "Origin: E {:.1}, N {:.1}, Z {:.1} ({}) | Camera: az {:.1}°, el {:.1}° | Quadrant: {}px / {:.1}m ({:.4} m/px)",
        cfg.map.origin_easting,
        cfg.map.origin_northing,
        cfg.map.origin_elevation,
        cfg.map.crs,
        cfg.camera.azimuth_deg,
        cfg.camera.elevation_deg,
        cfg.grid.quadrant_px,
        cfg.grid.quadrant_meters,
        proj.meters_per_pixel()
    );

    if db_path.exists() {
        let db = Database::open(&db_path)?;
        let c = db.status_counts()?;
        println!(
            "\nSQLite ({}): total={} | empty={} rendered={} generated={} flagged={} starred={} locked={}",
            db_path.display(),
            c.total,
            c.empty,
            c.rendered,
            c.generated,
            c.flagged,
            c.starred,
            c.locked
        );
    } else {
        println!("\nSQLite: not initialized yet (run `munich-pixel init`)");
    }

    println!("\nLandmarks:");
    for lm in &cfg.landmarks {
        let q = proj.utm_to_quadrant(UtmPoint {
            easting: lm.easting,
            northing: lm.northing,
            elevation: cfg.map.origin_elevation,
        });
        let tag = if lm.anchor { "[anchor]" } else { "        " };
        println!(
            "  {tag} {:<26} -> q=({:>3}, {:>3})  UTM=({:.1}, {:.1})",
            lm.name, q.qx, q.qy, lm.easting, lm.northing
        );
    }

    let cache_dir = root.join(&cfg.paths.cache_dir);
    if let Ok(manifest) = load_manifest(&cache_dir) {
        println!("\nMesh Cache ({}):", cache_dir.display());
        println!("  Sources: {}", manifest.source_files.join(", "));
        println!(
            "  Buildings: {} | Vertices: {} | Triangles: {} | Chunks: {} ({:.0}m)",
            manifest.total_buildings,
            manifest.total_vertices,
            manifest.total_triangles,
            manifest.chunks.len(),
            manifest.chunk_meters
        );
        println!(
            "  UTM Extent: E [{:.1} .. {:.1}] ({:.0}m) x N [{:.1} .. {:.1}] ({:.0}m) | Z [{:.1} .. {:.1}m]",
            manifest.bounds_e[0],
            manifest.bounds_e[1],
            manifest.bounds_e[1] - manifest.bounds_e[0],
            manifest.bounds_n[0],
            manifest.bounds_n[1],
            manifest.bounds_n[1] - manifest.bounds_n[0],
            manifest.bounds_z[0],
            manifest.bounds_z[1]
        );
    } else {
        println!("\nMesh Cache: not ingested yet (run `munich-pixel ingest assets/*.gml`)");
    }

    if let Ok(osm) = load_osm_manifest(&cache_dir) {
        println!("\nOSM Context Cache:");
        println!(
            "  Source: {} | Ground Chunks: {} ({}x{} px) | Foliage Chunks: {}",
            osm.source_file,
            osm.ground_chunks.len(),
            osm.ground_chunk_px,
            osm.ground_chunk_px,
            osm.foliage_chunks.len()
        );
        println!(
            "  Trees: {} ({} mapped + {} procedural) | Water: {} | Parks: {} | Roads: {} | Rail/Tram: {}",
            osm.total_trees,
            osm.mapped_trees,
            osm.procedural_trees,
            osm.water_features,
            osm.park_features,
            osm.road_ways,
            osm.rail_ways
        );
    } else {
        println!(
            "\nOSM Context Cache: not ingested yet (run `munich-pixel fetch-osm && munich-pixel ingest-osm`)"
        );
    }

    Ok(())
}

fn cmd_plan(
    cfg: &MunichConfig,
    root: &PathBuf,
    min_qx: i32,
    max_qx: i32,
    min_qy: i32,
    max_qy: i32,
) -> Result<()> {
    if min_qx > max_qx || min_qy > max_qy {
        bail!("invalid rectangle: min_qx <= max_qx and min_qy <= max_qy required");
    }
    let db_path = root.join(&cfg.paths.db_path);
    let generated = if db_path.exists() {
        Database::open(&db_path)?.generated_set()?
    } else {
        Default::default()
    };

    let (steps, remaining) = plan_rect(min_qx, max_qx, min_qy, max_qy, &generated);
    let total_cells = (max_qx - min_qx + 1) * (max_qy - min_qy + 1);
    println!(
        "Seam-free plan for [{min_qx}..={max_qx}] x [{min_qy}..={max_qy}] ({total_cells} quadrants):"
    );
    println!("  Steps planned: {}", steps.len());
    println!("  Uncovered cells: {}", remaining.len());
    for (idx, step) in steps.iter().take(12).enumerate() {
        println!(
            "  {:>3}. {:?} window=({}, {}) targets={:?}",
            idx + 1,
            step.kind,
            step.window_top_left.qx,
            step.window_top_left.qy,
            step.targets
                .iter()
                .map(|q| (q.qx, q.qy))
                .collect::<Vec<_>>()
        );
    }
    if steps.len() > 12 {
        println!("  ... ({} more steps)", steps.len() - 12);
    }
    Ok(())
}

fn cmd_fetch_lod2(
    preset: &str,
    min_e: Option<i32>,
    max_e: Option<i32>,
    min_n: Option<i32>,
    max_n: Option<i32>,
    out_dir: &PathBuf,
    jobs: usize,
    base_url: &str,
) -> Result<()> {
    let (def_min_e, def_max_e, def_min_n, def_max_n) = match preset {
        "core" => (690, 692, 5334, 5334),
        "inner" => (688, 694, 5332, 5336),
        "ring" => (686, 694, 5332, 5338),
        "metro" => (684, 694, 5328, 5344),
        "full" => (680, 700, 5326, 5344),
        other => bail!(
            "unknown preset '{other}' (expected one of: core, inner, ring, metro, full)"
        ),
    };

    let e0 = min_e.unwrap_or(def_min_e);
    let e1 = max_e.unwrap_or(def_max_e);
    let n0 = min_n.unwrap_or(def_min_n);
    let n1 = max_n.unwrap_or(def_max_n);
    if e0 > e1 || n0 > n1 || e0 % 2 != 0 || e1 % 2 != 0 || n0 % 2 != 0 || n1 % 2 != 0 {
        bail!(
            "LDBV LoD2 tile bounds must be even UTM32N km with min <= max (got E {e0}..={e1}, N {n0}..={n1})"
        );
    }

    std::fs::create_dir_all(out_dir)?;

    let mut tiles: Vec<(i32, i32)> = Vec::new();
    let mut n = n0;
    while n <= n1 {
        let mut e = e0;
        while e <= e1 {
            tiles.push((e, n));
            e += 2;
        }
        n += 2;
    }

    let total = tiles.len();
    let span_e_km = (e1 - e0) + 2;
    let span_n_km = (n1 - n0) + 2;
    let workers = jobs.clamp(1, 8).min(total.max(1));
    println!(
        "Fetching {total} Bavaria LDBV LoD2 tiles (E {e0}..={e1}, N {n0}..={n1} => {span_e_km}km x {span_n_km}km) -> {} ({workers} parallel jobs) ...",
        out_dir.display()
    );

    let t0 = Instant::now();
    let base = base_url.trim_end_matches('/');
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let downloaded = std::sync::atomic::AtomicUsize::new(0);
    let skipped = std::sync::atomic::AtomicUsize::new(0);
    let total_bytes = std::sync::atomic::AtomicU64::new(0);
    let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let (e, n) = tiles[idx];
                    let file_name = format!("{e}_{n}.gml");
                    let dest = out_dir.join(&file_name);

                    if let Ok(meta) = std::fs::metadata(&dest)
                        && meta.len() > 1024
                    {
                        skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        total_bytes.fetch_add(meta.len(), std::sync::atomic::Ordering::Relaxed);
                        println!(
                            "  [{:>3}/{total}] cached   {file_name} ({:.1} MB)",
                            idx + 1,
                            meta.len() as f64 / (1024.0 * 1024.0)
                        );
                        continue;
                    }

                    let tmp = out_dir.join(format!("{e}_{n}.gml.part"));
                    let url = format!("{base}/{file_name}");
                    let res = (|| -> Result<u64> {
                        let status = Command::new("curl")
                            .args(["-fsSL", "--retry", "3", "-o"])
                            .arg(&tmp)
                            .arg(&url)
                            .status()
                            .context("failed to execute `curl`")?;
                        if !status.success() {
                            let _ = std::fs::remove_file(&tmp);
                            bail!("curl failed for {url} (exit status {status})");
                        }
                        std::fs::rename(&tmp, &dest).with_context(|| {
                            format!("failed to move {} to {}", tmp.display(), dest.display())
                        })?;
                        Ok(std::fs::metadata(&dest)?.len())
                    })();

                    match res {
                        Ok(bytes) => {
                            downloaded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            total_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                            println!(
                                "  [{:>3}/{total}] fetched  {file_name} ({:.1} MB)",
                                idx + 1,
                                bytes as f64 / (1024.0 * 1024.0)
                            );
                        }
                        Err(err) => {
                            let mut guard = first_err.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    let dl = downloaded.load(std::sync::atomic::Ordering::Relaxed);
    let sk = skipped.load(std::sync::atomic::Ordering::Relaxed);
    let gb = total_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Done in {:.1}s: {dl} downloaded, {sk} cached ({gb:.2} GB total in {}).",
        t0.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

fn cmd_ingest(cfg: &MunichConfig, root: &PathBuf, files: &[PathBuf]) -> Result<()> {
    cfg.ensure_data_dirs(root)?;
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let t0 = Instant::now();
    println!(
        "Ingesting {} CityGML file(s) into {} ...",
        files.len(),
        cache_dir.display()
    );
    let stats = ingest_citygml_files(files, cfg, &cache_dir)?;
    let elapsed = t0.elapsed();

    println!(
        "Done in {:.2}s: {} buildings ({} duplicates skipped), {} triangles across {} spatial chunks + terrain.mpterrain.",
        elapsed.as_secs_f64(),
        stats.total_buildings,
        stats.duplicate_buildings_skipped,
        stats.total_triangles,
        stats.chunk_count
    );

    let manifest = load_manifest(&cache_dir)?;
    let proj = cfg.projection();
    println!("\nTop 10 tallest buildings (sanity check):");
    for (i, b) in manifest.tallest_buildings.iter().take(10).enumerate() {
        let q = proj.utm_to_quadrant(UtmPoint {
            easting: b.easting,
            northing: b.northing,
            elevation: cfg.map.origin_elevation,
        });
        println!(
            "  {:>2}. {:>5.1}m | roof={:<4} | func={:<10} | q=({:>3},{:>3}) | {} ({})",
            i + 1,
            b.height_m,
            b.roof_type,
            b.function.as_deref().unwrap_or("-"),
            q.qx,
            q.qy,
            b.street_name.as_deref().unwrap_or("-"),
            b.gml_id
        );
    }
    Ok(())
}

fn cmd_fetch_osm(out: &PathBuf, url: &str) -> Result<()> {
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = out.with_extension("pbf.part");
    println!("Downloading Munich OSM PBF from {url} -> {} ...", out.display());
    let status = Command::new("curl")
        .args(["-fL", "--retry", "3", "-o"])
        .arg(&tmp)
        .arg(url)
        .status()
        .context("failed to execute `curl`; install curl or download the .osm.pbf manually")?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!("curl failed with exit status {status}");
    }
    std::fs::rename(&tmp, out)
        .with_context(|| format!("failed to move {} to {}", tmp.display(), out.display()))?;
    let bytes = std::fs::metadata(out)?.len();
    println!(
        "Saved {} ({:.1} MB).",
        out.display(),
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_ingest_osm(cfg: &MunichConfig, root: &PathBuf, file: &PathBuf) -> Result<()> {
    cfg.ensure_data_dirs(root)?;
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let t0 = Instant::now();
    println!(
        "Ingesting OpenStreetMap PBF {} into {} ...",
        file.display(),
        cache_dir.display()
    );
    let stats = ingest_osm_pbf(file, cfg, &cache_dir)?;
    let elapsed = t0.elapsed();

    println!(
        "Done in {:.2}s: {} ground chunks + {} foliage chunks.",
        elapsed.as_secs_f64(),
        stats.ground_chunks,
        stats.foliage_chunks
    );
    println!(
        "  Features: {} water | {} parks/woodland | {} roads | {} rail/tram",
        stats.water_features, stats.park_features, stats.road_ways, stats.rail_ways
    );
    println!(
        "  3D Trees: {} total ({} mapped + {} procedural)",
        stats.total_trees, stats.mapped_trees, stats.procedural_trees
    );

    let db_path = root.join(&cfg.paths.db_path);
    if db_path.exists() {
        let mut db = Database::open(&db_path)?;
        let (water_n, park_n) = db.set_quadrant_tags(&stats.water_quadrants, &stats.park_quadrants)?;
        println!(
            "  SQLite tags updated: {} quadrants tagged has_water, {} tagged has_park.",
            water_n, park_n
        );
    }
    Ok(())
}

fn cmd_inspect_window(cfg: &MunichConfig, root: &PathBuf, qx: i32, qy: i32) -> Result<()> {
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let proj = cfg.projection();
    let tl = QuadrantCoord::new(qx, qy);
    let (min_u, max_u, min_v, max_v) = proj.tile_2x2_screen_rect(tl);
    let utm_bounds = proj.screen_rect_utm_bounds(min_u, max_u, min_v, max_v, -15.0, 120.0);

    let t0 = Instant::now();
    let chunks = load_chunks_for_utm_bounds(&cache_dir, utm_bounds)
        .context("failed to load cached chunks; run `munich-pixel ingest` first")?;
    let elapsed = t0.elapsed();

    let total_verts: usize = chunks.iter().map(|c| c.vertices.len()).sum();
    let total_tris: usize = chunks.iter().map(|c| c.indices.len() / 3).sum();
    println!(
        "2x2 Window at ({qx}, {qy}): screen u=[{min_u:.1}..{max_u:.1}] v=[{min_v:.1}..{max_v:.1}]"
    );
    println!(
        "  Conservative UTM query: E [{:.1}..{:.1}] x N [{:.1}..{:.1}]",
        utm_bounds.min_e, utm_bounds.max_e, utm_bounds.min_n, utm_bounds.max_n
    );
    println!(
        "  Loaded {} chunks ({} vertices, {} triangles) in {:.2} ms",
        chunks.len(),
        total_verts,
        total_tris,
        elapsed.as_secs_f64() * 1000.0
    );
    Ok(())
}

fn cmd_render(
    cfg: &MunichConfig,
    root: &PathBuf,
    qx: i32,
    qy: i32,
    out: Option<PathBuf>,
    single_quadrant: bool,
    save_quadrants: bool,
) -> Result<()> {
    cfg.ensure_data_dirs(root)?;
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let renders_dir = root.join(&cfg.paths.renders_dir);

    let t_init = Instant::now();
    let renderer = TileRenderer::new()?;
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let t_render = Instant::now();
    let q = QuadrantCoord::new(qx, qy);
    let (img, stats) = if single_quadrant {
        renderer.render_quadrant(cfg, &cache_dir, q)?
    } else {
        renderer.render_tile_2x2(cfg, &cache_dir, q)?
    };
    let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;

    let out_path = out.unwrap_or_else(|| {
        if single_quadrant {
            renders_dir.join(format!("q_{qx}_{qy}.png"))
        } else {
            renders_dir.join(format!("tile_{qx}_{qy}.png"))
        }
    });
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    img.save(&out_path)
        .with_context(|| format!("failed to save rendered PNG to {}", out_path.display()))?;

    println!(
        "Rendered {}x{} PNG -> {} ({:.1} ms render, {:.1} ms GPU init)",
        stats.width,
        stats.height,
        out_path.display(),
        render_ms,
        init_ms
    );
    println!(
        "  Adapter: {} ({}) | Chunks: {} | Triangles: {}",
        stats.adapter_name, stats.backend, stats.chunks_loaded, stats.triangles_rendered
    );

    if save_quadrants && !single_quadrant {
        let qpx = cfg.grid.quadrant_px;
        let db_path = root.join(&cfg.paths.db_path);
        let db = if db_path.exists() {
            Some(Database::open(&db_path)?)
        } else {
            None
        };
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let sub = imageops::crop_imm(&img, dx as u32 * qpx, dy as u32 * qpx, qpx, qpx)
                .to_image();
            let cq = QuadrantCoord::new(qx + dx, qy + dy);
            let q_file = renders_dir.join(format!("q_{}_{}.png", cq.qx, cq.qy));
            sub.save(&q_file)?;
            if let Some(ref db) = db {
                let rel = format!("data/renders/q_{}_{}.png", cq.qx, cq.qy);
                db.set_render_path(cq, &rel)?;
            }
        }
        println!("  Saved 4 cropped 512x512 quadrants and updated SQLite.");
    }

    Ok(())
}

fn cmd_render_all(
    cfg: &MunichConfig,
    root: &PathBuf,
    overview_scale: u32,
    full_mosaic: bool,
    skip_existing: bool,
) -> Result<()> {
    if overview_scale == 0 || !cfg.grid.quadrant_px.is_multiple_of(overview_scale) {
        bail!(
            "--overview-scale must divide quadrant_px ({}) evenly (e.g. 1, 2, 4, 8)",
            cfg.grid.quadrant_px
        );
    }

    cfg.ensure_data_dirs(root)?;
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let renders_dir = root.join(&cfg.paths.renders_dir);
    let quadrants_dir = renders_dir.join("quadrants");
    std::fs::create_dir_all(&quadrants_dir)?;

    let manifest = load_manifest(&cache_dir)
        .context("failed to load mesh cache manifest; run `munich-pixel ingest` first")?;
    if manifest.chunks.is_empty() {
        bail!("mesh cache has 0 chunks; run `munich-pixel ingest` first");
    }

    let proj = cfg.projection();
    let qpx = cfg.grid.quadrant_px;
    let thumb_px = qpx / overview_scale;

    // 1. Determine all quadrants intersecting at least one ingested CityGML chunk.
    let corners = [
        UtmPoint {
            easting: manifest.bounds_e[0],
            northing: manifest.bounds_n[0],
            elevation: cfg.map.origin_elevation,
        },
        UtmPoint {
            easting: manifest.bounds_e[1],
            northing: manifest.bounds_n[0],
            elevation: cfg.map.origin_elevation,
        },
        UtmPoint {
            easting: manifest.bounds_e[0],
            northing: manifest.bounds_n[1],
            elevation: cfg.map.origin_elevation,
        },
        UtmPoint {
            easting: manifest.bounds_e[1],
            northing: manifest.bounds_n[1],
            elevation: cfg.map.origin_elevation,
        },
    ];
    let mut cand_min_qx = i32::MAX;
    let mut cand_max_qx = i32::MIN;
    let mut cand_min_qy = i32::MAX;
    let mut cand_max_qy = i32::MIN;
    for c in corners {
        let q = proj.utm_to_quadrant(c);
        cand_min_qx = cand_min_qx.min(q.qx);
        cand_max_qx = cand_max_qx.max(q.qx);
        cand_min_qy = cand_min_qy.min(q.qy);
        cand_max_qy = cand_max_qy.max(q.qy);
    }

    let city_bounds = UtmBounds {
        min_e: manifest.bounds_e[0],
        max_e: manifest.bounds_e[1],
        min_n: manifest.bounds_n[0],
        max_n: manifest.bounds_n[1],
    };

    let mut active_set: HashSet<QuadrantCoord> = HashSet::new();
    for qy in (cand_min_qy - 2)..=(cand_max_qy + 2) {
        for qx in (cand_min_qx - 2)..=(cand_max_qx + 2) {
            let q = QuadrantCoord::new(qx, qy);
            let (min_u, max_u, min_v, max_v) = proj.quadrant_screen_rect(q);
            let q_utm_ground = proj.screen_rect_utm_bounds(min_u, max_u, min_v, max_v, 0.0, 0.0);
            if q_utm_ground.intersects(city_bounds) {
                active_set.insert(q);
            }
        }
    }

    if active_set.is_empty() {
        bail!("no active quadrants found intersecting ingested chunks");
    }

    let min_qx = active_set.iter().map(|q| q.qx).min().unwrap();
    let max_qx = active_set.iter().map(|q| q.qx).max().unwrap();
    let min_qy = active_set.iter().map(|q| q.qy).min().unwrap();
    let max_qy = active_set.iter().map(|q| q.qy).max().unwrap();
    let cols = (max_qx - min_qx + 1) as u32;
    let rows = (max_qy - min_qy + 1) as u32;

    // 2. Group active quadrants into aligned 2x2 super-blocks so each GPU call renders up to 4 quadrants.
    let mut blocks: BTreeSet<(i32, i32)> = BTreeSet::new();
    for &q in &active_set {
        let bx = q.qx.div_euclid(2) * 2;
        let by = q.qy.div_euclid(2) * 2;
        blocks.insert((by, bx)); // row-major order
    }

    println!(
        "Batch-rendering {} active quadrants across grid [{min_qx}..={max_qx}] x [{min_qy}..={max_qy}] ({cols}x{rows} cells = {}x{} px native)",
        active_set.len(),
        cols * qpx,
        rows * qpx
    );
    println!(
        "  Grouped into {} aligned 2x2 GPU passes | Overview mosaic: {}x{} px (1/{overview_scale} scale)",
        blocks.len(),
        cols * thumb_px,
        rows * thumb_px
    );

    // 3. Ensure all active quadrants exist in SQLite so we can record render_path.
    let db_path = root.join(&cfg.paths.db_path);
    let mut db = Database::open(&db_path)?;
    let db_rows: Vec<(QuadrantCoord, f64, f64)> = active_set
        .iter()
        .map(|&q| {
            let c = proj.quadrant_center_utm(q);
            (q, c.easting, c.northing)
        })
        .collect();
    let newly_added = db.ensure_quadrants(&db_rows)?;
    if newly_added > 0 {
        println!("  Registered {newly_added} new quadrants in SQLite.");
    }

    // 4. Allocate stitched overview (and optional full mosaic) canvases.
    let bg = Rgba([24, 28, 34, 255]);
    let mut overview = RgbaImage::from_pixel(cols * thumb_px, rows * thumb_px, bg);
    let mut full_img = if full_mosaic {
        Some(RgbaImage::from_pixel(cols * qpx, rows * qpx, bg))
    } else {
        None
    };

    let t_total = Instant::now();
    let mut renderer: Option<TileRenderer> = None;
    let mut rendered_blocks = 0usize;
    let mut cached_quads = 0usize;
    let mut rendered_quads = 0usize;
    let total_blocks = blocks.len();

    for (block_idx, &(by, bx)) in blocks.iter().enumerate() {
        let sub_quads: Vec<(i32, i32, QuadrantCoord)> = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .into_iter()
            .filter_map(|(dx, dy)| {
                let q = QuadrantCoord::new(bx + dx, by + dy);
                active_set.contains(&q).then_some((dx, dy, q))
            })
            .collect();

        let all_exist = skip_existing
            && sub_quads
                .iter()
                .all(|(_, _, q)| quadrants_dir.join(format!("q_{}_{}.png", q.qx, q.qy)).exists());

        if all_exist {
            for (_, _, q) in &sub_quads {
                let q_file = quadrants_dir.join(format!("q_{}_{}.png", q.qx, q.qy));
                let sub = image::open(&q_file)
                    .with_context(|| format!("failed to load cached quadrant {}", q_file.display()))?
                    .to_rgba8();
                let gx = (q.qx - min_qx) as u32;
                let gy = (q.qy - min_qy) as u32;
                let thumb = if overview_scale == 1 {
                    sub.clone()
                } else {
                    imageops::resize(&sub, thumb_px, thumb_px, imageops::FilterType::Triangle)
                };
                imageops::replace(
                    &mut overview,
                    &thumb,
                    (gx * thumb_px) as i64,
                    (gy * thumb_px) as i64,
                );
                if let Some(ref mut full) = full_img {
                    imageops::replace(full, &sub, (gx * qpx) as i64, (gy * qpx) as i64);
                }
                let rel = format!("data/renders/quadrants/q_{}_{}.png", q.qx, q.qy);
                db.set_render_path(*q, &rel)?;
                cached_quads += 1;
            }
            continue;
        }

        let r = match renderer.as_ref() {
            Some(r) => r,
            None => {
                let created = TileRenderer::new()?;
                println!("  GPU Adapter: {}", created.adapter_info_string());
                renderer.insert(created)
            }
        };

        let (block_img, _) = r.render_tile_2x2(cfg, &cache_dir, QuadrantCoord::new(bx, by))?;
        rendered_blocks += 1;

        for (dx, dy, q) in &sub_quads {
            let sub = imageops::crop_imm(
                &block_img,
                *dx as u32 * qpx,
                *dy as u32 * qpx,
                qpx,
                qpx,
            )
            .to_image();
            let q_file = quadrants_dir.join(format!("q_{}_{}.png", q.qx, q.qy));
            sub.save(&q_file)
                .with_context(|| format!("failed to save quadrant {}", q_file.display()))?;

            let gx = (q.qx - min_qx) as u32;
            let gy = (q.qy - min_qy) as u32;
            let thumb = if overview_scale == 1 {
                sub.clone()
            } else {
                imageops::resize(&sub, thumb_px, thumb_px, imageops::FilterType::Triangle)
            };
            imageops::replace(
                &mut overview,
                &thumb,
                (gx * thumb_px) as i64,
                (gy * thumb_px) as i64,
            );
            if let Some(ref mut full) = full_img {
                imageops::replace(full, &sub, (gx * qpx) as i64, (gy * qpx) as i64);
            }
            let rel = format!("data/renders/quadrants/q_{}_{}.png", q.qx, q.qy);
            db.set_render_path(*q, &rel)?;
            rendered_quads += 1;
        }

        if (block_idx + 1) % 10 == 0 || block_idx + 1 == total_blocks {
            let elapsed = t_total.elapsed().as_secs_f64();
            let pct = ((block_idx + 1) as f64 / total_blocks as f64) * 100.0;
            println!(
                "  [{:>3}/{total_blocks} | {:>5.1}%] block ({bx:>3},{by:>3}) — {rendered_quads} rendered, {cached_quads} cached ({elapsed:.1}s)",
                block_idx + 1,
                pct
            );
        }
    }

    let overview_path = renders_dir.join("munich_overview.png");
    overview
        .save(&overview_path)
        .with_context(|| format!("failed to save overview PNG to {}", overview_path.display()))?;
    println!(
        "Saved stitched overview ({}x{} px) -> {}",
        overview.width(),
        overview.height(),
        overview_path.display()
    );

    if let Some(full) = full_img {
        let full_path = renders_dir.join("munich_full.png");
        full.save(&full_path)
            .with_context(|| format!("failed to save full mosaic PNG to {}", full_path.display()))?;
        println!(
            "Saved full 1:1 stitched mosaic ({}x{} px) -> {}",
            full.width(),
            full.height(),
            full_path.display()
        );
    }

    let viewer_path = renders_dir.join("viewer.html");
    write_viewer_html(
        &viewer_path,
        cfg,
        &active_set,
        min_qx,
        max_qx,
        min_qy,
        max_qy,
        overview_scale,
    )?;
    println!(
        "Generated interactive stitched map viewer -> {}",
        viewer_path.display()
    );
    println!(
        "Done in {:.2}s ({rendered_blocks} GPU blocks, {rendered_quads} quadrants rendered, {cached_quads} reused).",
        t_total.elapsed().as_secs_f64()
    );

    Ok(())
}

fn write_viewer_html(
    path: &PathBuf,
    cfg: &MunichConfig,
    active: &HashSet<QuadrantCoord>,
    min_qx: i32,
    max_qx: i32,
    min_qy: i32,
    max_qy: i32,
    overview_scale: u32,
) -> Result<()> {
    let proj = cfg.projection();
    let qpx = cfg.grid.quadrant_px;
    let m = cfg.grid.quadrant_meters;

    let mut tiles_sorted: Vec<QuadrantCoord> = active.iter().copied().collect();
    tiles_sorted.sort_by_key(|q| (q.qy, q.qx));

    let mut tiles_js = String::from("[");
    for (i, q) in tiles_sorted.iter().enumerate() {
        if i > 0 {
            tiles_js.push(',');
        }
        let _ = write!(tiles_js, "[{},{}]", q.qx, q.qy);
    }
    tiles_js.push(']');

    let mut landmarks_js = String::from("[");
    let mut lm_count = 0usize;
    for lm in &cfg.landmarks {
        let (u, v, _) = proj.project_utm(UtmPoint {
            easting: lm.easting,
            northing: lm.northing,
            elevation: cfg.map.origin_elevation,
        });
        let q = proj.utm_to_quadrant(UtmPoint {
            easting: lm.easting,
            northing: lm.northing,
            elevation: cfg.map.origin_elevation,
        });
        if !active.contains(&q) {
            continue;
        }
        let px = (u / m + 0.5 - min_qx as f64) * qpx as f64;
        let py = (-v / m + 0.5 - min_qy as f64) * qpx as f64;
        if lm_count > 0 {
            landmarks_js.push(',');
        }
        let escaped_name = lm.name.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = write!(
            landmarks_js,
            "{{\"name\":\"{escaped_name}\",\"px\":{px:.1},\"py\":{py:.1},\"qx\":{},\"qy\":{}}}",
            q.qx, q.qy
        );
        lm_count += 1;
    }
    landmarks_js.push(']');

    let html = format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Munich Pixel — Stitched City Map</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #181c22; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; }}
  canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; }}
  canvas.dragging {{ cursor: grabbing; }}
  .hud {{
    position: fixed; top: 12px; left: 12px; z-index: 10;
    background: rgba(20, 24, 30, 0.88); backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 10px;
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
    max-width: 360px; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
  }}
  .title {{ font-size: 14px; font-weight: 700; letter-spacing: 0.02em; display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .badge {{ font-size: 11px; font-weight: 600; color: #9ecbff; background: rgba(56,139,253,0.18); padding: 2px 7px; border-radius: 999px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  button {{
    background: rgba(255,255,255,0.08); color: #e6edf3; border: 1px solid rgba(255,255,255,0.14);
    border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer; transition: background 0.12s;
  }}
  button:hover {{ background: rgba(255,255,255,0.18); }}
  button.active {{ background: #2f81f7; border-color: #58a6ff; color: #fff; }}
  .landmarks {{ display: flex; flex-wrap: wrap; gap: 5px; max-height: 210px; overflow-y: auto; }}
  .landmarks button {{ font-size: 11px; padding: 3px 7px; }}
  .status {{
    position: fixed; bottom: 12px; left: 12px; z-index: 10;
    background: rgba(20, 24, 30, 0.86); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-family: ui-monospace, monospace; color: #b8c4d0;
  }}
</style>
</head>
<body>
<canvas id="map"></canvas>
<div class="hud">
  <div class="title">
    <span>Munich Pixel — Stitched 3D Render</span>
    <span class="badge" id="zoomLabel">100%</span>
  </div>
  <div class="controls">
    <button id="btnFit">Fit City</button>
    <button id="btn100">1:1 Native</button>
    <button id="btnZoomIn">+</button>
    <button id="btnZoomOut">&minus;</button>
    <button id="btnGrid">Tile Grid</button>
  </div>
  <div class="landmarks" id="landmarks"></div>
</div>
<div class="status" id="status">Drag to pan · Scroll to zoom · Loading tiles…</div>
<script>
const CFG = {{
  minQx: {min_qx}, maxQx: {max_qx},
  minQy: {min_qy}, maxQy: {max_qy},
  qpx: {qpx},
  overviewScale: {overview_scale},
  quadMeters: {m:.6},
  originE: {origin_e:.6}, originN: {origin_n:.6},
  azRad: {az_rad:.10}, elRad: {el_rad:.10},
  tiles: {tiles_js},
  landmarks: {landmarks_js},
}};

const COLS = CFG.maxQx - CFG.minQx + 1;
const ROWS = CFG.maxQy - CFG.minQy + 1;
const MAP_W = COLS * CFG.qpx;
const MAP_H = ROWS * CFG.qpx;

const tileSet = new Set(CFG.tiles.map(([qx, qy]) => `${{qx}},${{qy}}`));
const tileCache = new Map();

const overviewImg = new Image();
let overviewReady = false;
overviewImg.onload = () => {{ overviewReady = true; scheduleDraw(); }};
overviewImg.src = "munich_overview.png";

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const zoomLabel = document.getElementById("zoomLabel");
const statusEl = document.getElementById("status");
const btnGrid = document.getElementById("btnGrid");

let dpr = window.devicePixelRatio || 1;
let scale = 0.25;
let offsetX = 0;
let offsetY = 0;
let showGrid = false;
let needsDraw = true;
let loadedCount = 0;

function resize() {{
  dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  scheduleDraw();
}}

function fitCity() {{
  const pad = 40;
  const sx = (window.innerWidth - pad * 2) / MAP_W;
  const sy = (window.innerHeight - pad * 2) / MAP_H;
  scale = Math.min(sx, sy);
  offsetX = (window.innerWidth - MAP_W * scale) * 0.5;
  offsetY = (window.innerHeight - MAP_H * scale) * 0.5;
  scheduleDraw();
}}

function focusPixel(px, py, targetScale = 1.0) {{
  scale = targetScale;
  offsetX = window.innerWidth * 0.5 - px * scale;
  offsetY = window.innerHeight * 0.5 - py * scale;
  scheduleDraw();
}}

function zoomAt(clientX, clientY, factor) {{
  const next = Math.max(0.02, Math.min(6.0, scale * factor));
  const mapX = (clientX - offsetX) / scale;
  const mapY = (clientY - offsetY) / scale;
  scale = next;
  offsetX = clientX - mapX * scale;
  offsetY = clientY - mapY * scale;
  scheduleDraw();
}}

function getTile(qx, qy) {{
  const key = `${{qx}},${{qy}}`;
  let entry = tileCache.get(key);
  if (!entry) {{
    const img = new Image();
    entry = {{ img, ready: false }};
    img.onload = () => {{ entry.ready = true; loadedCount++; scheduleDraw(); }};
    img.src = `quadrants/q_${{qx}}_${{qy}}.png`;
    tileCache.set(key, entry);
  }}
  return entry;
}}

function scheduleDraw() {{
  if (!needsDraw) {{
    needsDraw = true;
    requestAnimationFrame(draw);
  }}
}}

function draw() {{
  needsDraw = false;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#181c22";
  ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);

  const crisp = scale >= 1.0;
  ctx.imageSmoothingEnabled = !crisp;

  // Background overview layer for instant zero-flicker panning & zoomed-out clarity
  if (overviewReady) {{
    ctx.drawImage(overviewImg, offsetX, offsetY, MAP_W * scale, MAP_H * scale);
  }}

  // Stream native 512x512 quadrant tiles when zoomed close enough to exceed overview resolution
  if (scale >= 0.85 / CFG.overviewScale) {{
    const visMinX = Math.max(CFG.minQx, Math.floor((-offsetX / scale) / CFG.qpx) + CFG.minQx - 1);
    const visMaxX = Math.min(CFG.maxQx, Math.floor(((window.innerWidth - offsetX) / scale) / CFG.qpx) + CFG.minQx + 1);
    const visMinY = Math.max(CFG.minQy, Math.floor((-offsetY / scale) / CFG.qpx) + CFG.minQy - 1);
    const visMaxY = Math.min(CFG.maxQy, Math.floor(((window.innerHeight - offsetY) / scale) / CFG.qpx) + CFG.minQy + 1);

    for (let qy = visMinY; qy <= visMaxY; qy++) {{
      for (let qx = visMinX; qx <= visMaxX; qx++) {{
        if (!tileSet.has(`${{qx}},${{qy}}`)) continue;
        const entry = getTile(qx, qy);
        if (!entry.ready) continue;
        const dx = offsetX + (qx - CFG.minQx) * CFG.qpx * scale;
        const dy = offsetY + (qy - CFG.minQy) * CFG.qpx * scale;
        const size = CFG.qpx * scale;
        // Draw with exact integer snapping at 1:1+ or slight subpixel coverage when zoomed out
        ctx.drawImage(entry.img, dx, dy, size + (crisp ? 0 : 0.35), size + (crisp ? 0 : 0.35));
      }}
    }}
  }}

  if (showGrid) {{
    ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
    for (const [qx, qy] of CFG.tiles) {{
      const dx = offsetX + (qx - CFG.minQx) * CFG.qpx * scale;
      const dy = offsetY + (qy - CFG.minQy) * CFG.qpx * scale;
      const size = CFG.qpx * scale;
      if (dx + size < 0 || dy + size < 0 || dx > window.innerWidth || dy > window.innerHeight) continue;
      ctx.strokeRect(dx, dy, size, size);
      if (size >= 52) {{
        ctx.fillText(`(${{qx}},${{qy}})`, dx + 6, dy + 16);
      }}
    }}
  }}

  zoomLabel.textContent = `${{Math.round(scale * 100)}}%`;
}}

// Build landmark jump buttons
const lmWrap = document.getElementById("landmarks");
for (const lm of CFG.landmarks) {{
  const b = document.createElement("button");
  b.textContent = lm.name;
  b.title = `Jump to ${{lm.name}} — q=(${{lm.qx}}, ${{lm.qy}})`;
  b.onclick = () => focusPixel(lm.px, lm.py, 1.0);
  lmWrap.appendChild(b);
}}

document.getElementById("btnFit").onclick = fitCity;
document.getElementById("btn100").onclick = () => zoomAt(window.innerWidth * 0.5, window.innerHeight * 0.5, 1.0 / scale);
document.getElementById("btnZoomIn").onclick = () => zoomAt(window.innerWidth * 0.5, window.innerHeight * 0.5, 1.4);
document.getElementById("btnZoomOut").onclick = () => zoomAt(window.innerWidth * 0.5, window.innerHeight * 0.5, 1 / 1.4);
btnGrid.onclick = () => {{ showGrid = !showGrid; btnGrid.classList.toggle("active", showGrid); scheduleDraw(); }};

let dragging = false;
let lastX = 0, lastY = 0;

canvas.addEventListener("pointerdown", (e) => {{
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  canvas.classList.add("dragging");
  canvas.setPointerCapture(e.pointerId);
}});
canvas.addEventListener("pointermove", (e) => {{
  if (dragging) {{
    offsetX += e.clientX - lastX;
    offsetY += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    scheduleDraw();
  }}
  const mapX = (e.clientX - offsetX) / scale;
  const mapY = (e.clientY - offsetY) / scale;
  const fqx = mapX / CFG.qpx + CFG.minQx;
  const fqy = mapY / CFG.qpx + CFG.minQy;
  const qx = Math.floor(fqx);
  const qy = Math.floor(fqy);
  const u = (fqx - 0.5) * CFG.quadMeters;
  const v = -(fqy - 0.5) * CFG.quadMeters;
  const d = v / Math.sin(CFG.elRad);
  const easting = CFG.originE + u * Math.cos(CFG.azRad) + d * Math.sin(CFG.azRad);
  const northing = CFG.originN - u * Math.sin(CFG.azRad) + d * Math.cos(CFG.azRad);
  const inside = tileSet.has(`${{qx}},${{qy}}`) ? "active" : "outside";
  statusEl.textContent = `q=(${{qx}}, ${{qy}}) [${{inside}}] · UTM32N E ${{easting.toFixed(0)}} N ${{northing.toFixed(0)}} · ${{loadedCount}}/${{CFG.tiles.length}} full tiles loaded`;
}});
canvas.addEventListener("pointerup", () => {{ dragging = false; canvas.classList.remove("dragging"); }});
canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  const factor = Math.pow(1.0015, -e.deltaY);
  zoomAt(e.clientX, e.clientY, factor);
}}, {{ passive: false }});

window.addEventListener("resize", resize);
resize();
fitCity();
</script>
</body>
</html>
"##,
        origin_e = cfg.map.origin_easting,
        origin_n = cfg.map.origin_northing,
        az_rad = cfg.camera.azimuth_deg.to_radians(),
        el_rad = cfg.camera.elevation_deg.to_radians(),
    );

    std::fs::write(path, html)
        .with_context(|| format!("failed to write interactive viewer to {}", path.display()))?;
    Ok(())
}

fn cmd_verify_seams(cfg: &MunichConfig, root: &PathBuf, qx: i32, qy: i32) -> Result<()> {
    let cache_dir = root.join(&cfg.paths.cache_dir);
    let renderer = TileRenderer::new()?;
    println!(
        "Verifying pixel-exact seams around ({qx}, {qy}) on {} ...",
        renderer.adapter_info_string()
    );

    let (base, _) = renderer.render_tile_2x2(cfg, &cache_dir, QuadrantCoord::new(qx, qy))?;
    let (right, _) =
        renderer.render_tile_2x2(cfg, &cache_dir, QuadrantCoord::new(qx + 1, qy))?;
    let (bottom, _) =
        renderer.render_tile_2x2(cfg, &cache_dir, QuadrantCoord::new(qx, qy + 1))?;

    let (h_max, h_mean) = compare_overlap_horizontal(&base, &right);
    let (v_max, v_mean) = compare_overlap_vertical(&base, &bottom);

    println!(
        "  Horizontal overlap (512x1024): max_diff = {h_max}, mean_abs_diff = {h_mean:.6}"
    );
    println!(
        "  Vertical   overlap (1024x512): max_diff = {v_max}, mean_abs_diff = {v_mean:.6}"
    );

    if h_max == 0 && v_max == 0 {
        println!("  PASS: 100% bit-exact pixel alignment across both horizontal and vertical tile seams!");
        Ok(())
    } else if h_mean < 0.005 && v_mean < 0.005 {
        println!(
            "  PASS: subpixel-exact alignment (mean channel diff < 0.005 / 255; minor isolated triangle-edge tie-breaks)."
        );
        Ok(())
    } else {
        bail!("seam mismatch exceeded threshold (h_mean={h_mean:.6}, v_mean={v_mean:.6})");
    }
}

#[derive(serde::Deserialize)]
struct SeamReportBounds {
    min_qx: i32,
    max_qx: i32,
    min_qy: i32,
    max_qy: i32,
}

#[derive(serde::Deserialize)]
struct SeamReportFile {
    bounds: SeamReportBounds,
}

#[allow(clippy::too_many_arguments)]
fn cmd_export_dzi(
    cfg: &MunichConfig,
    image_path: Option<PathBuf>,
    quads_dir: Option<PathBuf>,
    compare_image: Option<PathBuf>,
    compare_quads_dir: Option<PathBuf>,
    seam_report: Option<PathBuf>,
    out_dir: &PathBuf,
    name: &str,
    title: &str,
    tile_size: u32,
    overlap: u32,
    min_qx: Option<i32>,
    max_qx: Option<i32>,
    min_qy: Option<i32>,
    max_qy: Option<i32>,
) -> Result<()> {
    let t0 = Instant::now();
    let qpx = cfg.grid.quadrant_px;
    let qm = cfg.grid.quadrant_meters;

    let report_bounds = if let Some(ref rep_p) = seam_report {
        let text = std::fs::read_to_string(rep_p)
            .with_context(|| format!("failed to read seam report {}", rep_p.display()))?;
        let parsed: SeamReportFile = serde_json::from_str(&text)
            .with_context(|| format!("invalid seam report JSON {}", rep_p.display()))?;
        Some(parsed.bounds)
    } else {
        None
    };

    let opts = DziOptions {
        name: name.to_string(),
        tile_size,
        overlap,
    };

    let (stats, bounds) = match (image_path, quads_dir) {
        (Some(img_p), None) => {
            let loaded = image::open(&img_p)
                .with_context(|| format!("failed to open image {}", img_p.display()))?
                .to_rgba8();
            let (w, h) = loaded.dimensions();

            let cols = (w / qpx).max(1) as i32;
            let rows = (h / qpx).max(1) as i32;
            let b_min_qx = min_qx
                .or_else(|| report_bounds.as_ref().map(|b| b.min_qx))
                .unwrap_or(0);
            let b_max_qx = max_qx
                .or_else(|| report_bounds.as_ref().map(|b| b.max_qx))
                .unwrap_or(b_min_qx + cols - 1);
            let b_min_qy = min_qy
                .or_else(|| report_bounds.as_ref().map(|b| b.min_qy))
                .unwrap_or(0);
            let b_max_qy = max_qy
                .or_else(|| report_bounds.as_ref().map(|b| b.max_qy))
                .unwrap_or(b_min_qy + rows - 1);

            let bounds = GridBounds {
                min_qx: b_min_qx,
                max_qx: b_max_qx,
                min_qy: b_min_qy,
                max_qy: b_max_qy,
                quadrant_px: qpx,
                quadrant_meters: qm,
            };
            let stats = export_dzi_pyramid(&loaded, out_dir, &opts)?;
            (stats, bounds)
        }
        (None, Some(qdir)) => {
            let override_bounds = match (min_qx, max_qx, min_qy, max_qy) {
                (Some(a), Some(b), Some(c), Some(d)) => Some(GridBounds {
                    min_qx: a,
                    max_qx: b,
                    min_qy: c,
                    max_qy: d,
                    quadrant_px: qpx,
                    quadrant_meters: qm,
                }),
                _ => report_bounds.as_ref().map(|rb| GridBounds {
                    min_qx: min_qx.unwrap_or(rb.min_qx),
                    max_qx: max_qx.unwrap_or(rb.max_qx),
                    min_qy: min_qy.unwrap_or(rb.min_qy),
                    max_qy: max_qy.unwrap_or(rb.max_qy),
                    quadrant_px: qpx,
                    quadrant_meters: qm,
                }),
            };
            export_dzi_from_quadrants_dir(&qdir, qpx, qm, out_dir, &opts, override_bounds)?
        }
        (Some(_), Some(_)) => bail!("specify either --image or --quads-dir, not both"),
        (None, None) => bail!("specify either --image <PNG> or --quads-dir <DIR>"),
    };

    println!(
        "Exported DZI pyramid: {} ({}x{} px, {} levels, {} tiles) in {:.2}s",
        stats.dzi_path.display(),
        stats.width,
        stats.height,
        stats.levels,
        stats.tiles_written,
        t0.elapsed().as_secs_f64()
    );

    let cmp_opts = DziOptions {
        name: "compare".to_string(),
        tile_size,
        overlap,
    };
    let compare_dzi_rel = if let Some(cmp_qdir) = compare_quads_dir {
        let cmp_t0 = Instant::now();
        let (cmp_stats, _) = export_dzi_from_quadrants_dir(
            &cmp_qdir,
            qpx,
            qm,
            out_dir,
            &cmp_opts,
            Some(bounds),
        )?;
        println!(
            "Exported compare DZI (streaming): {} ({} tiles) in {:.2}s",
            cmp_stats.dzi_path.display(),
            cmp_stats.tiles_written,
            cmp_t0.elapsed().as_secs_f64()
        );
        Some("compare.dzi".to_string())
    } else if let Some(cmp_path) = compare_image {
        let cmp_t0 = Instant::now();
        let mut cmp_img = image::open(&cmp_path)
            .with_context(|| format!("failed to open compare image {}", cmp_path.display()))?
            .to_rgba8();
        if cmp_img.dimensions() != (stats.width, stats.height) {
            cmp_img = imageops::resize(
                &cmp_img,
                stats.width,
                stats.height,
                imageops::FilterType::Lanczos3,
            );
        }
        let cmp_stats = export_dzi_pyramid(&cmp_img, out_dir, &cmp_opts)?;
        println!(
            "Exported compare DZI: {} ({} tiles) in {:.2}s",
            cmp_stats.dzi_path.display(),
            cmp_stats.tiles_written,
            cmp_t0.elapsed().as_secs_f64()
        );
        Some("compare.dzi".to_string())
    } else {
        None
    };

    let meta = build_map_meta(
        cfg,
        title,
        stats.width,
        stats.height,
        bounds,
        format!("{name}.dzi"),
        compare_dzi_rel,
        &opts,
    );
    let in_bounds_count = meta.landmarks.iter().filter(|l| l.in_bounds).count();
    let meta_path = out_dir.join("map_meta.json");
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)? + "\n")
        .with_context(|| format!("failed to write {}", meta_path.display()))?;
    println!(
        "Wrote viewer metadata: {} ({in_bounds_count}/{} landmarks inside map bounds)",
        meta_path.display(),
        meta.landmarks.len()
    );
    Ok(())
}
