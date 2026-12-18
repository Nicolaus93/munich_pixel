use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use image::imageops;
use mp_core::{Database, MunichConfig, QuadrantCoord, UtmPoint, plan_rect};
use mp_geo::{ingest_citygml_files, load_chunks_for_utm_bounds, load_manifest};
use mp_render::{TileRenderer, compare_overlap_horizontal, compare_overlap_vertical};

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
    /// Ingest Bavaria LDBV LoD2 CityGML files into the spatially indexed binary mesh cache
    Ingest {
        /// One or more .gml CityGML files (e.g. assets/innenstadt.gml assets/lehel.gml)
        #[arg(required = true)]
        files: Vec<PathBuf>,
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
    /// Verify pixel-exact alignment across overlapping horizontal and vertical 2x2 renders
    VerifySeams {
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        qx: i32,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        qy: i32,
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
        Commands::Ingest { files } => cmd_ingest(&cfg, &root, &files),
        Commands::InspectWindow { qx, qy } => cmd_inspect_window(&cfg, &root, qx, qy),
        Commands::Render {
            qx,
            qy,
            out,
            single_quadrant,
            save_quadrants,
        } => cmd_render(&cfg, &root, qx, qy, out, single_quadrant, save_quadrants),
        Commands::VerifySeams { qx, qy } => cmd_verify_seams(&cfg, &root, qx, qy),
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
