use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::{Rgba, RgbaImage, imageops};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::config::MunichConfig;
use crate::coords::UtmPoint;

/// Configuration for Deep Zoom Image (DZI) pyramid generation.
#[derive(Debug, Clone)]
pub struct DziOptions {
    /// Base filename stem for `<name>.dzi` and `<name>_files/`.
    pub name: String,
    /// Tile size in pixels (Deep Zoom standard is 256).
    pub tile_size: u32,
    /// Overlap in pixels along internal tile edges (standard is 1).
    pub overlap: u32,
}

impl Default for DziOptions {
    fn default() -> Self {
        Self {
            name: "munich".to_string(),
            tile_size: 256,
            overlap: 1,
        }
    }
}

/// Summary statistics from a completed DZI pyramid export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DziExportStats {
    pub width: u32,
    pub height: u32,
    pub max_level: u32,
    pub levels: u32,
    pub tiles_written: usize,
    pub dzi_path: PathBuf,
    pub files_dir: PathBuf,
}

/// Inclusive quadrant grid bounds for a stitched map export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridBounds {
    pub min_qx: i32,
    pub max_qx: i32,
    pub min_qy: i32,
    pub max_qy: i32,
    pub quadrant_px: u32,
    pub quadrant_meters: f64,
}

impl GridBounds {
    pub fn cols(self) -> u32 {
        (self.max_qx - self.min_qx + 1).max(0) as u32
    }

    pub fn rows(self) -> u32 {
        (self.max_qy - self.min_qy + 1).max(0) as u32
    }

    pub fn width_px(self) -> u32 {
        self.cols() * self.quadrant_px
    }

    pub fn height_px(self) -> u32 {
        self.rows() * self.quadrant_px
    }
}

/// Pre-projected Munich landmark metadata for the OpenSeaDragon viewer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewerLandmark {
    pub id: String,
    pub name: String,
    pub anchor: bool,
    pub easting: f64,
    pub northing: f64,
    pub qx: i32,
    pub qy: i32,
    pub pixel_x: f64,
    pub pixel_y: f64,
    /// Normalized OpenSeaDragon viewport X coordinate (`pixel_x / width`).
    pub osd_x: f64,
    /// Normalized OpenSeaDragon viewport Y coordinate (`pixel_y / width`).
    pub osd_y: f64,
    pub in_bounds: bool,
}

/// Complete viewer metadata emitted as `map_meta.json` alongside the DZI pyramid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapMeta {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub overlap: u32,
    pub format: String,
    pub dzi: String,
    pub compare_dzi: Option<String>,
    pub origin_easting: f64,
    pub origin_northing: f64,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub bounds: GridBounds,
    pub landmarks: Vec<ViewerLandmark>,
}

/// Compute the Deep Zoom maximum pyramid level for an image of size `(width, height)`.
pub fn dzi_max_level(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (max_dim as f64).log2().ceil() as u32
}

/// Compute the pixel dimensions `(level_w, level_h)` at pyramid `level` (`0..=max_level`).
pub fn dzi_level_size(width: u32, height: u32, level: u32, max_level: u32) -> (u32, u32) {
    let shift = max_level.saturating_sub(level);
    let divisor = 1u64 << shift;
    let lw = ((width as u64 + divisor - 1) / divisor).max(1) as u32;
    let lh = ((height as u64 + divisor - 1) / divisor).max(1) as u32;
    (lw, lh)
}

/// Export an RGBA image to a standard Microsoft Deep Zoom Image (`.dzi` + `_files/<level>/<col>_<row>.png`)
/// pyramid using parallel tile encoding via `rayon`.
pub fn export_dzi_pyramid(
    image: &RgbaImage,
    out_dir: &Path,
    opts: &DziOptions,
) -> Result<DziExportStats> {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        bail!("cannot export empty image ({width}x{height}) to DZI");
    }
    if opts.tile_size == 0 {
        bail!("DZI tile_size must be > 0");
    }

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create DZI output dir {}", out_dir.display()))?;

    let files_dir = out_dir.join(format!("{}_files", opts.name));
    if files_dir.exists() {
        fs::remove_dir_all(&files_dir)
            .with_context(|| format!("failed to clean existing {}", files_dir.display()))?;
    }
    fs::create_dir_all(&files_dir)
        .with_context(|| format!("failed to create {}", files_dir.display()))?;

    let max_level = dzi_max_level(width, height);
    let mut current: RgbaImage = image.clone();
    let mut total_tiles = 0usize;

    // Walk top-down from full resolution (max_level) to 1x1 (level 0), downscaling
    // incrementally by 2x each step for fast, anti-aliased mipmaps.
    for level in (0..=max_level).rev() {
        let (lw, lh) = dzi_level_size(width, height, level, max_level);
        if current.dimensions() != (lw, lh) {
            current = imageops::resize(&current, lw, lh, imageops::FilterType::Triangle);
        }

        let level_dir = files_dir.join(level.to_string());
        fs::create_dir_all(&level_dir)
            .with_context(|| format!("failed to create {}", level_dir.display()))?;

        let cols = lw.div_ceil(opts.tile_size);
        let rows = lh.div_ceil(opts.tile_size);
        let coords: Vec<(u32, u32)> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (c, r)))
            .collect();

        let tile_size = opts.tile_size;
        let overlap = opts.overlap;
        let level_img = &current;

        coords.par_iter().try_for_each(|&(col, row)| -> Result<()> {
            let x0 = if col == 0 {
                0
            } else {
                (col * tile_size).saturating_sub(overlap)
            };
            let y0 = if row == 0 {
                0
            } else {
                (row * tile_size).saturating_sub(overlap)
            };
            let x1 = ((col + 1) * tile_size + overlap).min(lw);
            let y1 = ((row + 1) * tile_size + overlap).min(lh);
            let tw = x1 - x0;
            let th = y1 - y0;

            let tile = imageops::crop_imm(level_img, x0, y0, tw, th).to_image();
            let tile_path = level_dir.join(format!("{col}_{row}.png"));
            tile.save(&tile_path)
                .with_context(|| format!("failed to save DZI tile {}", tile_path.display()))?;
            Ok(())
        })?;

        total_tiles += coords.len();
    }

    let dzi_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <Image xmlns=\"http://schemas.microsoft.com/deepzoom/2008\" Format=\"png\" Overlap=\"{}\" TileSize=\"{}\">\n\
           <Size Height=\"{}\" Width=\"{}\"/>\n\
         </Image>\n",
        opts.overlap, opts.tile_size, height, width
    );
    let dzi_path = out_dir.join(format!("{}.dzi", opts.name));
    fs::write(&dzi_path, dzi_xml)
        .with_context(|| format!("failed to write DZI descriptor {}", dzi_path.display()))?;

    Ok(DziExportStats {
        width,
        height,
        max_level,
        levels: max_level + 1,
        tiles_written: total_tiles,
        dzi_path,
        files_dir,
    })
}

/// Stitch a directory of `q_<qx>_<qy>.png` quadrant images into a single canvas,
/// inferring inclusive `GridBounds` automatically.
pub fn stitch_quadrants_dir(
    quads_dir: &Path,
    quadrant_px: u32,
    quadrant_meters: f64,
) -> Result<(RgbaImage, GridBounds)> {
    let mut entries: Vec<(i32, i32, PathBuf)> = Vec::new();
    for entry in fs::read_dir(quads_dir)
        .with_context(|| format!("failed to read quadrants dir {}", quads_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.extension().and_then(|e| e.to_str()) != Some("png") {
            continue;
        }
        let Some(rest) = stem.strip_prefix("q_") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('_').collect();
        if parts.len() != 2 {
            continue;
        }
        if let (Ok(qx), Ok(qy)) = (parts[0].parse::<i32>(), parts[1].parse::<i32>()) {
            entries.push((qx, qy, path));
        }
    }

    if entries.is_empty() {
        bail!(
            "no q_<qx>_<qy>.png files found in {}",
            quads_dir.display()
        );
    }

    let min_qx = entries.iter().map(|e| e.0).min().unwrap();
    let max_qx = entries.iter().map(|e| e.0).max().unwrap();
    let min_qy = entries.iter().map(|e| e.1).min().unwrap();
    let max_qy = entries.iter().map(|e| e.1).max().unwrap();

    let bounds = GridBounds {
        min_qx,
        max_qx,
        min_qy,
        max_qy,
        quadrant_px,
        quadrant_meters,
    };

    let mut canvas = RgbaImage::from_pixel(
        bounds.width_px(),
        bounds.height_px(),
        Rgba([18, 22, 30, 255]),
    );

    for (qx, qy, path) in entries {
        let mut tile = image::open(&path)
            .with_context(|| format!("failed to open quadrant {}", path.display()))?
            .to_rgba8();
        if tile.dimensions() != (quadrant_px, quadrant_px) {
            tile = imageops::resize(
                &tile,
                quadrant_px,
                quadrant_px,
                imageops::FilterType::Lanczos3,
            );
        }
        let ox = ((qx - min_qx) as u32) * quadrant_px;
        let oy = ((qy - min_qy) as u32) * quadrant_px;
        imageops::overlay(&mut canvas, &tile, ox as i64, oy as i64);
    }

    Ok((canvas, bounds))
}

/// Scan `quads_dir` for `q_<qx>_<qy>.png` files and return `(map, bounds)`.
fn scan_quadrants_dir(
    quads_dir: &Path,
    quadrant_px: u32,
    quadrant_meters: f64,
) -> Result<(std::collections::HashMap<(i32, i32), PathBuf>, GridBounds)> {
    let mut map = std::collections::HashMap::new();
    for entry in fs::read_dir(quads_dir)
        .with_context(|| format!("failed to read quadrants dir {}", quads_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.extension().and_then(|e| e.to_str()) != Some("png") {
            continue;
        }
        let Some(rest) = stem.strip_prefix("q_") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('_').collect();
        if parts.len() != 2 {
            continue;
        }
        if let (Ok(qx), Ok(qy)) = (parts[0].parse::<i32>(), parts[1].parse::<i32>()) {
            map.insert((qx, qy), path);
        }
    }

    if map.is_empty() {
        bail!("no q_<qx>_<qy>.png files found in {}", quads_dir.display());
    }

    let min_qx = map.keys().map(|k| k.0).min().unwrap();
    let max_qx = map.keys().map(|k| k.0).max().unwrap();
    let min_qy = map.keys().map(|k| k.1).min().unwrap();
    let max_qy = map.keys().map(|k| k.1).max().unwrap();

    Ok((
        map,
        GridBounds {
            min_qx,
            max_qx,
            min_qy,
            max_qy,
            quadrant_px,
            quadrant_meters,
        },
    ))
}

fn load_quadrant_row(
    map: &std::collections::HashMap<(i32, i32), PathBuf>,
    bounds: GridBounds,
    row_idx: u32,
) -> Result<RgbaImage> {
    let qpx = bounds.quadrant_px;
    let cols = bounds.cols();
    let qy = bounds.min_qy + row_idx as i32;
    let bg = Rgba([18, 22, 30, 255]);

    // Load all quadrants in this row in parallel with rayon
    let tiles: Vec<(u32, RgbaImage)> = (0..cols)
        .into_par_iter()
        .filter_map(|c| {
            let qx = bounds.min_qx + c as i32;
            map.get(&(qx, qy)).map(|p| (c, p.clone()))
        })
        .map(|(c, path)| -> Result<(u32, RgbaImage)> {
            let mut tile = image::open(&path)
                .with_context(|| format!("failed to open quadrant {}", path.display()))?
                .to_rgba8();
            if tile.dimensions() != (qpx, qpx) {
                tile = imageops::resize(&tile, qpx, qpx, imageops::FilterType::Lanczos3);
            }
            Ok((c, tile))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut strip = RgbaImage::from_pixel(cols * qpx, qpx, bg);
    for (c, tile) in tiles {
        imageops::replace(&mut strip, &tile, (c * qpx) as i64, 0);
    }
    Ok(strip)
}

/// Crop a tile from a 3-strip sliding window (`prev`, `curr`, `next`), each of height `strip_h`,
/// where `curr` occupies global `y` range `[row_idx * strip_h .. (row_idx + 1) * strip_h)`.
fn crop_from_strips(
    prev: Option<&RgbaImage>,
    curr: &RgbaImage,
    next: Option<&RgbaImage>,
    row_idx: u32,
    strip_h: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> RgbaImage {
    let curr_y_start = row_idx * strip_h;
    let curr_y_end = curr_y_start + strip_h;
    let mut out = RgbaImage::new(tw, th);
    for dy in 0..th {
        let gy = y0 + dy;
        let (src, sy) = if gy < curr_y_start {
            (prev.expect("prev strip required for top overlap"), gy - (curr_y_start - strip_h))
        } else if gy >= curr_y_end {
            (next.expect("next strip required for bottom overlap"), gy - curr_y_end)
        } else {
            (curr, gy - curr_y_start)
        };
        for dx in 0..tw {
            out.put_pixel(dx, dy, *src.get_pixel(x0 + dx, sy));
        }
    }
    out
}

/// Streaming, low-memory Deep Zoom Image (DZI) pyramid exporter directly from a directory
/// of `q_<qx>_<qy>.png` quadrants.
///
/// For large maps (e.g., 30,720 x 25,600 = 786 MP), streams 3 quadrant rows at a time
/// to emit `max_level` and `max_level - 1`, while building a 1/4-resolution canvas in memory
/// for levels `max_level - 2` down to `0`. Peak RAM stays under ~450 MB.
pub fn export_dzi_from_quadrants_dir(
    quads_dir: &Path,
    quadrant_px: u32,
    quadrant_meters: f64,
    out_dir: &Path,
    opts: &DziOptions,
    override_bounds: Option<GridBounds>,
) -> Result<(DziExportStats, GridBounds)> {
    let (map, inferred) = scan_quadrants_dir(quads_dir, quadrant_px, quadrant_meters)?;
    let bounds = override_bounds.unwrap_or(inferred);
    let width = bounds.width_px();
    let height = bounds.height_px();
    let rows = bounds.rows();

    // Fall back to simple in-memory stitch for non-standard tile geometry or tiny maps
    if quadrant_px != 512 || opts.tile_size != 256 || opts.overlap > 16 || rows < 2 {
        let (img, b) = stitch_quadrants_dir(quads_dir, quadrant_px, quadrant_meters)?;
        let stats = export_dzi_pyramid(&img, out_dir, opts)?;
        return Ok((stats, override_bounds.unwrap_or(b)));
    }

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create DZI output dir {}", out_dir.display()))?;
    let files_dir = out_dir.join(format!("{}_files", opts.name));
    if files_dir.exists() {
        fs::remove_dir_all(&files_dir)
            .with_context(|| format!("failed to clean existing {}", files_dir.display()))?;
    }
    fs::create_dir_all(&files_dir)
        .with_context(|| format!("failed to create {}", files_dir.display()))?;

    let max_level = dzi_max_level(width, height);
    let half_w = width / 2;
    let half_h = height / 2;
    let quarter_w = width / 4;
    let quarter_h = height / 4;

    let dir_max = files_dir.join(max_level.to_string());
    let dir_half = files_dir.join((max_level - 1).to_string());
    fs::create_dir_all(&dir_max)?;
    fs::create_dir_all(&dir_half)?;

    let tile_size = opts.tile_size;
    let overlap = opts.overlap;
    let cols_max = width.div_ceil(tile_size);
    let cols_half = half_w.div_ceil(tile_size);

    let mut quarter_img = RgbaImage::from_pixel(quarter_w, quarter_h, Rgba([18, 22, 30, 255]));
    let mut total_tiles = 0usize;

    // Prime sliding window with row 0
    let mut prev_full: Option<RgbaImage> = None;
    let mut curr_full = load_quadrant_row(&map, bounds, 0)?;
    let mut prev_half: Option<RgbaImage> = None;
    let mut curr_half = imageops::resize(&curr_full, half_w, 256, imageops::FilterType::Triangle);

    for r in 0..rows {
        let (next_full, next_half) = if r + 1 < rows {
            let nf = load_quadrant_row(&map, bounds, r + 1)?;
            let nh = imageops::resize(&nf, half_w, 256, imageops::FilterType::Triangle);
            (Some(nf), Some(nh))
        } else {
            (None, None)
        };

        // 1. Emit 2 DZI tile rows at max_level (tile rows 2*r and 2*r + 1)
        let max_tile_coords: Vec<(u32, u32)> = [2 * r, 2 * r + 1]
            .into_iter()
            .flat_map(|tr| (0..cols_max).map(move |tc| (tc, tr)))
            .collect();
        max_tile_coords.par_iter().try_for_each(|&(col, row)| -> Result<()> {
            let x0 = if col == 0 { 0 } else { (col * tile_size).saturating_sub(overlap) };
            let y0 = if row == 0 { 0 } else { (row * tile_size).saturating_sub(overlap) };
            let x1 = ((col + 1) * tile_size + overlap).min(width);
            let y1 = ((row + 1) * tile_size + overlap).min(height);
            let tile = crop_from_strips(
                prev_full.as_ref(),
                &curr_full,
                next_full.as_ref(),
                r,
                512,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
            );
            let tile_path = dir_max.join(format!("{col}_{row}.png"));
            tile.save(&tile_path)
                .with_context(|| format!("failed to save DZI tile {}", tile_path.display()))?;
            Ok(())
        })?;
        total_tiles += max_tile_coords.len();

        // 2. Emit 1 DZI tile row at max_level - 1 (tile row r)
        (0..cols_half).into_par_iter().try_for_each(|col| -> Result<()> {
            let row = r;
            let x0 = if col == 0 { 0 } else { (col * tile_size).saturating_sub(overlap) };
            let y0 = if row == 0 { 0 } else { (row * tile_size).saturating_sub(overlap) };
            let x1 = ((col + 1) * tile_size + overlap).min(half_w);
            let y1 = ((row + 1) * tile_size + overlap).min(half_h);
            let tile = crop_from_strips(
                prev_half.as_ref(),
                &curr_half,
                next_half.as_ref(),
                r,
                256,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
            );
            let tile_path = dir_half.join(format!("{col}_{row}.png"));
            tile.save(&tile_path)
                .with_context(|| format!("failed to save DZI tile {}", tile_path.display()))?;
            Ok(())
        })?;
        total_tiles += cols_half as usize;

        // 3. Downsample row to 1/4 res and paste into quarter_img
        let q_strip = imageops::resize(&curr_half, quarter_w, 128, imageops::FilterType::Triangle);
        imageops::replace(&mut quarter_img, &q_strip, 0, (r * 128) as i64);

        // Slide window forward without cloning
        if let (Some(nf), Some(nh)) = (next_full, next_half) {
            prev_full = Some(curr_full);
            prev_half = Some(curr_half);
            curr_full = nf;
            curr_half = nh;
        } else {
            break;
        }
    }

    // 4. Emit remaining levels (max_level - 2) down to 0 from quarter_img
    let mut current = quarter_img;
    for level in (0..=(max_level - 2)).rev() {
        let (lw, lh) = dzi_level_size(width, height, level, max_level);
        if current.dimensions() != (lw, lh) {
            current = imageops::resize(&current, lw, lh, imageops::FilterType::Triangle);
        }
        let level_dir = files_dir.join(level.to_string());
        fs::create_dir_all(&level_dir)?;
        let cols = lw.div_ceil(tile_size);
        let rows_l = lh.div_ceil(tile_size);
        let coords: Vec<(u32, u32)> = (0..rows_l)
            .flat_map(|r| (0..cols).map(move |c| (c, r)))
            .collect();
        let level_img = &current;
        coords.par_iter().try_for_each(|&(col, row)| -> Result<()> {
            let x0 = if col == 0 { 0 } else { (col * tile_size).saturating_sub(overlap) };
            let y0 = if row == 0 { 0 } else { (row * tile_size).saturating_sub(overlap) };
            let x1 = ((col + 1) * tile_size + overlap).min(lw);
            let y1 = ((row + 1) * tile_size + overlap).min(lh);
            let tile = imageops::crop_imm(level_img, x0, y0, x1 - x0, y1 - y0).to_image();
            let tile_path = level_dir.join(format!("{col}_{row}.png"));
            tile.save(&tile_path)
                .with_context(|| format!("failed to save DZI tile {}", tile_path.display()))?;
            Ok(())
        })?;
        total_tiles += coords.len();
    }

    let dzi_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <Image xmlns=\"http://schemas.microsoft.com/deepzoom/2008\" Format=\"png\" Overlap=\"{}\" TileSize=\"{}\">\n\
           <Size Height=\"{}\" Width=\"{}\"/>\n\
         </Image>\n",
        opts.overlap, opts.tile_size, height, width
    );
    let dzi_path = out_dir.join(format!("{}.dzi", opts.name));
    fs::write(&dzi_path, dzi_xml)
        .with_context(|| format!("failed to write DZI descriptor {}", dzi_path.display()))?;

    Ok((
        DziExportStats {
            width,
            height,
            max_level,
            levels: max_level + 1,
            tiles_written: total_tiles,
            dzi_path,
            files_dir,
        },
        bounds,
    ))
}

/// Build `MapMeta` projecting all configured Munich landmarks onto the exported map canvas.
pub fn build_map_meta(
    cfg: &MunichConfig,
    title: impl Into<String>,
    width: u32,
    height: u32,
    bounds: GridBounds,
    dzi_rel: String,
    compare_dzi_rel: Option<String>,
    opts: &DziOptions,
) -> MapMeta {
    let proj = cfg.projection();
    let m = bounds.quadrant_meters;
    let min_u = (bounds.min_qx as f64 - 0.5) * m;
    let max_v = -(bounds.min_qy as f64 - 0.5) * m;
    let px_per_m = (bounds.quadrant_px as f64) / m;

    let landmarks = cfg
        .landmarks
        .iter()
        .map(|lm| {
            let pt = UtmPoint {
                easting: lm.easting,
                northing: lm.northing,
                elevation: cfg.map.origin_elevation,
            };
            let q = proj.utm_to_quadrant(pt);
            let (u, v, _) = proj.project_utm(pt);
            let pixel_x = (u - min_u) * px_per_m;
            let pixel_y = (max_v - v) * px_per_m;
            let in_bounds = pixel_x >= 0.0
                && pixel_x <= width as f64
                && pixel_y >= 0.0
                && pixel_y <= height as f64;
            ViewerLandmark {
                id: lm.id.clone(),
                name: lm.name.clone(),
                anchor: lm.anchor,
                easting: lm.easting,
                northing: lm.northing,
                qx: q.qx,
                qy: q.qy,
                pixel_x: (pixel_x * 100.0).round() / 100.0,
                pixel_y: (pixel_y * 100.0).round() / 100.0,
                osd_x: pixel_x / (width as f64),
                osd_y: pixel_y / (width as f64),
                in_bounds,
            }
        })
        .collect();

    MapMeta {
        title: title.into(),
        width,
        height,
        tile_size: opts.tile_size,
        overlap: opts.overlap,
        format: "png".to_string(),
        dzi: dzi_rel,
        compare_dzi: compare_dzi_rel,
        origin_easting: cfg.map.origin_easting,
        origin_northing: cfg.map.origin_northing,
        azimuth_deg: cfg.camera.azimuth_deg,
        elevation_deg: cfg.camera.elevation_deg,
        bounds,
        landmarks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dzi_level_math_matches_spec() {
        assert_eq!(dzi_max_level(2048, 2048), 11);
        assert_eq!(dzi_level_size(2048, 2048, 11, 11), (2048, 2048));
        assert_eq!(dzi_level_size(2048, 2048, 10, 11), (1024, 1024));
        assert_eq!(dzi_level_size(2048, 2048, 0, 11), (1, 1));

        // Non-square & non-power-of-two dimensions
        assert_eq!(dzi_max_level(600, 300), 10);
        assert_eq!(dzi_level_size(600, 300, 9, 10), (300, 150));
        assert_eq!(dzi_level_size(600, 300, 0, 10), (1, 1));
    }

    #[test]
    fn export_dzi_writes_valid_pyramid_and_overlaps() {
        let tmp = std::env::temp_dir().join(format!(
            "munich_pixel_dzi_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let img = RgbaImage::from_fn(300, 200, |x, y| {
            Rgba([(x % 256) as u8, (y % 256) as u8, 128, 255])
        });
        let opts = DziOptions {
            name: "testmap".to_string(),
            tile_size: 256,
            overlap: 1,
        };
        let stats = export_dzi_pyramid(&img, &tmp, &opts).unwrap();
        assert_eq!(stats.max_level, 9);
        assert_eq!(stats.levels, 10);
        assert!(stats.dzi_path.exists());

        // At max level (300x200), cols=2, rows=1.
        // Tile (0,0) covers x=[0..257), y=[0..200) -> 257x200
        // Tile (1,0) covers x=[255..300), y=[0..200) -> 45x200
        let t0 = image::open(stats.files_dir.join("9/0_0.png")).unwrap();
        let t1 = image::open(stats.files_dir.join("9/1_0.png")).unwrap();
        assert_eq!(t0.width(), 257);
        assert_eq!(t0.height(), 200);
        assert_eq!(t1.width(), 45);
        assert_eq!(t1.height(), 200);

        let xml = fs::read_to_string(&stats.dzi_path).unwrap();
        assert!(xml.contains("Width=\"300\""));
        assert!(xml.contains("Height=\"200\""));
        assert!(xml.contains("TileSize=\"256\""));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn streaming_dzi_matches_full_pyramid() {
        let tmp = std::env::temp_dir().join(format!(
            "munich_pixel_dzi_stream_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let qdir = tmp.join("quads");
        let out_stream = tmp.join("stream");
        let out_full = tmp.join("full");
        fs::create_dir_all(&qdir).unwrap();

        // Create a 2x2 grid of 512x512 quadrants (1024x1024 total)
        for qy in 0..2 {
            for qx in 0..2 {
                let qimg = RgbaImage::from_fn(512, 512, |x, y| {
                    let gx = qx as u32 * 512 + x;
                    let gy = qy as u32 * 512 + y;
                    Rgba([(gx % 251) as u8, (gy % 241) as u8, ((gx + gy) % 199) as u8, 255])
                });
                qimg.save(qdir.join(format!("q_{qx}_{qy}.png"))).unwrap();
            }
        }

        let opts = DziOptions {
            name: "test".to_string(),
            tile_size: 256,
            overlap: 1,
        };
        let (s_stats, s_bounds) =
            export_dzi_from_quadrants_dir(&qdir, 512, 160.0, &out_stream, &opts, None).unwrap();
        let (full_img, f_bounds) = stitch_quadrants_dir(&qdir, 512, 160.0).unwrap();
        let f_stats = export_dzi_pyramid(&full_img, &out_full, &opts).unwrap();

        assert_eq!(s_bounds, f_bounds);
        assert_eq!(s_stats.width, f_stats.width);
        assert_eq!(s_stats.height, f_stats.height);
        assert_eq!(s_stats.max_level, f_stats.max_level);
        assert_eq!(s_stats.tiles_written, f_stats.tiles_written);

        // Bit-exact check on all max_level tiles (including 1px overlaps across quadrant boundaries!)
        for row in 0..4 {
            for col in 0..4 {
                let p1 = s_stats.files_dir.join(format!("{}/{}_{}.png", s_stats.max_level, col, row));
                let p2 = f_stats.files_dir.join(format!("{}/{}_{}.png", f_stats.max_level, col, row));
                let i1 = image::open(&p1).unwrap().to_rgba8();
                let i2 = image::open(&p2).unwrap().to_rgba8();
                assert_eq!(i1.dimensions(), i2.dimensions());
                assert_eq!(i1.as_raw(), i2.as_raw(), "mismatch at tile ({col},{row})");
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
