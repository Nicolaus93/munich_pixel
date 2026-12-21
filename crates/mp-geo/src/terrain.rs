use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use anyhow::{Context, Result};
use mp_core::{UtmBounds, Vec3};
use serde::{Deserialize, Serialize};

use crate::cache::{MeshVertex, SurfaceKind};

/// Global regular ground heightfield grid (origin-relative heights in meters).
///
/// Built initially from CityGML `GroundSurface` samples (smoothed across streets/parks/Isar),
/// and designed to accept real Bavaria LDBV DGM1 terrain grids directly in the same format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainGrid {
    pub origin_easting: f64,
    pub origin_northing: f64,
    pub origin_elevation: f64,
    pub min_e: f64,
    pub min_n: f64,
    pub cell_size_m: f64,
    pub cols: usize,
    pub rows: usize,
    /// Origin-relative ground elevation at each grid vertex `(row * cols + col)`.
    pub heights_rel: Vec<f32>,
}

impl TerrainGrid {
    /// Build a smooth, globally aligned terrain grid from `(easting, northing, abs_z)` ground samples.
    pub fn from_ground_samples(
        samples: &[(f64, f64, f64)],
        origin_e: f64,
        origin_n: f64,
        origin_z: f64,
        bounds_e: [f64; 2],
        bounds_n: [f64; 2],
        cell_size_m: f64,
    ) -> Self {
        let pad_m = 200.0;
        let min_e = ((bounds_e[0] - pad_m) / cell_size_m).floor() * cell_size_m;
        let max_e = ((bounds_e[1] + pad_m) / cell_size_m).ceil() * cell_size_m;
        let min_n = ((bounds_n[0] - pad_m) / cell_size_m).floor() * cell_size_m;
        let max_n = ((bounds_n[1] + pad_m) / cell_size_m).ceil() * cell_size_m;

        let cols = (((max_e - min_e) / cell_size_m).round() as usize).max(2) + 1;
        let rows = (((max_n - min_n) / cell_size_m).round() as usize).max(2) + 1;
        let n_cells = cols * rows;

        let mut sums = vec![0.0f64; n_cells];
        let mut counts = vec![0u32; n_cells];
        let mut mins = vec![f64::INFINITY; n_cells];

        for &(e, n, z) in samples {
            let c = ((e - min_e) / cell_size_m).round() as isize;
            let r = ((n - min_n) / cell_size_m).round() as isize;
            if c >= 0 && (c as usize) < cols && r >= 0 && (r as usize) < rows {
                let idx = (r as usize) * cols + (c as usize);
                let rel_z = z - origin_z;
                sums[idx] += rel_z;
                counts[idx] += 1;
                if rel_z < mins[idx] {
                    mins[idx] = rel_z;
                }
            }
        }

        let mut known = vec![false; n_cells];
        let mut heights = vec![0.0f64; n_cells];
        let mut global_sum = 0.0;
        let mut global_cnt = 0usize;

        for i in 0..n_cells {
            if counts[i] > 0 {
                // Blend mean and min slightly downward so building bases always root cleanly into ground.
                let mean = sums[i] / (counts[i] as f64);
                let h = 0.65 * mins[i] + 0.35 * mean;
                heights[i] = h;
                known[i] = true;
                global_sum += h;
                global_cnt += 1;
            }
        }

        let fallback = if global_cnt > 0 {
            global_sum / (global_cnt as f64)
        } else {
            0.0
        };
        for i in 0..n_cells {
            if !known[i] {
                heights[i] = fallback;
            }
        }

        // Harmonic relaxation: fill unknown cells (streets, parks, Isar, padding) smoothly from known samples.
        let mut next = heights.clone();
        for _ in 0..80 {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    if known[idx] {
                        next[idx] = heights[idx];
                        continue;
                    }
                    let mut acc = 0.0;
                    let mut w = 0.0;
                    if c > 0 {
                        acc += heights[idx - 1];
                        w += 1.0;
                    }
                    if c + 1 < cols {
                        acc += heights[idx + 1];
                        w += 1.0;
                    }
                    if r > 0 {
                        acc += heights[idx - cols];
                        w += 1.0;
                    }
                    if r + 1 < rows {
                        acc += heights[idx + cols];
                        w += 1.0;
                    }
                    next[idx] = if w > 0.0 { acc / w } else { heights[idx] };
                }
            }
            std::mem::swap(&mut heights, &mut next);
        }

        // Gentle 2-pass smoothing everywhere + slight downward bias (-0.18m) to prevent z-fighting with footprints.
        for _ in 0..2 {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let mut acc = heights[idx] * 4.0;
                    let mut w = 4.0;
                    if c > 0 {
                        acc += heights[idx - 1];
                        w += 1.0;
                    }
                    if c + 1 < cols {
                        acc += heights[idx + 1];
                        w += 1.0;
                    }
                    if r > 0 {
                        acc += heights[idx - cols];
                        w += 1.0;
                    }
                    if r + 1 < rows {
                        acc += heights[idx + cols];
                        w += 1.0;
                    }
                    next[idx] = acc / w;
                }
            }
            std::mem::swap(&mut heights, &mut next);
        }

        let heights_rel = heights.into_iter().map(|h| (h - 0.18) as f32).collect();

        Self {
            origin_easting: origin_e,
            origin_northing: origin_n,
            origin_elevation: origin_z,
            min_e,
            min_n,
            cell_size_m,
            cols,
            rows,
            heights_rel,
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = File::create(path)
            .with_context(|| format!("failed to create terrain file {}", path.display()))?;
        let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), 3)?;
        bincode::serialize_into(&mut enc, self)?;
        enc.finish()?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open terrain file {}", path.display()))?;
        let dec = zstd::stream::Decoder::new(BufReader::new(file))?;
        let grid: Self = bincode::deserialize_from(dec)?;
        Ok(grid)
    }

    fn height_at(&self, c: usize, r: usize) -> f32 {
        self.heights_rel[r * self.cols + c]
    }

    /// Bilinearly sample origin-relative ground elevation at origin-relative `(rel_x, rel_y)` meters.
    pub fn sample_rel_height(&self, rel_x: f64, rel_y: f64) -> f32 {
        if self.cols == 0 || self.rows == 0 {
            return 0.0;
        }
        let abs_e = self.origin_easting + rel_x;
        let abs_n = self.origin_northing + rel_y;
        let fx = ((abs_e - self.min_e) / self.cell_size_m).clamp(0.0, (self.cols - 1) as f64);
        let fy = ((abs_n - self.min_n) / self.cell_size_m).clamp(0.0, (self.rows - 1) as f64);
        let c0 = (fx.floor() as usize).min(self.cols - 1);
        let r0 = (fy.floor() as usize).min(self.rows - 1);
        let c1 = (c0 + 1).min(self.cols - 1);
        let r1 = (r0 + 1).min(self.rows - 1);
        let tx = (fx - c0 as f64) as f32;
        let ty = (fy - r0 as f64) as f32;

        let h00 = self.height_at(c0, r0);
        let h10 = self.height_at(c1, r0);
        let h01 = self.height_at(c0, r1);
        let h11 = self.height_at(c1, r1);

        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * ty
    }

    fn normal_at(&self, c: usize, r: usize) -> [f32; 3] {
        let cl = c.saturating_sub(1);
        let cr = (c + 1).min(self.cols - 1);
        let rb = r.saturating_sub(1);
        let rt = (r + 1).min(self.rows - 1);

        let dx = ((cr - cl) as f64) * self.cell_size_m;
        let dy = ((rt - rb) as f64) * self.cell_size_m;
        let dz_x = (self.height_at(cr, r) - self.height_at(cl, r)) as f64;
        let dz_y = (self.height_at(c, rt) - self.height_at(c, rb)) as f64;

        let tx = Vec3::new(dx.max(1e-3), 0.0, dz_x);
        let ty = Vec3::new(0.0, dy.max(1e-3), dz_y);
        let n = tx.cross(ty).normalize();
        [n.x as f32, n.y as f32, n.z as f32]
    }

    /// Emit deterministic global-grid triangles for all terrain cells intersecting `bounds`.
    pub fn build_mesh_for_utm_bounds(&self, bounds: UtmBounds) -> (Vec<MeshVertex>, Vec<u32>) {
        if self.cols < 2 || self.rows < 2 {
            return (Vec::new(), Vec::new());
        }
        let c0 = (((bounds.min_e - self.min_e) / self.cell_size_m).floor() as isize - 1)
            .clamp(0, (self.cols - 2) as isize) as usize;
        let c1 = (((bounds.max_e - self.min_e) / self.cell_size_m).ceil() as isize + 1)
            .clamp(1, (self.cols - 1) as isize) as usize;
        let r0 = (((bounds.min_n - self.min_n) / self.cell_size_m).floor() as isize - 1)
            .clamp(0, (self.rows - 2) as isize) as usize;
        let r1 = (((bounds.max_n - self.min_n) / self.cell_size_m).ceil() as isize + 1)
            .clamp(1, (self.rows - 1) as isize) as usize;

        if c0 >= c1 || r0 >= r1 {
            return (Vec::new(), Vec::new());
        }

        let sub_cols = c1 - c0 + 1;
        let sub_rows = r1 - r0 + 1;
        let mut vertices = Vec::with_capacity(sub_cols * sub_rows);
        let mut indices = Vec::with_capacity((sub_cols - 1) * (sub_rows - 1) * 6);

        for r in r0..=r1 {
            let y = (self.min_n + (r as f64) * self.cell_size_m - self.origin_northing) as f32;
            for c in c0..=c1 {
                let x = (self.min_e + (c as f64) * self.cell_size_m - self.origin_easting) as f32;
                let z = self.height_at(c, r);
                vertices.push(MeshVertex {
                    pos: [x, y, z],
                    normal: self.normal_at(c, r),
                    surface_kind: SurfaceKind::Ground as u8,
                    building_category: 0,
                    roof_type: 0,
                    building_hash: 0,
                });
            }
        }

        for r in 0..(sub_rows - 1) {
            for c in 0..(sub_cols - 1) {
                let i00 = (r * sub_cols + c) as u32;
                let i10 = i00 + 1;
                let i01 = ((r + 1) * sub_cols + c) as u32;
                let i11 = i01 + 1;
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }

        (vertices, indices)
    }
}
