//! Deterministic procedural facade metrics, 3D balconies, and French balcony doors for Munich.
//!
//! Operates directly on cached LoD2 building chunks at render time (zero cache rebuild needed,
//! 100% bit-identical across tile boundaries because every building belongs to one unique chunk
//! and all randomness derives strictly from `building_hash` and building-local coordinates).

use std::collections::HashMap;

use mp_geo::ChunkData;

use crate::GpuVertex;

pub const SURFACE_BALCONY_SLAB: u32 = 6;
pub const SURFACE_BALCONY_RAIL: u32 = 7;
pub const SURFACE_BALCONY_DOOR: u32 = 8;

/// Shared deterministic hash matching `hash_u32_to_f32` in `shaders.wgsl`.
#[inline]
pub fn hash_u32_to_f32(mut x: u32) -> f32 {
    x = ((x >> 16) ^ x).wrapping_mul(0x45d9_f3b);
    x = ((x >> 16) ^ x).wrapping_mul(0x45d9_f3b);
    x = (x >> 16) ^ x;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

/// Shared architectural facade archetype selector (MUST match `select_archetype` in `shaders.wgsl`).
///
/// - `0`: Classic Munich Gründerzeit (`Kreuzstockfenster`, white cross-mullions, pediments)
/// - `1`: Altstadt / Biedermeier shuttered townhouse (white casements + Bavarian colored shutters)
/// - `2`: Twin paired `Doppelfenster` (closely paired tall windows + wide calm stucco piers)
/// - `3`: Postwar / Mid-Century horizontal 3-pane landscape windows
/// - `4`: Modern commercial / office continuous ribbon glass + aluminium mullions
/// - `5`: Grand Neoclassical Palais / Civic (arched ground arcade + arched Piano Nobile + Mezzanin)
/// - `6`: Quiet minimalist plaster + sparse windows + occasional vertical stairwell (`Treppenhaus`)
/// - `7`: Church / Sacred tall arched lancet windows
#[inline]
pub fn select_archetype(category: u32, roof_type: u32, b_hash: u32) -> u32 {
    if category == 4 {
        return 7;
    }
    let h = hash_u32_to_f32(b_hash ^ 0x9988_7766);
    if category == 6 || (category == 3 && h < 0.72) {
        return 5;
    }
    if category == 5 || (category == 2 && roof_type == 1000) {
        return if h < 0.65 { 4 } else { 3 };
    }
    if roof_type == 1000 {
        if h < 0.48 {
            return 3;
        } else if h < 0.78 {
            return 4;
        } else {
            return 6;
        }
    }
    if roof_type == 3400 {
        if h < 0.45 {
            return 5;
        } else if h < 0.80 {
            return 0;
        } else {
            return 2;
        }
    }
    // Pitched-roof Munich residential / Altstadt / mixed buildings
    if h < 0.28 {
        0
    } else if h < 0.50 {
        1
    } else if h < 0.68 {
        2
    } else if h < 0.83 {
        3
    } else if h < 0.93 {
        5
    } else {
        6
    }
}

/// Shared grounded floor heights (MUST match `floor_params` in `shaders.wgsl`).
/// Returns `(ground_h, floor_h)` in meters above `building.min_z`.
#[inline]
pub fn floor_params(b_hash: u32, eave_h: f32) -> (f32, f32) {
    let fh1 = hash_u32_to_f32(b_hash ^ 0x1357_9bdf);
    let fh2 = hash_u32_to_f32(b_hash ^ 0x2468_ace0);
    let floor_h = 3.6 + fh1 * 0.55; // 3.6m .. 4.15m per upper storey
    let ground_h = if eave_h >= 7.5 {
        4.1 + fh2 * 0.55 // 4.1m .. 4.65m distinct ground floor
    } else {
        0.0
    };
    (ground_h, floor_h)
}

/// Shared symmetric horizontal bay layout along a wall panel of width `panel_w`
/// (MUST match `bay_layout` in `shaders.wgsl`).
/// Returns `(n_bays, eff_bay_w, u_start)`.
#[inline]
pub fn bay_layout(archetype: u32, b_hash: u32, panel_w: f32) -> (u32, f32, f32) {
    let fh3 = hash_u32_to_f32(b_hash ^ 0x55aa_33cc);
    let (target_bay, margin) = match archetype {
        0 => (4.0 + fh3 * 0.7, 0.95), // Gründerzeit Kreuzstock
        1 => (4.4 + fh3 * 0.8, 0.95), // Shuttered Altstadt
        2 => (6.0 + fh3 * 1.2, 1.15), // Twin paired Doppelfenster
        3 => (5.4 + fh3 * 1.0, 1.05), // Horizontal 3-pane postwar
        4 => (4.5 + fh3 * 0.8, 0.70), // Ribbon glass (continuous)
        5 => (4.4 + fh3 * 0.8, 1.05), // Neoclassical arched palais
        6 => (5.8 + fh3 * 1.3, 1.20), // Quiet minimalist stucco
        _ => (5.5 + fh3 * 1.4, 1.20), // Church lancets
    };
    let usable = panel_w - 2.0 * margin;
    if usable < 1.2 {
        return (0, target_bay, panel_w * 0.5);
    }
    let n_bays = ((usable / target_bay).round() as i32).max(1) as u32;
    let eff_bay = usable / (n_bays as f32);
    (n_bays, eff_bay, margin)
}

#[inline]
fn quantize_angle_bin(cnx: f32, cny: f32) -> i32 {
    let ang = cny.atan2(cnx); // [0, pi]
    (ang * (180.0 / std::f32::consts::PI)).round() as i32
}

struct WallPanelAccum {
    /// Fixed canonicalized horizontal normal (direction invariant; sign resolved later).
    cn: [f32; 2],
    /// Local plane distance along `cn` relative to `BuildingInfo::ref_xy`.
    local_d_sum: f32,
    local_d_count: f32,
    /// Horizontal span along `tang = [-cn[1], cn[0]]` relative to `BuildingInfo::ref_xy`.
    u_min: f32,
    u_max: f32,
    z_min: f32,
    z_max: f32,
    z_eave: f32,
    bin_max_z: [f32; 4],
    samples: Vec<[f32; 2]>,
}

struct WallSeg2D {
    a: [f32; 2],
    b: [f32; 2],
}

struct BuildingInfo {
    hash: u32,
    category: u8,
    roof_type: u16,
    /// First vertex XY of this building; keeps all panel coordinates < ~60m for exact precision.
    ref_xy: [f32; 2],
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
    panels: HashMap<(i32, i32), WallPanelAccum>,
    wall_segs: Vec<WallSeg2D>,
}

impl BuildingInfo {
    fn new(hash: u32, category: u8, roof_type: u16, ref_xy: [f32; 2]) -> Self {
        Self {
            hash,
            category,
            roof_type,
            ref_xy,
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            min_z: f32::INFINITY,
            max_z: f32::NEG_INFINITY,
            panels: HashMap::new(),
            wall_segs: Vec::new(),
        }
    }

    fn contains_xy_point(&self, px: f32, py: f32) -> bool {
        if px < self.min_x || px > self.max_x || py < self.min_y || py > self.max_y {
            return false;
        }
        let mut inside = false;
        for seg in &self.wall_segs {
            let (x1, y1) = (seg.a[0], seg.a[1]);
            let (x2, y2) = (seg.b[0], seg.b[1]);
            if (y1 > py) != (y2 > py) {
                let x_hit = x1 + (py - y1) * (x2 - x1) / (y2 - y1);
                if px < x_hit {
                    inside = !inside;
                }
            }
        }
        inside
    }
}

/// Emit all building geometry from `chunks` enriched with per-panel local facade UV metrics
/// (`[u_along_wall, panel_width, z_above_ground, eave_above_ground]`), followed by deterministic
/// 3D balconies (NO flowers) and flush 3D French balcony doors on a subset of residential facades.
pub fn append_buildings_and_facades(
    chunks: &[ChunkData],
    vertices: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
) {
    let mut buildings: HashMap<u32, BuildingInfo> = HashMap::new();

    // Pass 1: Collect per-building bounds and coplanar wall panels.
    for chunk in chunks {
        for tri in chunk.indices.chunks_exact(3) {
            let v0 = &chunk.vertices[tri[0] as usize];
            if v0.surface_kind == 0 {
                continue;
            }
            let v1 = &chunk.vertices[tri[1] as usize];
            let v2 = &chunk.vertices[tri[2] as usize];
            let pts = [v0.pos, v1.pos, v2.pos];

            let b = buildings.entry(v0.building_hash).or_insert_with(|| {
                BuildingInfo::new(
                    v0.building_hash,
                    v0.building_category,
                    v0.roof_type,
                    [v0.pos[0], v0.pos[1]],
                )
            });

            for p in &pts {
                b.min_x = b.min_x.min(p[0]);
                b.max_x = b.max_x.max(p[0]);
                b.min_y = b.min_y.min(p[1]);
                b.max_y = b.max_y.max(p[1]);
                b.min_z = b.min_z.min(p[2]);
                b.max_z = b.max_z.max(p[2]);
            }

            if v0.surface_kind != 1 || v0.normal[2].abs() > 0.18 {
                continue;
            }
            let nlen = (v0.normal[0] * v0.normal[0] + v0.normal[1] * v0.normal[1]).sqrt();
            if nlen < 1e-4 {
                continue;
            }
            let nx = v0.normal[0] / nlen;
            let ny = v0.normal[1] / nlen;
            let (cnx, cny) = if ny > 0.001 || (ny.abs() <= 0.001 && nx >= 0.0) {
                (nx, ny)
            } else {
                (-nx, -ny)
            };

            let mut local_d = 0.0f32;
            for p in &pts {
                local_d += (p[0] - b.ref_xy[0]) * cnx + (p[1] - b.ref_xy[1]) * cny;
            }
            local_d /= 3.0;

            let ang_bin = quantize_angle_bin(cnx, cny);
            let d_bin = (local_d * 4.0).round() as i32; // 0.25m local quantization

            let panel = b
                .panels
                .entry((ang_bin, d_bin))
                .or_insert_with(|| WallPanelAccum {
                    cn: [cnx, cny],
                    local_d_sum: 0.0,
                    local_d_count: 0.0,
                    u_min: f32::INFINITY,
                    u_max: f32::NEG_INFINITY,
                    z_min: f32::INFINITY,
                    z_max: f32::NEG_INFINITY,
                    z_eave: f32::NEG_INFINITY,
                    bin_max_z: [f32::NEG_INFINITY; 4],
                    samples: Vec::new(),
                });

            let pcn = panel.cn;
            let tang = [-pcn[1], pcn[0]];
            let mut panel_d_tri = 0.0f32;
            for p in &pts {
                let dx = p[0] - b.ref_xy[0];
                let dy = p[1] - b.ref_xy[1];
                panel_d_tri += dx * pcn[0] + dy * pcn[1];
                let u_ref = dx * tang[0] + dy * tang[1];
                panel.u_min = panel.u_min.min(u_ref);
                panel.u_max = panel.u_max.max(u_ref);
                panel.z_min = panel.z_min.min(p[2]);
                panel.z_max = panel.z_max.max(p[2]);
                panel.samples.push([u_ref, p[2]]);
            }
            panel.local_d_sum += panel_d_tri / 3.0;
            panel.local_d_count += 1.0;
        }
    }

    // Finalize 2D wall footprint segments and true panel eave heights (distinguishes flat eaves vs gables!).
    for b in buildings.values_mut() {
        let ref_xy = b.ref_xy;
        for panel in b.panels.values_mut() {
            if panel.local_d_count <= 0.0 {
                continue;
            }
            let local_d = panel.local_d_sum / panel.local_d_count;
            let w = panel.u_max - panel.u_min;
            if w < 0.25 {
                panel.z_eave = panel.z_max;
                continue;
            }
            let tang = [-panel.cn[1], panel.cn[0]];
            let p_a = [
                ref_xy[0] + panel.cn[0] * local_d + tang[0] * panel.u_min,
                ref_xy[1] + panel.cn[1] * local_d + tang[1] * panel.u_min,
            ];
            let p_b = [
                ref_xy[0] + panel.cn[0] * local_d + tang[0] * panel.u_max,
                ref_xy[1] + panel.cn[1] * local_d + tang[1] * panel.u_max,
            ];
            b.wall_segs.push(WallSeg2D { a: p_a, b: p_b });

            let mut left_edge_z = f32::NEG_INFINITY;
            let mut right_edge_z = f32::NEG_INFINITY;
            let edge_band = (w * 0.12).clamp(0.4, 1.2);
            for &[u_ref, z] in &panel.samples {
                let t = ((u_ref - panel.u_min) / w).clamp(0.0, 0.9999);
                let idx = (t * 4.0) as usize;
                panel.bin_max_z[idx] = panel.bin_max_z[idx].max(z);
                if (u_ref - panel.u_min) <= edge_band {
                    left_edge_z = left_edge_z.max(z);
                }
                if (panel.u_max - u_ref) <= edge_band {
                    right_edge_z = right_edge_z.max(z);
                }
            }

            let mut eave = f32::INFINITY;
            for &bz in &panel.bin_max_z {
                if bz.is_finite() {
                    eave = eave.min(bz);
                }
            }
            if left_edge_z.is_finite() && right_edge_z.is_finite() {
                let edge_min = left_edge_z.min(right_edge_z);
                // On a pitched gable wall, outer corners sit at the true eave height below the ridge
                if edge_min > panel.z_min + 2.5 {
                    eave = eave.min(edge_min);
                }
            }
            panel.z_eave = if eave.is_finite() { eave } else { panel.z_max };
        }
    }

    // Pass 2: Emit all non-ground building triangles with exact per-panel facade metrics.
    for chunk in chunks {
        for tri in chunk.indices.chunks_exact(3) {
            let v0 = &chunk.vertices[tri[0] as usize];
            if v0.surface_kind == 0 {
                continue;
            }
            let v1 = &chunk.vertices[tri[1] as usize];
            let v2 = &chunk.vertices[tri[2] as usize];
            let verts = [v0, v1, v2];

            let b_opt = buildings.get(&v0.building_hash);
            let mut panel_opt: Option<&WallPanelAccum> = None;

            if v0.surface_kind == 1
                && v0.normal[2].abs() <= 0.18
                && let Some(b) = b_opt
            {
                let nlen = (v0.normal[0] * v0.normal[0] + v0.normal[1] * v0.normal[1]).sqrt();
                if nlen >= 1e-4 {
                    let nx = v0.normal[0] / nlen;
                    let ny = v0.normal[1] / nlen;
                    let (cnx, cny) = if ny > 0.001 || (ny.abs() <= 0.001 && nx >= 0.0) {
                        (nx, ny)
                    } else {
                        (-nx, -ny)
                    };
                    let mut local_d = 0.0f32;
                    for v in &verts {
                        local_d += (v.pos[0] - b.ref_xy[0]) * cnx + (v.pos[1] - b.ref_xy[1]) * cny;
                    }
                    local_d /= 3.0;
                    let key = (quantize_angle_bin(cnx, cny), (local_d * 4.0).round() as i32);
                    panel_opt = b.panels.get(&key);
                }
            }

            let base = vertices.len() as u32;
            for v in &verts {
                let facade = if let (Some(b), Some(panel)) = (b_opt, panel_opt) {
                    let tang = [-panel.cn[1], panel.cn[0]];
                    let dx = v.pos[0] - b.ref_xy[0];
                    let dy = v.pos[1] - b.ref_xy[1];
                    let u_ref = dx * tang[0] + dy * tang[1];
                    let panel_w = (panel.u_max - panel.u_min).max(0.0);
                    let u_local = (u_ref - panel.u_min).clamp(0.0, panel_w);
                    let z_above = (v.pos[2] - b.min_z).max(0.0);
                    let eave_above = (panel.z_eave - b.min_z).max(0.0);
                    [u_local, panel_w, z_above, eave_above]
                } else if let Some(b) = b_opt {
                    [
                        0.0,
                        0.0,
                        (v.pos[2] - b.min_z).max(0.0),
                        (b.max_z - b.min_z).max(0.0),
                    ]
                } else {
                    [0.0; 4]
                };

                vertices.push(GpuVertex {
                    pos: v.pos,
                    normal: v.normal,
                    meta: [
                        v.surface_kind as u32,
                        v.building_category as u32,
                        v.roof_type as u32,
                        v.building_hash,
                    ],
                    facade,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }

    // Pass 3: Emit deterministic 3D balconies (NO flowers) + flush 3D French balcony doors
    // on a natural subset of residential/mixed buildings.
    let all_bldgs: Vec<&BuildingInfo> = buildings.values().collect();
    let is_point_blocked = |owner_hash: u32, px: f32, py: f32, pz: f32| -> bool {
        for other in &all_bldgs {
            if other.hash == owner_hash {
                continue;
            }
            if pz > other.max_z + 0.5 || pz < other.min_z - 1.5 {
                continue;
            }
            if px >= other.min_x - 0.35
                && px <= other.max_x + 0.35
                && py >= other.min_y - 0.35
                && py <= other.max_y + 0.35
                && other.contains_xy_point(px, py)
            {
                return true;
            }
        }
        false
    };

    for b in &all_bldgs {
        let total_h = b.max_z - b.min_z;
        if !(8.5..=26.5).contains(&total_h) {
            continue;
        }

        let arch = select_archetype(b.category as u32, b.roof_type as u32, b.hash);
        // Never put residential balconies on churches (7), modern ribbon-glass offices (4), or grand palaces (5)
        if matches!(arch, 4 | 5 | 7) {
            continue;
        }

        let sel_prob: f32 = match b.category {
            1 => 0.48, // Residential: ~48% of eligible residential houses get balconies
            0 => 0.38, // Generic residential/mixed: ~38%
            2 if b.roof_type != 1000 => 0.20, // Pitched-roof mixed Altstadt/Lehel buildings
            _ => 0.0,
        };
        if sel_prob <= 0.0 {
            continue;
        }
        if hash_u32_to_f32(b.hash ^ 0x6b3a_91d5) >= sel_prob {
            continue;
        }

        let style_roll = hash_u32_to_f32(b.hash ^ 0x3c6e_f372);
        let depth = 1.55 + hash_u32_to_f32(b.hash ^ 0x85eb_ca6b) * 0.30;
        let slab_thick = 0.30f32;
        let rail_h = 1.08f32;
        let rail_thick = 0.20f32;

        let mut sorted_keys: Vec<(i32, i32)> = b.panels.keys().copied().collect();
        sorted_keys.sort_unstable();

        for key in sorted_keys {
            let panel = &b.panels[&key];
            if panel.local_d_count <= 0.0 {
                continue;
            }
            let panel_w = panel.u_max - panel.u_min;
            if panel_w < 6.0 {
                continue;
            }
            let eave_h = panel.z_eave - b.min_z;
            if eave_h < 7.8 {
                continue;
            }

            let wall_seed = b
                .hash
                .wrapping_mul(0x9e37_79b1)
                ^ ((key.0 as u32).wrapping_mul(0x27d4_eb2d))
                ^ ((key.1 as u32).wrapping_mul(0x1656_67b1));
            if hash_u32_to_f32(wall_seed) > 0.80 {
                continue;
            }

            let local_d = panel.local_d_sum / panel.local_d_count;
            let tang = [-panel.cn[1], panel.cn[0]];
            let u_mid_ref = 0.5 * (panel.u_min + panel.u_max);
            let mid_x = b.ref_xy[0] + panel.cn[0] * local_d + tang[0] * u_mid_ref;
            let mid_y = b.ref_xy[1] + panel.cn[1] * local_d + tang[1] * u_mid_ref;

            let plus_inside =
                b.contains_xy_point(mid_x + panel.cn[0] * 0.45, mid_y + panel.cn[1] * 0.45);
            let minus_inside =
                b.contains_xy_point(mid_x - panel.cn[0] * 0.45, mid_y - panel.cn[1] * 0.45);
            let out_n = match (plus_inside, minus_inside) {
                (false, true) => panel.cn,
                (true, false) => [-panel.cn[0], -panel.cn[1]],
                _ => {
                    let cx = 0.5 * (b.min_x + b.max_x);
                    let cy = 0.5 * (b.min_y + b.max_y);
                    if (mid_x - cx) * panel.cn[0] + (mid_y - cy) * panel.cn[1] >= 0.0 {
                        panel.cn
                    } else {
                        [-panel.cn[0], -panel.cn[1]]
                    }
                }
            };

            let (n_bays, eff_bay_w, u_start) = bay_layout(arch, b.hash, panel_w);
            if n_bays == 0 {
                continue;
            }

            let balc_w: f32 = if style_roll < 0.55 {
                // Classic Munich individual stacked balconies (~3.0-3.8m wide)
                (3.0 + hash_u32_to_f32(wall_seed ^ 0x41c6_4e6d) * 0.8).min(panel_w - 2.0)
            } else if style_roll < 0.85 {
                // Wider apartment balcony (~4.2-5.4m wide)
                (4.2 + hash_u32_to_f32(wall_seed ^ 0x41c6_4e6d) * 1.2).min(panel_w - 2.2)
            } else {
                // Compact single-door balcony (~2.6-3.1m)
                (2.6 + hash_u32_to_f32(wall_seed ^ 0x41c6_4e6d) * 0.5).min(panel_w - 2.0)
            };
            if balc_w < 2.2 {
                continue;
            }

            let u_safe_min = 0.95 + balc_w * 0.5;
            let u_safe_max = panel_w - 0.95 - balc_w * 0.5;
            if u_safe_min > u_safe_max {
                continue;
            }

            // Snap balcony columns to the shader's exact symmetric bay centers!
            let mut u_local_centers: Vec<f32> = Vec::new();
            let min_col_gap = (balc_w + 1.8).max(eff_bay_w * 1.45);
            for k in 0..n_bays {
                let u_local = u_start + (k as f32 + 0.5) * eff_bay_w;
                if u_local < u_safe_min || u_local > u_safe_max {
                    continue;
                }
                if let Some(&last_u) = u_local_centers.last()
                    && (u_local - last_u) < min_col_gap
                {
                    continue;
                }
                let col_h = hash_u32_to_f32(wall_seed ^ k.wrapping_mul(0x85eb_ca6b));
                if col_h < 0.72 || u_local_centers.is_empty() {
                    u_local_centers.push(u_local);
                }
                if u_local_centers.len() >= 3 {
                    break;
                }
            }
            if u_local_centers.is_empty() {
                u_local_centers.push(0.5 * panel_w);
            }

            // Grounded upper floors matching `shaders.wgsl` (NEVER ground floor, never clipped by eave)
            let (ground_h, floor_h) = floor_params(b.hash, eave_h);
            let mut floors: Vec<f32> = Vec::new();
            let mut f = 0u32;
            loop {
                let z_above = ground_h + (f as f32) * floor_h;
                if z_above + 2.55 > eave_h - 0.25 {
                    break;
                }
                if z_above >= 3.5 {
                    floors.push(b.min_z + z_above);
                }
                f += 1;
                if f > 12 {
                    break;
                }
            }
            if floors.is_empty() {
                continue;
            }

            let top_only = style_roll > 0.80 && floors.len() >= 2;

            for (col_idx, &u_local) in u_local_centers.iter().enumerate() {
                let u_ref = panel.u_min + u_local;
                let center_x = b.ref_xy[0] + panel.cn[0] * local_d + tang[0] * u_ref;
                let center_y = b.ref_xy[1] + panel.cn[1] * local_d + tang[1] * u_ref;

                let test_z = floors[0] + 0.6;
                let mut blocked = false;
                for &du in &[-balc_w * 0.45, 0.0, balc_w * 0.45] {
                    let base_x = center_x + tang[0] * du;
                    let base_y = center_y + tang[1] * du;
                    for &dist in &[0.65f32, depth + 0.35] {
                        let tx = base_x + out_n[0] * dist;
                        let ty = base_y + out_n[1] * dist;
                        if b.contains_xy_point(tx, ty) || is_point_blocked(b.hash, tx, ty, test_z) {
                            blocked = true;
                            break;
                        }
                    }
                    if blocked {
                        break;
                    }
                }
                if blocked {
                    continue;
                }

                for (fi, &zf) in floors.iter().enumerate() {
                    if top_only && fi + 1 < floors.len() && (fi + col_idx) % 2 == 0 {
                        continue;
                    }
                    emit_balcony_with_door(
                        vertices,
                        indices,
                        [center_x, center_y],
                        out_n,
                        tang,
                        zf,
                        balc_w,
                        depth,
                        slab_thick,
                        rail_h,
                        rail_thick,
                        b.category as u32,
                        b.roof_type as u32,
                        b.hash,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_balcony_with_door(
    vertices: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    wall_center_xy: [f32; 2],
    out_n: [f32; 2],
    tang: [f32; 2],
    z_floor: f32,
    width: f32,
    depth: f32,
    slab_thick: f32,
    rail_h: f32,
    rail_thick: f32,
    category: u32,
    roof_type: u32,
    b_hash: u32,
) {
    let hw = width * 0.5;
    let slab_meta = [SURFACE_BALCONY_SLAB, category, roof_type, b_hash];
    let rail_meta = [SURFACE_BALCONY_RAIL, category, roof_type, b_hash];

    // 1. Balcony floor slab: embedded 0.10m into wall, jutting `depth` outward.
    push_local_box(
        vertices,
        indices,
        wall_center_xy,
        out_n,
        tang,
        -0.10,
        depth,
        -hw,
        hw,
        z_floor - slab_thick,
        z_floor,
        slab_meta,
    );

    // 2. Open-top architectural balustrade (front + left + right walls; NO flowers!).
    let z0 = z_floor;
    let z1 = z_floor + rail_h;
    push_local_box(
        vertices,
        indices,
        wall_center_xy,
        out_n,
        tang,
        depth - rail_thick,
        depth,
        -hw,
        hw,
        z0,
        z1,
        rail_meta,
    );
    push_local_box(
        vertices,
        indices,
        wall_center_xy,
        out_n,
        tang,
        -0.05,
        depth - rail_thick,
        -hw,
        -hw + rail_thick,
        z0,
        z1,
        rail_meta,
    );
    push_local_box(
        vertices,
        indices,
        wall_center_xy,
        out_n,
        tang,
        -0.05,
        depth - rail_thick,
        hw - rail_thick,
        hw,
        z0,
        z1,
        rail_meta,
    );

    // 3. Flush 3D French double balcony door right behind the balcony (offset +0.08m off wall).
    let door_w = (width * 0.62).clamp(1.75, 2.55);
    let door_h = 2.40f32;
    let dhw = door_w * 0.5;
    let dn = 0.08f32;
    let pt = |du: f32, z: f32| -> [f32; 3] {
        [
            wall_center_xy[0] + out_n[0] * dn + tang[0] * du,
            wall_center_xy[1] + out_n[1] * dn + tang[1] * du,
            z,
        ]
    };
    let door_meta = [SURFACE_BALCONY_DOOR, category, roof_type, b_hash];
    let normal = [out_n[0], out_n[1], 0.0];
    let base = vertices.len() as u32;
    let quad = [
        (pt(-dhw, z_floor), [0.0, door_w, 0.0, door_h]),
        (pt(dhw, z_floor), [1.0, door_w, 0.0, door_h]),
        (pt(dhw, z_floor + door_h), [1.0, door_w, 1.0, door_h]),
        (pt(-dhw, z_floor + door_h), [0.0, door_w, 1.0, door_h]),
    ];
    for (pos, facade) in quad {
        vertices.push(GpuVertex {
            pos,
            normal,
            meta: door_meta,
            facade,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn push_local_box(
    vertices: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    origin_xy: [f32; 2],
    n_ax: [f32; 2],
    u_ax: [f32; 2],
    n0: f32,
    n1: f32,
    u0: f32,
    u1: f32,
    z0: f32,
    z1: f32,
    meta: [u32; 4],
) {
    let pt = |n: f32, u: f32, z: f32| -> [f32; 3] {
        [
            origin_xy[0] + n_ax[0] * n + u_ax[0] * u,
            origin_xy[1] + n_ax[1] * n + u_ax[1] * u,
            z,
        ]
    };

    let p000 = pt(n0, u0, z0);
    let p100 = pt(n1, u0, z0);
    let p110 = pt(n1, u1, z0);
    let p010 = pt(n0, u1, z0);
    let p001 = pt(n0, u0, z1);
    let p101 = pt(n1, u0, z1);
    let p111 = pt(n1, u1, z1);
    let p011 = pt(n0, u1, z1);

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([n_ax[0], n_ax[1], 0.0], [p100, p110, p111, p101]),
        ([-n_ax[0], -n_ax[1], 0.0], [p010, p000, p001, p011]),
        ([u_ax[0], u_ax[1], 0.0], [p110, p010, p011, p111]),
        ([-u_ax[0], -u_ax[1], 0.0], [p000, p100, p101, p001]),
        ([0.0, 0.0, 1.0], [p001, p101, p111, p011]),
        ([0.0, 0.0, -1.0], [p010, p110, p100, p000]),
    ];

    for (normal, quad) in faces {
        let base = vertices.len() as u32;
        for pos in quad {
            vertices.push(GpuVertex {
                pos,
                normal,
                meta,
                facade: [0.0; 4],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mp_geo::MeshVertex;

    #[test]
    fn emits_enriched_walls_and_balconies_with_doors_at_km_scale() {
        let mut with_hash = None;
        let mut without_hash = None;
        for h in 1u32..500 {
            let arch = select_archetype(1, 3100, h);
            if matches!(arch, 4 | 5 | 7) {
                continue;
            }
            let r = hash_u32_to_f32(h ^ 0x6b3a_91d5);
            if r < 0.48 && with_hash.is_none() {
                with_hash = Some(h);
            } else if r >= 0.48 && without_hash.is_none() {
                without_hash = Some(h);
            }
        }
        let h_yes = with_hash.unwrap();
        let h_no = without_hash.unwrap();

        let make_box_chunk = |b_hash: u32, ox: f32, oy: f32| -> ChunkData {
            // Simple 16m x 12m x 16m residential block far from origin (tests km-scale accuracy!)
            let corners = [
                ([ox, oy], [ox + 16.0, oy], [0.0, -1.0, 0.0]),
                ([ox + 16.0, oy], [ox + 16.0, oy + 12.0], [1.0, 0.0, 0.0]),
                ([ox + 16.0, oy + 12.0], [ox, oy + 12.0], [0.0, 1.0, 0.0]),
                ([ox, oy + 12.0], [ox, oy], [-1.0, 0.0, 0.0]),
            ];
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            for (a, b, n) in corners {
                let base = vertices.len() as u32;
                let pts = [
                    [a[0], a[1], 10.0],
                    [b[0], b[1], 10.0],
                    [b[0], b[1], 26.0],
                    [a[0], a[1], 26.0],
                ];
                for pos in pts {
                    vertices.push(MeshVertex {
                        pos,
                        normal: n,
                        surface_kind: 1,
                        building_category: 1,
                        roof_type: 3100,
                        building_hash: b_hash,
                    });
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            ChunkData {
                cx: 0,
                cy: 0,
                vertices,
                indices,
            }
        };

        let mut v_no = Vec::new();
        let mut i_no = Vec::new();
        append_buildings_and_facades(&[make_box_chunk(h_no, 1500.0, -800.0)], &mut v_no, &mut i_no);
        assert!(v_no.iter().all(|v| v.meta[0] == 1));
        assert!(v_no.iter().any(|v| (v.facade[1] - 16.0).abs() < 0.05));
        assert!(v_no.iter().any(|v| (v.facade[3] - 16.0).abs() < 0.05));

        let mut v_yes = Vec::new();
        let mut i_yes = Vec::new();
        append_buildings_and_facades(
            &[make_box_chunk(h_yes, 1500.0, -800.0)],
            &mut v_yes,
            &mut i_yes,
        );
        assert_eq!(i_yes.len() % 3, 0);
        let has_slab = v_yes.iter().any(|v| v.meta[0] == SURFACE_BALCONY_SLAB);
        let has_rail = v_yes.iter().any(|v| v.meta[0] == SURFACE_BALCONY_RAIL);
        let has_door = v_yes.iter().any(|v| v.meta[0] == SURFACE_BALCONY_DOOR);
        assert!(has_slab && has_rail && has_door);

        // Verify all emitted balconies & doors stay tightly attached to the building at (1500..1516, -800..-788)
        for v in &v_yes {
            assert!(
                v.pos[0] >= 1497.0
                    && v.pos[0] <= 1519.0
                    && v.pos[1] >= -803.0
                    && v.pos[1] <= -785.0,
                "vertex drifted far from wall: {:?}",
                v.pos
            );
        }
    }
}
