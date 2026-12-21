use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mp_core::{MunichConfig, UtmBounds};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::citygml::{Building, parse_citygml_file};
use crate::terrain::TerrainGrid;
use crate::triangulate::triangulate_polygon_3d;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SurfaceKind {
    Ground = 0,
    Wall = 1,
    Roof = 2,
    Other = 3,
    Foliage = 4,
    Trunk = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum BuildingCategory {
    Generic = 0,
    Residential = 1,
    Commercial = 2,
    Civic = 3,
    Church = 4,
    TransitOrIndustrial = 5,
    Historic = 6,
    Bridge = 7,
    WaterwayStructure = 8,
}

impl BuildingCategory {
    /// Classify German AdV ALKIS/CityGML function codes:
    /// - `53001_*`: `AX_BauwerkImVerkehrsbereich` (bridges, footbridges, overpasses)
    /// - `53009_*`: `AX_BauwerkImGewaesserbereich` (weirs, dams, locks, river walls)
    /// - `31001_*`: `AX_Gebaeude` (buildings by usage code)
    pub fn from_adv_function(func: Option<&str>) -> Self {
        let Some(f) = func else {
            return Self::Generic;
        };
        if f.starts_with("53001_") {
            return Self::Bridge;
        }
        if f.starts_with("53009_") {
            return Self::WaterwayStructure;
        }
        let suffix = f.rsplit('_').next().unwrap_or(f);
        let Ok(code) = suffix.parse::<u32>() else {
            return Self::Generic;
        };
        match code {
            1000..=1999 => Self::Residential,
            2000..=2399 => Self::Commercial,
            2400..=2799 => Self::TransitOrIndustrial,
            3040..=3049 => Self::Church,
            3070..=3079 => Self::Historic,
            3000..=3999 => Self::Civic,
            _ => Self::Generic,
        }
    }
}

/// GPU-ready mesh vertex stored in origin-relative f32 meters (sub-millimeter precision across Munich).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub surface_kind: u8,
    pub building_category: u8,
    pub roof_type: u16,
    pub building_hash: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkData {
    pub cx: i32,
    pub cy: i32,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMeta {
    pub cx: i32,
    pub cy: i32,
    pub file: String,
    pub min_e: f64,
    pub max_e: f64,
    pub min_n: f64,
    pub max_n: f64,
    pub min_z: f64,
    pub max_z: f64,
    pub building_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TallBuildingSummary {
    pub gml_id: String,
    pub height_m: f32,
    pub roof_type: u16,
    pub function: Option<String>,
    pub street_name: Option<String>,
    pub easting: f64,
    pub northing: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheManifest {
    pub version: u32,
    pub origin_easting: f64,
    pub origin_northing: f64,
    pub origin_elevation: f64,
    pub chunk_meters: f64,
    pub source_files: Vec<String>,
    pub total_buildings: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub bounds_e: [f64; 2],
    pub bounds_n: [f64; 2],
    pub bounds_z: [f64; 2],
    pub tallest_buildings: Vec<TallBuildingSummary>,
    pub chunks: Vec<ChunkMeta>,
    /// 2D origin-relative XY footprints of CityGML 3D bridge decks (`53001_*`), used by OSM
    /// rasterization to keep river water clean underneath elevated bridges and bake crisp bridge decks.
    #[serde(default)]
    pub bridge_footprints: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone)]
pub struct IngestStats {
    pub files_parsed: usize,
    pub duplicate_buildings_skipped: usize,
    pub total_buildings: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub chunk_count: usize,
    pub manifest_path: PathBuf,
}

fn fnv1a_32(s: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in s.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

struct ChunkAccum {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    min_e: f64,
    max_e: f64,
    min_n: f64,
    max_n: f64,
    min_z: f64,
    max_z: f64,
    building_count: usize,
}

impl Default for ChunkAccum {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            min_e: f64::INFINITY,
            max_e: f64::NEG_INFINITY,
            min_n: f64::INFINITY,
            max_n: f64::NEG_INFINITY,
            min_z: f64::INFINITY,
            max_z: f64::NEG_INFINITY,
            building_count: 0,
        }
    }
}

fn building_centroid_xy(b: &Building) -> Option<(f64, f64)> {
    let mut sum_e = 0.0;
    let mut sum_n = 0.0;
    let mut count = 0usize;
    for poly in &b.polygons {
        for p in &poly.exterior {
            sum_e += p[0];
            sum_n += p[1];
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum_e / count as f64, sum_n / count as f64))
    }
}

/// Parse one or more Bavaria LDBV CityGML files, deduplicate buildings across tile borders,
/// triangulate all surfaces into origin-relative `MeshVertex` buffers, and write zstd-compressed
/// spatial chunks + `manifest.json` into `cache_dir`.
pub fn ingest_citygml_files(
    gml_paths: &[PathBuf],
    cfg: &MunichConfig,
    cache_dir: impl AsRef<Path>,
) -> Result<IngestStats> {
    let cache_dir = cache_dir.as_ref();
    fs::create_dir_all(cache_dir)?;

    let origin_e = cfg.map.origin_easting;
    let origin_n = cfg.map.origin_northing;
    let origin_z = cfg.map.origin_elevation;
    let chunk_m = cfg.grid.chunk_meters;

    struct TriangulatedBuilding {
        cx: i32,
        cy: i32,
        vertices: Vec<MeshVertex>,
        indices: Vec<u32>,
        min_e: f64,
        max_e: f64,
        min_n: f64,
        max_n: f64,
        min_z: f64,
        max_z: f64,
        is_bridge: bool,
        bridge_rings: Vec<Vec<[f32; 2]>>,
        summary: TallBuildingSummary,
    }

    let mut source_files = Vec::with_capacity(gml_paths.len());
    let mut seen_ids = HashSet::new();
    let mut duplicate_buildings_skipped = 0usize;
    let mut chunks_map: HashMap<(i32, i32), ChunkAccum> = HashMap::new();
    let mut global_min_e = f64::INFINITY;
    let mut global_max_e = f64::NEG_INFINITY;
    let mut global_min_n = f64::INFINITY;
    let mut global_max_n = f64::NEG_INFINITY;
    let mut global_min_z = f64::INFINITY;
    let mut global_max_z = f64::NEG_INFINITY;
    let mut summaries: Vec<TallBuildingSummary> = Vec::new();
    let mut ground_samples: Vec<(f64, f64, f64)> = Vec::new();
    let mut bridge_footprints: Vec<Vec<[f32; 2]>> = Vec::new();

    // Process one GML tile at a time (triangulating each tile across all CPU cores) so
    // peak RAM stays bounded even when ingesting 20–100 tiles across all of Munich.
    for path in gml_paths {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        source_files.push(name);

        let bldgs = parse_citygml_file(path)?;
        let mut unique_file_buildings = Vec::with_capacity(bldgs.len());
        for b in bldgs {
            if !b.gml_id.is_empty() && !seen_ids.insert(b.gml_id.clone()) {
                duplicate_buildings_skipped += 1;
                continue;
            }
            unique_file_buildings.push(b);
        }

        let triangulated: Vec<TriangulatedBuilding> = unique_file_buildings
            .par_iter()
            .filter_map(|b| {
                let (cent_e, cent_n) = building_centroid_xy(b)?;
                let cx = ((cent_e - origin_e) / chunk_m).floor() as i32;
                let cy = ((cent_n - origin_n) / chunk_m).floor() as i32;

                let category_enum = BuildingCategory::from_adv_function(b.function.as_deref());
                let is_bridge = category_enum == BuildingCategory::Bridge;
                let category = category_enum as u8;
                let b_hash = fnv1a_32(&b.gml_id);

                let mut vertices = Vec::new();
                let mut indices = Vec::new();
                let mut bridge_rings = Vec::new();
                let mut min_e = f64::INFINITY;
                let mut max_e = f64::NEG_INFINITY;
                let mut min_n = f64::INFINITY;
                let mut max_n = f64::NEG_INFINITY;
                let mut min_z = f64::INFINITY;
                let mut max_z = f64::NEG_INFINITY;

                for poly in &b.polygons {
                    if is_bridge
                        && poly.surface_kind == SurfaceKind::Roof
                        && poly.exterior.len() >= 3
                    {
                        let ring: Vec<[f32; 2]> = poly
                            .exterior
                            .iter()
                            .map(|p| [(p[0] - origin_e) as f32, (p[1] - origin_n) as f32])
                            .collect();
                        bridge_rings.push(ring);
                    }
                    let Some((pts, tri_idx, normal)) =
                        triangulate_polygon_3d(&poly.exterior, &poly.interiors)
                    else {
                        continue;
                    };
                    let base_idx = vertices.len() as u32;
                    let norm_f32 = [normal.x as f32, normal.y as f32, normal.z as f32];
                    for p in pts {
                        min_e = min_e.min(p[0]);
                        max_e = max_e.max(p[0]);
                        min_n = min_n.min(p[1]);
                        max_n = max_n.max(p[1]);
                        min_z = min_z.min(p[2]);
                        max_z = max_z.max(p[2]);
                        vertices.push(MeshVertex {
                            pos: [
                                (p[0] - origin_e) as f32,
                                (p[1] - origin_n) as f32,
                                (p[2] - origin_z) as f32,
                            ],
                            normal: norm_f32,
                            surface_kind: poly.surface_kind as u8,
                            building_category: category,
                            roof_type: b.roof_type,
                            building_hash: b_hash,
                        });
                    }
                    for i in tri_idx {
                        indices.push(base_idx + i);
                    }
                }

                if indices.is_empty() {
                    return None;
                }

                let height_m = b
                    .measured_height
                    .unwrap_or_else(|| (max_z - min_z).max(0.0) as f32);

                Some(TriangulatedBuilding {
                    cx,
                    cy,
                    vertices,
                    indices,
                    min_e,
                    max_e,
                    min_n,
                    max_n,
                    min_z,
                    max_z,
                    is_bridge,
                    bridge_rings,
                    summary: TallBuildingSummary {
                        gml_id: b.gml_id.clone(),
                        height_m,
                        roof_type: b.roof_type,
                        function: b.function.clone(),
                        street_name: b.street_name.clone(),
                        easting: cent_e,
                        northing: cent_n,
                    },
                })
            })
            .collect();

        for tb in triangulated {
            global_min_e = global_min_e.min(tb.min_e);
            global_max_e = global_max_e.max(tb.max_e);
            global_min_n = global_min_n.min(tb.min_n);
            global_max_n = global_max_n.max(tb.max_n);
            global_min_z = global_min_z.min(tb.min_z);
            global_max_z = global_max_z.max(tb.max_z);
            if tb.is_bridge {
                bridge_footprints.extend(tb.bridge_rings);
            } else {
                ground_samples.push((tb.summary.easting, tb.summary.northing, tb.min_z));
            }
            summaries.push(tb.summary);

            let entry = chunks_map.entry((tb.cx, tb.cy)).or_default();
            let base = entry.vertices.len() as u32;
            entry.vertices.extend(tb.vertices);
            entry.indices.extend(tb.indices.into_iter().map(|i| base + i));
            entry.min_e = entry.min_e.min(tb.min_e);
            entry.max_e = entry.max_e.max(tb.max_e);
            entry.min_n = entry.min_n.min(tb.min_n);
            entry.max_n = entry.max_n.max(tb.max_n);
            entry.min_z = entry.min_z.min(tb.min_z);
            entry.max_z = entry.max_z.max(tb.max_z);
            entry.building_count += 1;
        }

        // Keep top 15 tallest buildings bounded across tiles.
        summaries.sort_by(|a, b| b.height_m.total_cmp(&a.height_m));
        summaries.truncate(15);
    }

    // Clean old CityGML chunk files so stale chunks never linger (preserve OSM foliage chunks).
    for entry in fs::read_dir(cache_dir)? {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("chunk_") && p.extension().is_some_and(|ext| ext == "mpchunk") {
            let _ = fs::remove_file(p);
        }
    }

    let chunk_entries: Vec<((i32, i32), ChunkAccum)> = chunks_map.into_iter().collect();

    // Compress and write chunk files in parallel.
    let mut chunk_metas: Vec<ChunkMeta> = chunk_entries
        .into_par_iter()
        .map(|((cx, cy), acc)| {
            let file_name = format!("chunk_{cx}_{cy}.mpchunk");
            let file_path = cache_dir.join(&file_name);
            let vertex_count = acc.vertices.len();
            let triangle_count = acc.indices.len() / 3;
            let data = ChunkData {
                cx,
                cy,
                vertices: acc.vertices,
                indices: acc.indices,
            };
            let file = File::create(&file_path)
                .with_context(|| format!("failed to create {}", file_path.display()))?;
            let mut encoder = zstd::stream::Encoder::new(BufWriter::new(file), 3)?;
            bincode::serialize_into(&mut encoder, &data)?;
            encoder.finish()?;

            Ok(ChunkMeta {
                cx,
                cy,
                file: file_name,
                min_e: acc.min_e,
                max_e: acc.max_e,
                min_n: acc.min_n,
                max_n: acc.max_n,
                min_z: acc.min_z,
                max_z: acc.max_z,
                building_count: acc.building_count,
                vertex_count,
                triangle_count,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    chunk_metas.sort_by_key(|c| (c.cx, c.cy));

    let total_buildings: usize = chunk_metas.iter().map(|c| c.building_count).sum();
    let total_vertices: usize = chunk_metas.iter().map(|c| c.vertex_count).sum();
    let total_triangles: usize = chunk_metas.iter().map(|c| c.triangle_count).sum();
    let chunk_count = chunk_metas.len();

    let manifest = CacheManifest {
        version: 1,
        origin_easting: origin_e,
        origin_northing: origin_n,
        origin_elevation: origin_z,
        chunk_meters: chunk_m,
        source_files,
        total_buildings,
        total_vertices,
        total_triangles,
        bounds_e: [global_min_e, global_max_e],
        bounds_n: [global_min_n, global_max_n],
        bounds_z: [global_min_z, global_max_z],
        tallest_buildings: summaries,
        chunks: chunk_metas,
        bridge_footprints,
    };

    let manifest_path = cache_dir.join("manifest.json");
    let manifest_file = File::create(&manifest_path)?;
    serde_json::to_writer_pretty(BufWriter::new(manifest_file), &manifest)?;

    let terrain = TerrainGrid::from_ground_samples(
        &ground_samples,
        origin_e,
        origin_n,
        origin_z,
        [global_min_e, global_max_e],
        [global_min_n, global_max_n],
        20.0,
    );
    terrain.save(cache_dir.join("terrain.mpterrain"))?;

    Ok(IngestStats {
        files_parsed: gml_paths.len(),
        duplicate_buildings_skipped,
        total_buildings,
        total_vertices,
        total_triangles,
        chunk_count,
        manifest_path,
    })
}

pub fn load_terrain(cache_dir: impl AsRef<Path>) -> Result<TerrainGrid> {
    TerrainGrid::load(cache_dir.as_ref().join("terrain.mpterrain"))
}

pub fn load_manifest(cache_dir: impl AsRef<Path>) -> Result<CacheManifest> {
    let path = cache_dir.as_ref().join("manifest.json");
    let file = File::open(&path)
        .with_context(|| format!("failed to open cache manifest {}", path.display()))?;
    let manifest: CacheManifest = serde_json::from_reader(BufReader::new(file))?;
    Ok(manifest)
}

pub fn load_chunk(cache_dir: impl AsRef<Path>, file_name: &str) -> Result<ChunkData> {
    let path = cache_dir.as_ref().join(file_name);
    let file = File::open(&path)
        .with_context(|| format!("failed to open mesh chunk {}", path.display()))?;
    let decoder = zstd::stream::Decoder::new(BufReader::new(file))?;
    let chunk: ChunkData = bincode::deserialize_from(decoder)?;
    Ok(chunk)
}

/// Loads all cached mesh chunks whose 2D UTM bounding box intersects `bounds`.
pub fn load_chunks_for_utm_bounds(
    cache_dir: impl AsRef<Path>,
    bounds: UtmBounds,
) -> Result<Vec<ChunkData>> {
    let cache_dir = cache_dir.as_ref();
    let manifest = load_manifest(cache_dir)?;
    let matching: Vec<&ChunkMeta> = manifest
        .chunks
        .iter()
        .filter(|c| {
            let cb = UtmBounds {
                min_e: c.min_e,
                max_e: c.max_e,
                min_n: c.min_n,
                max_n: c.max_n,
            };
            cb.intersects(bounds)
        })
        .collect();

    matching
        .par_iter()
        .map(|meta| load_chunk(cache_dir, &meta.file))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_adv_bridges_and_weirs_distinct_from_buildings() {
        assert_eq!(
            BuildingCategory::from_adv_function(Some("53001_1800")),
            BuildingCategory::Bridge
        );
        assert_eq!(
            BuildingCategory::from_adv_function(Some("53009_2050")),
            BuildingCategory::WaterwayStructure
        );
        assert_eq!(
            BuildingCategory::from_adv_function(Some("31001_1000")),
            BuildingCategory::Residential
        );
        assert_eq!(
            BuildingCategory::from_adv_function(Some("31001_3041")),
            BuildingCategory::Church
        );
    }
}
