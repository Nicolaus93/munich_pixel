//! Pure-Rust OpenStreetMap (`.osm.pbf`) ingestion for Munich Pixel.
//!
//! Produces two scalable, per-chunk cached layers aligned to the CityGML 250 m chunk grid:
//! 1. `ground_{cx}_{cy}.png` — anti-aliased semantic ground map (Isar/Eisbach water, gravel banks,
//!    parks, woodland, plazas, roads by class, rail/tram tracks, bridges) rasterized via `tiny-skia`
//!    in painter's order (zero Z-fighting).
//! 2. `foliage_{cx}_{cy}.mpchunk` — low-poly 3D tree geometry (`SurfaceKind::Foliage` + `Trunk`)
//!    from mapped OSM `natural=tree` nodes, `natural=tree_row` lines, and procedural woodland/park
//!    fills anchored on `TerrainGrid`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::{ImageBuffer, Rgba};
use mp_core::{MunichConfig, QuadrantCoord, UtmBounds, UtmPoint};
use osmpbf::{Element, ElementReader, RelMemberType};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tiny_skia::{
    BlendMode, Color, FillRule, LineCap, LineJoin, Paint, Path as SkiaPath, PathBuilder, Pixmap,
    PixmapPaint, Stroke, Transform,
};

use crate::cache::{ChunkData, MeshVertex, SurfaceKind, load_manifest, load_terrain};
use crate::terrain::TerrainGrid;
use crate::utm::wgs84_to_utm32n;

/// Resolution of each baked 250 m chunk ground texture (~0.325 m/px, matching 0.3125 m/px iso).
pub const GROUND_CHUNK_PX: u32 = 768;
/// Coarse 1 m/px semantic mask per 250 m chunk for tree collision & SQLite quadrant tagging.
const MASK_CHUNK_PX: u32 = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoliageChunkMeta {
    pub cx: i32,
    pub cy: i32,
    pub file: String,
    pub tree_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsmManifest {
    pub version: u32,
    pub source_file: String,
    pub origin_easting: f64,
    pub origin_northing: f64,
    pub chunk_meters: f64,
    pub ground_chunk_px: u32,
    pub ground_chunks: Vec<[i32; 2]>,
    #[serde(default)]
    pub bridge_chunks: Vec<[i32; 2]>,
    pub foliage_chunks: Vec<FoliageChunkMeta>,
    pub total_trees: usize,
    pub mapped_trees: usize,
    pub procedural_trees: usize,
    pub water_features: usize,
    pub park_features: usize,
    pub road_ways: usize,
    pub rail_ways: usize,
}

#[derive(Debug, Clone)]
pub struct OsmIngestStats {
    pub ground_chunks: usize,
    pub foliage_chunks: usize,
    pub total_trees: usize,
    pub mapped_trees: usize,
    pub procedural_trees: usize,
    pub water_features: usize,
    pub park_features: usize,
    pub road_ways: usize,
    pub rail_ways: usize,
    pub water_quadrants: HashSet<QuadrantCoord>,
    pub park_quadrants: HashSet<QuadrantCoord>,
    pub manifest_path: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AreaKind {
    Forest,
    Park,
    Grass,
    Cemetery,
    Pitch,
    RailwayArea,
    Plaza,
    GravelBank,
    Water,
    BridgeDeck,
    BuildingMask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineKind {
    WaterwayRiver,
    WaterwayCanal,
    WaterwayStream,
    Rail,
    Tram,
    Footway,
    Service,
    Residential,
    Tertiary,
    Secondary,
    Primary,
    Motorway,
    TreeRow,
}

#[derive(Debug, Clone)]
struct OsmArea {
    kind: AreaKind,
    rings: Vec<Vec<[f32; 2]>>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

#[derive(Debug, Clone)]
struct OsmLine {
    kind: LineKind,
    is_bridge: bool,
    /// True for bridge ways AND approach road segments topologically connected to a bridge endpoint,
    /// so elevated 3D CityGML bridge decks receive continuous roads right through both abutments.
    on_bridge_deck: bool,
    width_m: f32,
    pts: Vec<[f32; 2]>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

#[derive(Debug, Clone, Copy)]
struct OsmTree {
    x: f32,
    y: f32,
    height_m: f32,
    crown_radius_m: f32,
    is_conifer: bool,
    seed: u32,
}

#[derive(Debug, Clone)]
struct RawMultipolygon {
    kind: AreaKind,
    outer_ways: Vec<i64>,
    inner_ways: Vec<i64>,
}

#[derive(Debug, Clone)]
struct RawWay {
    id: i64,
    refs: Vec<i64>,
    area_kind: Option<AreaKind>,
    line_kind: Option<LineKind>,
    extra_line_kind: Option<LineKind>,
    is_bridge: bool,
    width_override: Option<f32>,
}

fn classify_area_tags<'a>(tags: impl Iterator<Item = (&'a str, &'a str)>) -> Option<AreaKind> {
    let mut natural = None;
    let mut landuse = None;
    let mut leisure = None;
    let mut waterway = None;
    let mut highway = None;
    let mut area_highway = None;
    let mut man_made = None;
    let mut place = None;
    let mut amenity = None;
    let mut building = None;
    let mut area_flag = None;
    let mut tunnel = None;

    for (k, v) in tags {
        match k {
            "natural" => natural = Some(v),
            "landuse" => landuse = Some(v),
            "leisure" => leisure = Some(v),
            "waterway" => waterway = Some(v),
            "highway" => highway = Some(v),
            "area:highway" => area_highway = Some(v),
            "man_made" => man_made = Some(v),
            "place" => place = Some(v),
            "amenity" => amenity = Some(v),
            "building" => building = Some(v),
            "area" => area_flag = Some(v),
            "tunnel" => tunnel = Some(v),
            _ => {}
        }
    }

    if let Some(t) = tunnel
        && t != "no"
    {
        return None;
    }

    if man_made == Some("bridge") || area_highway == Some("bridge") {
        return Some(AreaKind::BridgeDeck);
    }

    if let Some(b) = building
        && b != "no"
    {
        return Some(AreaKind::BuildingMask);
    }

    if matches!(natural, Some("water" | "bay" | "wetland"))
        || matches!(waterway, Some("riverbank" | "dock"))
        || matches!(landuse, Some("reservoir" | "basin"))
    {
        return Some(AreaKind::Water);
    }

    if matches!(natural, Some("shingle" | "beach" | "sand" | "scree" | "bare_rock")) {
        return Some(AreaKind::GravelBank);
    }

    if matches!(natural, Some("wood")) || matches!(landuse, Some("forest")) {
        return Some(AreaKind::Forest);
    }

    if matches!(leisure, Some("park" | "garden" | "nature_reserve")) {
        return Some(AreaKind::Park);
    }

    if matches!(landuse, Some("cemetery")) || matches!(amenity, Some("grave_yard")) {
        return Some(AreaKind::Cemetery);
    }

    if matches!(
        landuse,
        Some("grass" | "meadow" | "village_green" | "recreation_ground" | "allotments" | "orchard")
    ) || matches!(natural, Some("grassland" | "scrub" | "heath"))
    {
        return Some(AreaKind::Grass);
    }

    if matches!(leisure, Some("pitch" | "playground" | "track")) {
        return Some(AreaKind::Pitch);
    }

    if matches!(landuse, Some("railway")) {
        return Some(AreaKind::RailwayArea);
    }

    if matches!(place, Some("square"))
        || matches!(amenity, Some("marketplace"))
        || (matches!(highway, Some("pedestrian" | "footway")) && area_flag == Some("yes"))
    {
        return Some(AreaKind::Plaza);
    }

    None
}

fn classify_way_tags<'a>(
    tags: impl Iterator<Item = (&'a str, &'a str)>,
    is_closed: bool,
) -> (
    Option<AreaKind>,
    Option<LineKind>,
    Option<LineKind>,
    bool,
    Option<f32>,
) {
    let mut natural = None;
    let mut landuse = None;
    let mut leisure = None;
    let mut waterway = None;
    let mut highway = None;
    let mut area_highway = None;
    let mut man_made = None;
    let mut railway = None;
    let mut place = None;
    let mut amenity = None;
    let mut building = None;
    let mut area_flag = None;
    let mut bridge = None;
    let mut tunnel = None;
    let mut covered = None;
    let mut layer: i32 = 0;
    let mut width_override: Option<f32> = None;

    for (k, v) in tags {
        match k {
            "natural" => natural = Some(v),
            "landuse" => landuse = Some(v),
            "leisure" => leisure = Some(v),
            "waterway" => waterway = Some(v),
            "highway" => highway = Some(v),
            "area:highway" => area_highway = Some(v),
            "man_made" => man_made = Some(v),
            "railway" => railway = Some(v),
            "place" => place = Some(v),
            "amenity" => amenity = Some(v),
            "building" => building = Some(v),
            "area" => area_flag = Some(v),
            "bridge" => bridge = Some(v),
            "tunnel" => tunnel = Some(v),
            "covered" => covered = Some(v),
            "layer" => {
                if let Ok(l) = v.trim().parse::<i32>() {
                    layer = l;
                }
            }
            "width" => {
                let cleaned = v.trim().trim_end_matches("m").trim();
                if let Ok(w) = cleaned.parse::<f32>()
                    && (0.5..=60.0).contains(&w)
                {
                    width_override = Some(w);
                }
            }
            _ => {}
        }
    }

    let is_tunnel = tunnel.is_some_and(|t| t != "no") || covered == Some("yes");
    let is_bridge = bridge.is_some_and(|b| b != "no") || layer > 0;

    // Area classification (only for closed ways)
    let area_kind = if is_closed && !is_tunnel {
        if man_made == Some("bridge") || area_highway == Some("bridge") {
            Some(AreaKind::BridgeDeck)
        } else if building.is_some_and(|b| b != "no") {
            Some(AreaKind::BuildingMask)
        } else if matches!(natural, Some("water" | "bay" | "wetland"))
            || matches!(waterway, Some("riverbank" | "dock"))
            || matches!(landuse, Some("reservoir" | "basin"))
        {
            Some(AreaKind::Water)
        } else if matches!(natural, Some("shingle" | "beach" | "sand" | "scree" | "bare_rock")) {
            Some(AreaKind::GravelBank)
        } else if matches!(natural, Some("wood")) || matches!(landuse, Some("forest")) {
            Some(AreaKind::Forest)
        } else if matches!(leisure, Some("park" | "garden" | "nature_reserve")) {
            Some(AreaKind::Park)
        } else if matches!(landuse, Some("cemetery")) || matches!(amenity, Some("grave_yard")) {
            Some(AreaKind::Cemetery)
        } else if matches!(
            landuse,
            Some("grass" | "meadow" | "village_green" | "recreation_ground" | "allotments" | "orchard")
        ) || matches!(natural, Some("grassland" | "scrub" | "heath"))
        {
            Some(AreaKind::Grass)
        } else if matches!(leisure, Some("pitch" | "playground" | "track")) {
            Some(AreaKind::Pitch)
        } else if matches!(landuse, Some("railway")) {
            Some(AreaKind::RailwayArea)
        } else if matches!(place, Some("square"))
            || matches!(amenity, Some("marketplace"))
            || (matches!(highway, Some("pedestrian" | "footway")) && area_flag == Some("yes"))
        {
            Some(AreaKind::Plaza)
        } else {
            None
        }
    } else {
        None
    };

    // Linear feature classification (skip underground tunnels / U-Bahn / S-Bahn Stammstrecke!)
    let mut line_kind = None;
    let mut extra_line_kind = None;

    if !is_tunnel {
        if natural == Some("tree_row") {
            line_kind = Some(LineKind::TreeRow);
        } else if let Some(ww) = waterway {
            line_kind = match ww {
                "river" => Some(LineKind::WaterwayRiver),
                "canal" => Some(LineKind::WaterwayCanal),
                "stream" | "drain" => Some(LineKind::WaterwayStream),
                _ => None,
            };
        } else if layer >= 0 {
            let road_k = if area_flag == Some("yes") {
                None
            } else {
                highway.and_then(|hw| match hw {
                    "motorway" | "motorway_link" | "trunk" | "trunk_link" => {
                        Some(LineKind::Motorway)
                    }
                    "primary" | "primary_link" => Some(LineKind::Primary),
                    "secondary" | "secondary_link" => Some(LineKind::Secondary),
                    "tertiary" | "tertiary_link" => Some(LineKind::Tertiary),
                    "residential" | "unclassified" | "road" => Some(LineKind::Residential),
                    "living_street" | "service" | "track" => Some(LineKind::Service),
                    "pedestrian" | "footway" | "path" | "cycleway" | "steps" => {
                        Some(LineKind::Footway)
                    }
                    _ => None,
                })
            };
            let rail_k = railway.and_then(|rw| match rw {
                "rail" | "light_rail" => Some(LineKind::Rail),
                "tram" => Some(LineKind::Tram),
                _ => None,
            });
            match (road_k, rail_k) {
                (Some(r), Some(t)) => {
                    line_kind = Some(r);
                    extra_line_kind = Some(t);
                }
                (Some(r), None) => line_kind = Some(r),
                (None, Some(t)) => line_kind = Some(t),
                (None, None) => {}
            }
        }
    }

    (
        area_kind,
        line_kind,
        extra_line_kind,
        is_bridge,
        width_override,
    )
}

fn default_line_width(kind: LineKind) -> f32 {
    match kind {
        LineKind::WaterwayRiver => 16.0,
        LineKind::WaterwayCanal => 6.5,
        LineKind::WaterwayStream => 3.5,
        LineKind::Rail => 4.2,
        LineKind::Tram => 2.0,
        LineKind::Footway => 2.6,
        LineKind::Service => 4.2,
        LineKind::Residential => 6.8,
        LineKind::Tertiary => 9.0,
        LineKind::Secondary => 11.5,
        LineKind::Primary => 14.0,
        LineKind::Motorway => 16.0,
        LineKind::TreeRow => 4.0,
    }
}

fn hash_xy(x: f32, y: f32) -> u32 {
    let xi = (x * 10.0).round() as i32 as u32;
    let yi = (y * 10.0).round() as i32 as u32;
    let mut h = xi.wrapping_mul(0x9e37_79b1) ^ yi.wrapping_mul(0x85eb_ca77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn hash_to_f32(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn parse_tree_node<'a>(
    x: f32,
    y: f32,
    tags: impl Iterator<Item = (&'a str, &'a str)>,
) -> Option<OsmTree> {
    let mut is_tree = false;
    let mut height_opt: Option<f32> = None;
    let mut crown_opt: Option<f32> = None;
    let mut is_conifer = false;

    for (k, v) in tags {
        match k {
            "natural" if v == "tree" => is_tree = true,
            "height" => {
                let s = v.trim().trim_end_matches('m').trim();
                if let Ok(h) = s.parse::<f32>()
                    && (2.0..=38.0).contains(&h)
                {
                    height_opt = Some(h);
                }
            }
            "diameter_crown" => {
                let s = v.trim().trim_end_matches('m').trim();
                if let Ok(d) = s.parse::<f32>()
                    && (1.5..=24.0).contains(&d)
                {
                    crown_opt = Some(d * 0.5);
                }
            }
            "leaf_type" if v == "needleleaved" => is_conifer = true,
            _ => {}
        }
    }

    if !is_tree {
        return None;
    }

    let seed = hash_xy(x, y);
    let r1 = hash_to_f32(seed);
    let r2 = hash_to_f32(seed ^ 0x2c1b_3c6d);
    let height_m = height_opt.unwrap_or(7.5 + r1 * 5.5);
    let crown_radius_m = crown_opt.unwrap_or(2.6 + r2 * 2.1).clamp(1.8, 7.0);

    Some(OsmTree {
        x,
        y,
        height_m,
        crown_radius_m,
        is_conifer,
        seed,
    })
}

/// Stitch open/closed member way node-ID chains into closed polygons for OSM multipolygon relations.
fn stitch_way_chains(way_ids: &[i64], way_refs: &HashMap<i64, Vec<i64>>) -> Vec<Vec<i64>> {
    let mut open_chains: Vec<Vec<i64>> = Vec::new();
    let mut closed_rings: Vec<Vec<i64>> = Vec::new();

    for &wid in way_ids {
        let Some(refs) = way_refs.get(&wid) else {
            continue;
        };
        if refs.len() < 2 {
            continue;
        }
        if refs.len() >= 4 && refs.first() == refs.last() {
            closed_rings.push(refs.clone());
        } else {
            open_chains.push(refs.clone());
        }
    }

    while let Some(mut cur) = open_chains.pop() {
        let mut progress = true;
        while progress && cur.first() != cur.last() {
            progress = false;
            let tail = *cur.last().unwrap();
            let head = *cur.first().unwrap();
            if let Some(idx) = open_chains.iter().position(|c| {
                let cf = *c.first().unwrap();
                let cl = *c.last().unwrap();
                cf == tail || cl == tail || cf == head || cl == head
            }) {
                let mut next = open_chains.swap_remove(idx);
                let nf = *next.first().unwrap();
                let nl = *next.last().unwrap();
                if nf == tail {
                    cur.extend_from_slice(&next[1..]);
                } else if nl == tail {
                    next.reverse();
                    cur.extend_from_slice(&next[1..]);
                } else if nl == head {
                    next.extend_from_slice(&cur[1..]);
                    cur = next;
                } else if nf == head {
                    next.reverse();
                    next.extend_from_slice(&cur[1..]);
                    cur = next;
                }
                progress = true;
            }
        }
        if cur.len() >= 4 && cur.first() == cur.last() {
            closed_rings.push(cur);
        }
    }

    closed_rings
}

fn resolve_coords(refs: &[i64], nodes: &HashMap<i64, [f32; 2]>) -> Vec<[f32; 2]> {
    let mut pts = Vec::with_capacity(refs.len());
    for &nid in refs {
        if let Some(&p) = nodes.get(&nid) {
            pts.push(p);
        }
    }
    pts
}

fn aabb_of_rings(rings: &[Vec<[f32; 2]>]) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any = false;
    for r in rings {
        for &[x, y] in r {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            any = true;
        }
    }
    any.then_some((min_x, max_x, min_y, max_y))
}

fn aabb_of_pts(pts: &[[f32; 2]]) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (!pts.is_empty()).then_some((min_x, max_x, min_y, max_y))
}

/// Ingest an OpenStreetMap `.osm.pbf` file clipped to the existing CityGML cache bounds,
/// baking per-chunk `ground_{cx}_{cy}.png` textures and `foliage_{cx}_{cy}.mpchunk` 3D tree
/// meshes into `cache_dir`, plus computing `has_water` / `has_park` quadrant tags.
pub fn ingest_osm_pbf(
    pbf_path: impl AsRef<Path>,
    cfg: &MunichConfig,
    cache_dir: impl AsRef<Path>,
) -> Result<OsmIngestStats> {
    let pbf_path = pbf_path.as_ref();
    let cache_dir = cache_dir.as_ref();
    if !pbf_path.exists() {
        bail!("OSM PBF file not found: {}", pbf_path.display());
    }

    let city_manifest = load_manifest(cache_dir)
        .context("CityGML cache manifest not found; run `munich-pixel ingest` first")?;
    let terrain: Option<TerrainGrid> = load_terrain(cache_dir).ok();

    let origin_e = city_manifest.origin_easting;
    let origin_n = city_manifest.origin_northing;
    let chunk_m = city_manifest.chunk_meters;

    // Cover all CityGML chunks + 1 chunk border (250 m) on each side so the ground map extends cleanly
    // past the outermost rendered buildings.
    let min_cx = ((city_manifest.bounds_e[0] - origin_e) / chunk_m).floor() as i32 - 1;
    let max_cx = ((city_manifest.bounds_e[1] - origin_e) / chunk_m).floor() as i32 + 1;
    let min_cy = ((city_manifest.bounds_n[0] - origin_n) / chunk_m).floor() as i32 - 1;
    let max_cy = ((city_manifest.bounds_n[1] - origin_n) / chunk_m).floor() as i32 + 1;

    let clip_bounds = UtmBounds {
        min_e: origin_e + (min_cx as f64) * chunk_m - 60.0,
        max_e: origin_e + ((max_cx + 1) as f64) * chunk_m + 60.0,
        min_n: origin_n + (min_cy as f64) * chunk_m - 60.0,
        max_n: origin_n + ((max_cy + 1) as f64) * chunk_m + 60.0,
    };
    // Generous node margin (5 km) so large multipolygons (Isar, Englischer Garten) close cleanly.
    let node_bounds = clip_bounds.expand(5000.0);

    // ---- PASS 1: Scan multipolygon relations in parallel ----
    let reader1 = ElementReader::from_path(pbf_path)
        .with_context(|| format!("failed to open OSM PBF {}", pbf_path.display()))?;
    let multipolygons: Vec<RawMultipolygon> = reader1.par_map_reduce(
        |element| {
            let Element::Relation(rel) = element else {
                return Vec::new();
            };
            let mut is_mp = false;
            for (k, v) in rel.tags() {
                if k == "type" && v == "multipolygon" {
                    is_mp = true;
                    break;
                }
            }
            if !is_mp {
                return Vec::new();
            }
            let Some(kind) = classify_area_tags(rel.tags()) else {
                return Vec::new();
            };
            let mut outer_ways = Vec::new();
            let mut inner_ways = Vec::new();
            for m in rel.members() {
                if m.member_type == RelMemberType::Way {
                    match m.role().unwrap_or("") {
                        "inner" => inner_ways.push(m.member_id),
                        _ => outer_ways.push(m.member_id),
                    }
                }
            }
            if outer_ways.is_empty() {
                return Vec::new();
            }
            vec![RawMultipolygon {
                kind,
                outer_ways,
                inner_ways,
            }]
        },
        Vec::new,
        |mut a, mut b| {
            a.append(&mut b);
            a
        },
    )?;

    let mut member_way_ids: HashSet<i64> = HashSet::new();
    for mp in &multipolygons {
        member_way_ids.extend(&mp.outer_ways);
        member_way_ids.extend(&mp.inner_ways);
    }

    // ---- PASS 2: Scan nodes + ways in parallel ----
    #[derive(Default)]
    struct Pass2Accum {
        nodes: Vec<(i64, [f32; 2])>,
        trees: Vec<OsmTree>,
        ways: Vec<RawWay>,
        member_refs: Vec<(i64, Vec<i64>)>,
    }

    let reader2 = ElementReader::from_path(pbf_path)?;
    let p2 = reader2.par_map_reduce(
        |element| {
            let mut acc = Pass2Accum::default();
            match element {
                Element::DenseNode(dn) => {
                    let (e, n) = wgs84_to_utm32n(dn.lat(), dn.lon());
                    if e >= node_bounds.min_e
                        && e <= node_bounds.max_e
                        && n >= node_bounds.min_n
                        && n <= node_bounds.max_n
                    {
                        let x = (e - origin_e) as f32;
                        let y = (n - origin_n) as f32;
                        acc.nodes.push((dn.id(), [x, y]));
                        if e >= clip_bounds.min_e
                            && e <= clip_bounds.max_e
                            && n >= clip_bounds.min_n
                            && n <= clip_bounds.max_n
                            && let Some(tree) = parse_tree_node(x, y, dn.tags())
                        {
                            acc.trees.push(tree);
                        }
                    }
                }
                Element::Node(nd) => {
                    let (e, n) = wgs84_to_utm32n(nd.lat(), nd.lon());
                    if e >= node_bounds.min_e
                        && e <= node_bounds.max_e
                        && n >= node_bounds.min_n
                        && n <= node_bounds.max_n
                    {
                        let x = (e - origin_e) as f32;
                        let y = (n - origin_n) as f32;
                        acc.nodes.push((nd.id(), [x, y]));
                        if e >= clip_bounds.min_e
                            && e <= clip_bounds.max_e
                            && n >= clip_bounds.min_n
                            && n <= clip_bounds.max_n
                            && let Some(tree) = parse_tree_node(x, y, nd.tags())
                        {
                            acc.trees.push(tree);
                        }
                    }
                }
                Element::Way(w) => {
                    let wid = w.id();
                    let is_member = member_way_ids.contains(&wid);
                    let refs: Vec<i64> = w.refs().collect();
                    if refs.len() < 2 {
                        return acc;
                    }
                    let is_closed = refs.len() >= 4 && refs.first() == refs.last();
                    let (area_kind, line_kind, extra_line_kind, is_bridge, width_override) =
                        classify_way_tags(w.tags(), is_closed);
                    if is_member {
                        acc.member_refs.push((wid, refs.clone()));
                    }
                    if area_kind.is_some() || line_kind.is_some() {
                        acc.ways.push(RawWay {
                            id: wid,
                            refs,
                            area_kind,
                            line_kind,
                            extra_line_kind,
                            is_bridge,
                            width_override,
                        });
                    }
                }
                Element::Relation(_) => {}
            }
            acc
        },
        Pass2Accum::default,
        |mut a, mut b| {
            a.nodes.append(&mut b.nodes);
            a.trees.append(&mut b.trees);
            a.ways.append(&mut b.ways);
            a.member_refs.append(&mut b.member_refs);
            a
        },
    )?;

    let nodes_map: HashMap<i64, [f32; 2]> = p2.nodes.into_iter().collect();
    let member_way_map: HashMap<i64, Vec<i64>> = p2.member_refs.into_iter().collect();

    let clip_min_x = (clip_bounds.min_e - origin_e) as f32;
    let clip_max_x = (clip_bounds.max_e - origin_e) as f32;
    let clip_min_y = (clip_bounds.min_n - origin_n) as f32;
    let clip_max_y = (clip_bounds.max_n - origin_n) as f32;

    let mut areas: Vec<OsmArea> = Vec::new();
    let mut lines: Vec<OsmLine> = Vec::new();
    let mut tree_rows: Vec<Vec<[f32; 2]>> = Vec::new();

    // Precompute CityGML 3D bridge deck polygons (with AABBs) for masking & bridge deck baking.
    struct CityBridgePoly {
        ring: Vec<[f32; 2]>,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
    }
    let city_bridges: Vec<CityBridgePoly> = city_manifest
        .bridge_footprints
        .iter()
        .filter_map(|ring| {
            if ring.len() < 3 {
                return None;
            }
            let (min_x, max_x, min_y, max_y) = aabb_of_pts(ring)?;
            Some(CityBridgePoly {
                ring: ring.clone(),
                min_x,
                max_x,
                min_y,
                max_y,
            })
        })
        .collect();

    // Collect OSM node IDs belonging to bridge ways so topologically connected approach roads
    // (which share an abutment node with the bridge way, unlike grade-separated underpasses)
    // render seamlessly across both abutments of 3D bridge decks.
    let is_transport = |lk: LineKind| {
        !matches!(
            lk,
            LineKind::WaterwayRiver
                | LineKind::WaterwayCanal
                | LineKind::WaterwayStream
                | LineKind::TreeRow
        )
    };
    let mut bridge_nodes: HashSet<i64> = HashSet::new();
    for w in &p2.ways {
        if w.is_bridge && w.line_kind.is_some_and(is_transport) {
            bridge_nodes.extend(&w.refs);
        }
    }
    // Propagate 1 hop through short (< 25 m) abutment transition segments (e.g. crosswalk splits)
    let mut approach_nodes: HashSet<i64> = bridge_nodes.clone();
    for w in &p2.ways {
        if w.is_bridge || !w.line_kind.is_some_and(is_transport) {
            continue;
        }
        if w.refs.iter().any(|nid| bridge_nodes.contains(nid)) {
            let pts = resolve_coords(&w.refs, &nodes_map);
            let total_len: f32 = pts
                .windows(2)
                .map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1]))
                .sum();
            if total_len <= 25.0 {
                approach_nodes.extend(&w.refs);
            }
        }
    }

    // Resolve multipolygon relations into OsmArea
    for mp in &multipolygons {
        let mut rings = Vec::new();
        for ring_ids in stitch_way_chains(&mp.outer_ways, &member_way_map) {
            let pts = resolve_coords(&ring_ids, &nodes_map);
            if pts.len() >= 3 {
                rings.push(pts);
            }
        }
        for ring_ids in stitch_way_chains(&mp.inner_ways, &member_way_map) {
            let pts = resolve_coords(&ring_ids, &nodes_map);
            if pts.len() >= 3 {
                rings.push(pts);
            }
        }
        if let Some((min_x, max_x, min_y, max_y)) = aabb_of_rings(&rings)
            && max_x >= clip_min_x
            && min_x <= clip_max_x
            && max_y >= clip_min_y
            && min_y <= clip_max_y
        {
            areas.push(OsmArea {
                kind: mp.kind,
                rings,
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }
    }

    // Resolve tagged ways into OsmArea / OsmLine
    for w in &p2.ways {
        let _ = w.id;
        let pts = resolve_coords(&w.refs, &nodes_map);
        if pts.len() < 2 {
            continue;
        }
        let Some((min_x, max_x, min_y, max_y)) = aabb_of_pts(&pts) else {
            continue;
        };
        if max_x < clip_min_x || min_x > clip_max_x || max_y < clip_min_y || min_y > clip_max_y {
            continue;
        }

        if let Some(ak) = w.area_kind
            && pts.len() >= 3
        {
            areas.push(OsmArea {
                kind: ak,
                rings: vec![pts.clone()],
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }

        let touches_bridge =
            w.is_bridge || w.refs.iter().any(|nid| approach_nodes.contains(nid));

        if let Some(lk) = w.line_kind {
            if lk == LineKind::TreeRow {
                tree_rows.push(pts);
            } else {
                let width_m = w.width_override.unwrap_or_else(|| default_line_width(lk));
                let on_bridge_deck = touches_bridge && is_transport(lk);
                if let Some(elk) = w.extra_line_kind {
                    lines.push(OsmLine {
                        kind: elk,
                        is_bridge: w.is_bridge,
                        on_bridge_deck: touches_bridge && is_transport(elk),
                        width_m: default_line_width(elk),
                        pts: pts.clone(),
                        min_x,
                        max_x,
                        min_y,
                        max_y,
                    });
                }
                lines.push(OsmLine {
                    kind: lk,
                    is_bridge: w.is_bridge,
                    on_bridge_deck,
                    width_m,
                    pts,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                });
            }
        }
    }

    // Expand `natural=tree_row` lines into mapped trees spaced ~9m apart.
    let mut mapped_trees = p2.trees;
    for row in &tree_rows {
        let mut accum = 0.0f32;
        for seg in row.windows(2) {
            let dx = seg[1][0] - seg[0][0];
            let dy = seg[1][1] - seg[0][1];
            let len = (dx * dx + dy * dy).sqrt();
            if len < 0.5 {
                continue;
            }
            let mut d = if accum == 0.0 { 0.0 } else { 9.0 - accum };
            while d <= len {
                let t = d / len;
                let tx = seg[0][0] + dx * t;
                let ty = seg[0][1] + dy * t;
                let seed = hash_xy(tx, ty);
                mapped_trees.push(OsmTree {
                    x: tx,
                    y: ty,
                    height_m: 8.5 + hash_to_f32(seed) * 4.5,
                    crown_radius_m: 3.0 + hash_to_f32(seed ^ 0x45d9_f3b) * 1.5,
                    is_conifer: false,
                    seed,
                });
                d += 9.0;
            }
            accum = (accum + len) % 9.0;
        }
    }

    let water_features = areas.iter().filter(|a| a.kind == AreaKind::Water).count()
        + lines
            .iter()
            .filter(|l| {
                matches!(
                    l.kind,
                    LineKind::WaterwayRiver | LineKind::WaterwayCanal | LineKind::WaterwayStream
                )
            })
            .count();
    let park_features = areas
        .iter()
        .filter(|a| {
            matches!(
                a.kind,
                AreaKind::Forest | AreaKind::Park | AreaKind::Grass | AreaKind::Cemetery
            )
        })
        .count();
    let road_ways = lines
        .iter()
        .filter(|l| {
            matches!(
                l.kind,
                LineKind::Footway
                    | LineKind::Service
                    | LineKind::Residential
                    | LineKind::Tertiary
                    | LineKind::Secondary
                    | LineKind::Primary
                    | LineKind::Motorway
            )
        })
        .count();
    let rail_ways = lines
        .iter()
        .filter(|l| matches!(l.kind, LineKind::Rail | LineKind::Tram))
        .count();

    // Bin mapped trees by chunk for fast per-chunk processing.
    let mut trees_by_chunk: HashMap<(i32, i32), Vec<OsmTree>> = HashMap::new();
    for t in &mapped_trees {
        let cx = (t.x as f64 / chunk_m).floor() as i32;
        let cy = (t.y as f64 / chunk_m).floor() as i32;
        trees_by_chunk.entry((cx, cy)).or_default().push(*t);
    }

    // Remove stale ground / bridge / foliage cache files
    for entry in fs::read_dir(cache_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if ((name.starts_with("ground_") || name.starts_with("bridge_")) && name.ends_with(".png"))
            || (name.starts_with("foliage_") && name.ends_with(".mpchunk"))
        {
            let _ = fs::remove_file(entry.path());
        }
    }

    let mut chunk_coords: Vec<(i32, i32)> = Vec::new();
    for cy in min_cy..=max_cy {
        for cx in min_cx..=max_cx {
            chunk_coords.push((cx, cy));
        }
    }

    let proj = cfg.projection();

    struct ChunkOsmOutput {
        cx: i32,
        cy: i32,
        has_bridge_chunk: bool,
        foliage_meta: Option<FoliageChunkMeta>,
        mapped_used: usize,
        procedural_used: usize,
        water_quadrants: Vec<QuadrantCoord>,
        park_quadrants: Vec<QuadrantCoord>,
    }

    let outputs: Vec<ChunkOsmOutput> = chunk_coords
        .into_par_iter()
        .map(|(cx, cy)| -> Result<ChunkOsmOutput> {
            let x0 = (cx as f64 * chunk_m) as f32;
            let y0 = (cy as f64 * chunk_m) as f32;
            let x1 = x0 + chunk_m as f32;
            let y1 = y0 + chunk_m as f32;
            let pad = 28.0f32;

            // Filter features intersecting this chunk
            let chunk_areas: Vec<&OsmArea> = areas
                .iter()
                .filter(|a| {
                    a.max_x >= x0 - pad
                        && a.min_x <= x1 + pad
                        && a.max_y >= y0 - pad
                        && a.min_y <= y1 + pad
                })
                .collect();
            let chunk_lines: Vec<&OsmLine> = lines
                .iter()
                .filter(|l| {
                    l.max_x >= x0 - pad
                        && l.min_x <= x1 + pad
                        && l.max_y >= y0 - pad
                        && l.min_y <= y1 + pad
                })
                .collect();
            let chunk_city_bridges: Vec<&[ [f32; 2] ]> = city_bridges
                .iter()
                .filter(|b| {
                    b.max_x >= x0 - pad
                        && b.min_x <= x1 + pad
                        && b.max_y >= y0 - pad
                        && b.min_y <= y1 + pad
                })
                .map(|b| b.ring.as_slice())
                .collect();

            // 1. Rasterize visual ground texture (768x768)
            let ground_pix = rasterize_ground_chunk(
                x0,
                y0,
                chunk_m as f32,
                GROUND_CHUNK_PX,
                &chunk_areas,
                &chunk_lines,
                &chunk_city_bridges,
            );
            let ground_path = cache_dir.join(format!("ground_{cx}_{cy}.png"));
            save_pixmap_png(&ground_pix, &ground_path)?;

            // 1b. Rasterize elevated 3D bridge deck texture if this chunk has any CityGML 3D bridge
            let has_bridge_chunk = !chunk_city_bridges.is_empty();
            if has_bridge_chunk {
                let bridge_pix = rasterize_bridge_chunk(
                    x0,
                    y0,
                    chunk_m as f32,
                    GROUND_CHUNK_PX,
                    &chunk_areas,
                    &chunk_lines,
                );
                let bridge_path = cache_dir.join(format!("bridge_{cx}_{cy}.png"));
                save_pixmap_png(&bridge_pix, &bridge_path)?;
            }

            // 2. Rasterize coarse 1m/px semantic mask (256x256) for trees + quadrant tags
            let mask_pix = rasterize_semantic_mask(
                x0,
                y0,
                chunk_m as f32,
                MASK_CHUNK_PX,
                &chunk_areas,
                &chunk_lines,
                &chunk_city_bridges,
            );

            // Collect quadrant water/park tags by sampling mask at ~4m stride
            let mut water_qs = HashSet::new();
            let mut park_qs = HashSet::new();
            let mdata = mask_pix.data();
            let msize = MASK_CHUNK_PX as usize;
            for py in (0..msize).step_by(4) {
                let wy = y0 as f64 + ((py as f64 + 0.5) / msize as f64) * chunk_m;
                for px in (0..msize).step_by(4) {
                    let off = (py * msize + px) * 4;
                    let r = mdata[off];
                    let g = mdata[off + 1];
                    if r > 128 || g > 128 {
                        let wx = x0 as f64 + ((px as f64 + 0.5) / msize as f64) * chunk_m;
                        let q = proj.utm_to_quadrant(UtmPoint {
                            easting: origin_e + wx,
                            northing: origin_n + wy,
                            elevation: cfg.map.origin_elevation,
                        });
                        if r > 128 {
                            water_qs.insert(q);
                        }
                        if g > 128 {
                            park_qs.insert(q);
                        }
                    }
                }
            }

            // 3. Place 3D trees (mapped OSM trees + woodland/park procedural fill)
            let empty_slice: &[OsmTree] = &[];
            let chunk_mapped = trees_by_chunk
                .get(&(cx, cy))
                .map(Vec::as_slice)
                .unwrap_or(empty_slice);

            let (final_trees, mapped_used, procedural_used) =
                build_chunk_trees(x0, y0, chunk_m as f32, &mask_pix, chunk_mapped);

            let foliage_meta = if !final_trees.is_empty() {
                let mut vertices = Vec::with_capacity(final_trees.len() * 68);
                let mut indices = Vec::with_capacity(final_trees.len() * 240);
                for tree in &final_trees {
                    let base_z = terrain
                        .as_ref()
                        .map(|t| t.sample_rel_height(tree.x as f64, tree.y as f64))
                        .unwrap_or(0.0);
                    append_tree_mesh(*tree, base_z, &mut vertices, &mut indices);
                }
                let file_name = format!("foliage_{cx}_{cy}.mpchunk");
                let file_path = cache_dir.join(&file_name);
                let vertex_count = vertices.len();
                let triangle_count = indices.len() / 3;
                let data = ChunkData {
                    cx,
                    cy,
                    vertices,
                    indices,
                };
                let file = File::create(&file_path)
                    .with_context(|| format!("failed to create {}", file_path.display()))?;
                let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), 3)?;
                bincode::serialize_into(&mut enc, &data)?;
                enc.finish()?;
                Some(FoliageChunkMeta {
                    cx,
                    cy,
                    file: file_name,
                    tree_count: final_trees.len(),
                    vertex_count,
                    triangle_count,
                })
            } else {
                None
            };

            Ok(ChunkOsmOutput {
                cx,
                cy,
                has_bridge_chunk,
                foliage_meta,
                mapped_used,
                procedural_used,
                water_quadrants: water_qs.into_iter().collect(),
                park_quadrants: park_qs.into_iter().collect(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut ground_chunks = Vec::with_capacity(outputs.len());
    let mut bridge_chunks = Vec::new();
    let mut foliage_chunks = Vec::new();
    let mut mapped_used_total = 0usize;
    let mut proc_used_total = 0usize;
    let mut water_quadrants = HashSet::new();
    let mut park_quadrants = HashSet::new();

    for out in outputs {
        ground_chunks.push([out.cx, out.cy]);
        if out.has_bridge_chunk {
            bridge_chunks.push([out.cx, out.cy]);
        }
        mapped_used_total += out.mapped_used;
        proc_used_total += out.procedural_used;
        water_quadrants.extend(out.water_quadrants);
        park_quadrants.extend(out.park_quadrants);
        if let Some(fm) = out.foliage_meta {
            foliage_chunks.push(fm);
        }
    }
    ground_chunks.sort();
    bridge_chunks.sort();
    foliage_chunks.sort_by_key(|f| (f.cx, f.cy));

    let total_trees = mapped_used_total + proc_used_total;
    let source_file = pbf_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| pbf_path.display().to_string());

    let manifest = OsmManifest {
        version: 1,
        source_file,
        origin_easting: origin_e,
        origin_northing: origin_n,
        chunk_meters: chunk_m,
        ground_chunk_px: GROUND_CHUNK_PX,
        ground_chunks: ground_chunks.clone(),
        bridge_chunks,
        foliage_chunks: foliage_chunks.clone(),
        total_trees,
        mapped_trees: mapped_used_total,
        procedural_trees: proc_used_total,
        water_features,
        park_features,
        road_ways,
        rail_ways,
    };

    let manifest_path = cache_dir.join("osm_manifest.json");
    let mf = File::create(&manifest_path)?;
    serde_json::to_writer_pretty(BufWriter::new(mf), &manifest)?;

    Ok(OsmIngestStats {
        ground_chunks: ground_chunks.len(),
        foliage_chunks: foliage_chunks.len(),
        total_trees,
        mapped_trees: mapped_used_total,
        procedural_trees: proc_used_total,
        water_features,
        park_features,
        road_ways,
        rail_ways,
        water_quadrants,
        park_quadrants,
        manifest_path,
    })
}

pub fn load_osm_manifest(cache_dir: impl AsRef<Path>) -> Result<OsmManifest> {
    let path = cache_dir.as_ref().join("osm_manifest.json");
    let file = File::open(&path)
        .with_context(|| format!("failed to open OSM manifest {}", path.display()))?;
    let manifest: OsmManifest = serde_json::from_reader(BufReader::new(file))?;
    Ok(manifest)
}

/// Load all cached OSM 3D foliage chunks whose 250 m chunk cell intersects `bounds`.
pub fn load_foliage_chunks_for_utm_bounds(
    cache_dir: impl AsRef<Path>,
    bounds: UtmBounds,
) -> Result<Vec<ChunkData>> {
    let cache_dir = cache_dir.as_ref();
    let Ok(manifest) = load_osm_manifest(cache_dir) else {
        return Ok(Vec::new());
    };
    let cm = manifest.chunk_meters;
    let oe = manifest.origin_easting;
    let on = manifest.origin_northing;

    let matching: Vec<&FoliageChunkMeta> = manifest
        .foliage_chunks
        .iter()
        .filter(|c| {
            let min_e = oe + (c.cx as f64) * cm - 12.0;
            let max_e = oe + ((c.cx + 1) as f64) * cm + 12.0;
            let min_n = on + (c.cy as f64) * cm - 12.0;
            let max_n = on + ((c.cy + 1) as f64) * cm + 12.0;
            min_e <= bounds.max_e
                && max_e >= bounds.min_e
                && min_n <= bounds.max_n
                && max_n >= bounds.min_n
        })
        .collect();

    matching
        .into_par_iter()
        .map(|meta| crate::cache::load_chunk(cache_dir, &meta.file))
        .collect()
}

/// Stitch a seamless contiguous RGBA8 ground texture covering all OSM ground chunks intersecting
/// `bounds`. Returns `(rgba_pixels, width_px, height_px, rel_min_x, rel_min_y, span_x, span_y)`.
pub fn load_ground_atlas_for_utm_bounds(
    cache_dir: impl AsRef<Path>,
    bounds: UtmBounds,
) -> Result<Option<(Vec<u8>, u32, u32, f32, f32, f32, f32)>> {
    load_chunk_atlas_for_utm_bounds(cache_dir, bounds, "ground", [210, 204, 193], false)
}

/// Stitch a seamless contiguous RGBA8 bridge-deck texture aligned to the exact same UV bounds as
/// `load_ground_atlas_for_utm_bounds`. Returns `Ok(None)` if no 3D bridge chunks intersect `bounds`.
pub fn load_bridge_atlas_for_utm_bounds(
    cache_dir: impl AsRef<Path>,
    bounds: UtmBounds,
) -> Result<Option<(Vec<u8>, u32, u32, f32, f32, f32, f32)>> {
    load_chunk_atlas_for_utm_bounds(cache_dir, bounds, "bridge", [206, 198, 184], true)
}

fn load_chunk_atlas_for_utm_bounds(
    cache_dir: impl AsRef<Path>,
    bounds: UtmBounds,
    prefix: &str,
    fallback_rgb: [u8; 3],
    use_bridge_list: bool,
) -> Result<Option<(Vec<u8>, u32, u32, f32, f32, f32, f32)>> {
    let cache_dir = cache_dir.as_ref();
    let Ok(manifest) = load_osm_manifest(cache_dir) else {
        return Ok(None);
    };
    let chunk_list = if use_bridge_list {
        &manifest.bridge_chunks
    } else {
        &manifest.ground_chunks
    };
    if chunk_list.is_empty() {
        return Ok(None);
    }

    let cm = manifest.chunk_meters;
    let oe = manifest.origin_easting;
    let on = manifest.origin_northing;
    let tile_px = manifest.ground_chunk_px;

    let min_cx = ((bounds.min_e - oe) / cm).floor() as i32;
    let max_cx = ((bounds.max_e - oe) / cm).floor() as i32;
    let min_cy = ((bounds.min_n - on) / cm).floor() as i32;
    let max_cy = ((bounds.max_n - on) / cm).floor() as i32;

    let nx = (max_cx - min_cx + 1).max(1) as u32;
    let ny = (max_cy - min_cy + 1).max(1) as u32;
    let atlas_w = nx * tile_px;
    let atlas_h = ny * tile_px;
    if atlas_w > 8192 || atlas_h > 8192 {
        return Ok(None);
    }

    let avail: HashSet<(i32, i32)> = chunk_list.iter().map(|&[cx, cy]| (cx, cy)).collect();

    let mut needed = Vec::new();
    for cy in min_cy..=max_cy {
        for cx in min_cx..=max_cx {
            if avail.contains(&(cx, cy)) {
                needed.push((cx, cy));
            }
        }
    }
    if needed.is_empty() {
        return Ok(None);
    }

    let loaded: Vec<((i32, i32), Vec<u8>)> = needed
        .into_par_iter()
        .filter_map(|(cx, cy)| {
            let p = cache_dir.join(format!("{prefix}_{cx}_{cy}.png"));
            let img = image::open(&p).ok()?.to_rgba8();
            if img.width() == tile_px && img.height() == tile_px {
                Some(((cx, cy), img.into_raw()))
            } else {
                None
            }
        })
        .collect();

    let mut atlas = vec![0u8; (atlas_w * atlas_h * 4) as usize];
    for px in atlas.chunks_exact_mut(4) {
        px[0] = fallback_rgb[0];
        px[1] = fallback_rgb[1];
        px[2] = fallback_rgb[2];
        px[3] = 255;
    }

    let row_bytes = (tile_px * 4) as usize;
    let atlas_stride = (atlas_w * 4) as usize;
    for ((cx, cy), tile_data) in loaded {
        let ox = ((cx - min_cx) as u32 * tile_px * 4) as usize;
        let oy = ((cy - min_cy) as u32 * tile_px) as usize;
        for row in 0..(tile_px as usize) {
            let src_off = row * row_bytes;
            let dst_off = (oy + row) * atlas_stride + ox;
            atlas[dst_off..dst_off + row_bytes]
                .copy_from_slice(&tile_data[src_off..src_off + row_bytes]);
        }
    }

    let rel_min_x = (min_cx as f64 * cm) as f32;
    let rel_min_y = (min_cy as f64 * cm) as f32;
    let span_x = (nx as f64 * cm) as f32;
    let span_y = (ny as f64 * cm) as f32;

    Ok(Some((
        atlas, atlas_w, atlas_h, rel_min_x, rel_min_y, span_x, span_y,
    )))
}

// ---------------- 2D RASTERIZATION (tiny-skia) ----------------

fn build_area_path(area: &OsmArea, x0: f32, y0: f32, scale: f32) -> Option<SkiaPath> {
    let mut pb = PathBuilder::new();
    for ring in &area.rings {
        if ring.len() < 3 {
            continue;
        }
        pb.move_to((ring[0][0] - x0) * scale, (ring[0][1] - y0) * scale);
        for p in &ring[1..] {
            pb.line_to((p[0] - x0) * scale, (p[1] - y0) * scale);
        }
        pb.close();
    }
    pb.finish()
}

fn build_ring_path(ring: &[[f32; 2]], x0: f32, y0: f32, scale: f32) -> Option<SkiaPath> {
    if ring.len() < 3 {
        return None;
    }
    let mut pb = PathBuilder::new();
    pb.move_to((ring[0][0] - x0) * scale, (ring[0][1] - y0) * scale);
    for p in &ring[1..] {
        pb.line_to((p[0] - x0) * scale, (p[1] - y0) * scale);
    }
    pb.close();
    pb.finish()
}

fn build_line_path(pts: &[[f32; 2]], x0: f32, y0: f32, scale: f32) -> Option<SkiaPath> {
    if pts.len() < 2 {
        return None;
    }
    let mut pb = PathBuilder::new();
    pb.move_to((pts[0][0] - x0) * scale, (pts[0][1] - y0) * scale);
    for p in &pts[1..] {
        pb.line_to((p[0] - x0) * scale, (p[1] - y0) * scale);
    }
    pb.finish()
}

fn solid_paint(r: u8, g: u8, b: u8, aa: bool) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color(Color::from_rgba8(r, g, b, 255));
    p.anti_alias = aa;
    p
}

fn round_stroke(width_px: f32) -> Stroke {
    Stroke {
        width: width_px.max(0.8),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    }
}

fn draw_transport_network(
    pix: &mut Pixmap,
    x0: f32,
    y0: f32,
    scale: f32,
    filtered: &[&OsmLine],
    bridge_style: bool,
) {
    // Footpaths & park gravel trails (bridge sidewalks on bridge_style)
    let foot_casing = solid_paint(194, 186, 172, true);
    let foot_fill = if bridge_style {
        solid_paint(216, 208, 194, true)
    } else {
        solid_paint(220, 213, 198, true)
    };
    for l in filtered.iter().filter(|l| l.kind == LineKind::Footway) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            if bridge_style {
                pix.stroke_path(
                    &path,
                    &solid_paint(176, 168, 156, true),
                    &round_stroke((l.width_m + 2.0) * scale),
                    Transform::identity(),
                    None,
                );
            } else {
                pix.stroke_path(
                    &path,
                    &foot_casing,
                    &round_stroke((l.width_m + 0.8) * scale),
                    Transform::identity(),
                    None,
                );
            }
            pix.stroke_path(
                &path,
                &foot_fill,
                &round_stroke(l.width_m * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // Railway corridors (ballast + steel rail line)
    let rail_bed = solid_paint(136, 130, 122, true);
    let rail_steel = solid_paint(82, 82, 88, true);
    for l in filtered.iter().filter(|l| l.kind == LineKind::Rail) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            let extra = if bridge_style { 2.4 } else { 0.8 };
            pix.stroke_path(
                &path,
                &rail_bed,
                &round_stroke((l.width_m + extra) * scale),
                Transform::identity(),
                None,
            );
            pix.stroke_path(
                &path,
                &rail_steel,
                &round_stroke(1.4 * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // Road sidewalk / bridge parapet casings first (so intersections merge seamlessly!)
    let road_tiers: &[(LineKind, (u8, u8, u8), (u8, u8, u8))] = &[
        (LineKind::Service, (194, 188, 178), (176, 172, 166)),
        (LineKind::Residential, (204, 198, 188), (154, 152, 148)),
        (LineKind::Tertiary, (206, 200, 190), (140, 140, 138)),
        (LineKind::Secondary, (208, 202, 192), (128, 128, 128)),
        (LineKind::Primary, (210, 204, 194), (118, 120, 122)),
        (LineKind::Motorway, (206, 200, 190), (112, 114, 118)),
    ];

    // Casing pass
    for &(kind, casing_rgb, _) in road_tiers {
        let paint = if bridge_style {
            solid_paint(194, 186, 172, true)
        } else {
            solid_paint(casing_rgb.0, casing_rgb.1, casing_rgb.2, true)
        };
        let pad_w = if bridge_style { 2.8 } else { 2.2 };
        for l in filtered.iter().filter(|l| l.kind == kind) {
            if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
                pix.stroke_path(
                    &path,
                    &paint,
                    &round_stroke((l.width_m + pad_w) * scale),
                    Transform::identity(),
                    None,
                );
            }
        }
    }

    // Asphalt fill pass (lower to higher hierarchy)
    for &(kind, _, fill_rgb) in road_tiers {
        let paint = solid_paint(fill_rgb.0, fill_rgb.1, fill_rgb.2, true);
        for l in filtered.iter().filter(|l| l.kind == kind) {
            if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
                pix.stroke_path(
                    &path,
                    &paint,
                    &round_stroke(l.width_m * scale),
                    Transform::identity(),
                    None,
                );
            }
        }
    }

    // Subtle pale center lane line on wide arterials
    let center_paint = solid_paint(176, 174, 168, true);
    for l in filtered.iter().filter(|l| {
        matches!(
            l.kind,
            LineKind::Secondary | LineKind::Primary | LineKind::Motorway
        ) && l.width_m >= 10.5
    }) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            pix.stroke_path(
                &path,
                &center_paint,
                &round_stroke(0.55 * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // Munich tram tracks on top of streets/bridges
    let tram_paint = solid_paint(96, 98, 104, true);
    for l in filtered.iter().filter(|l| l.kind == LineKind::Tram) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            pix.stroke_path(
                &path,
                &tram_paint,
                &round_stroke(0.95 * scale),
                Transform::identity(),
                None,
            );
        }
    }
}

fn rasterize_ground_chunk(
    x0: f32,
    y0: f32,
    chunk_m: f32,
    size_px: u32,
    areas: &[&OsmArea],
    lines: &[&OsmLine],
    city_bridges: &[&[[f32; 2]]],
) -> Pixmap {
    let mut pix = Pixmap::new(size_px, size_px).expect("valid chunk pixmap size");
    // Base Munich light limestone/sidewalk urban ground
    pix.fill(Color::from_rgba8(210, 204, 193, 255));
    let scale = (size_px as f32) / chunk_m;

    let fill_kind = |pix: &mut Pixmap,
                     kind: AreaKind,
                     r: u8,
                     g: u8,
                     b: u8,
                     border: Option<(u8, u8, u8, f32)>| {
        let paint = solid_paint(r, g, b, true);
        let b_paint = border.map(|(br, bg, bb, _)| solid_paint(br, bg, bb, true));
        let b_stroke = border.map(|(_, _, _, w_m)| round_stroke(w_m * scale));
        for a in areas.iter().filter(|a| a.kind == kind) {
            if let Some(path) = build_area_path(a, x0, y0, scale) {
                pix.fill_path(&path, &paint, FillRule::EvenOdd, Transform::identity(), None);
                if let (Some(bp), Some(bs)) = (&b_paint, &b_stroke) {
                    pix.stroke_path(&path, bp, bs, Transform::identity(), None);
                }
            }
        }
    };

    // 1. Parks, lawns, cemeteries, forests, railway landuse
    fill_kind(&mut pix, AreaKind::RailwayArea, 166, 158, 146, None);
    fill_kind(&mut pix, AreaKind::Park, 136, 174, 104, None);
    fill_kind(&mut pix, AreaKind::Cemetery, 132, 164, 102, None);
    fill_kind(&mut pix, AreaKind::Grass, 148, 182, 112, None);
    fill_kind(
        &mut pix,
        AreaKind::Pitch,
        152,
        186,
        116,
        Some((186, 198, 156, 0.7)),
    );
    fill_kind(&mut pix, AreaKind::Forest, 108, 144, 86, None);

    // 2. Plazas & cobblestone squares (Marienplatz, Odeonsplatz, Stachus, Viktualienmarkt)
    fill_kind(
        &mut pix,
        AreaKind::Plaza,
        222,
        214,
        198,
        Some((190, 180, 164, 1.0)),
    );

    // 3. Isar gravel bars & pebble banks
    fill_kind(
        &mut pix,
        AreaKind::GravelBank,
        218,
        212,
        194,
        Some((192, 185, 168, 0.8)),
    );

    // 4. Water (alpine turquoise Isar + Eisbach + canals)
    fill_kind(
        &mut pix,
        AreaKind::Water,
        68,
        158,
        168,
        Some((50, 126, 138, 1.4)),
    );
    let water_paint = solid_paint(68, 158, 168, true);
    let water_edge = solid_paint(50, 126, 138, true);
    for l in lines.iter().filter(|l| {
        matches!(
            l.kind,
            LineKind::WaterwayRiver | LineKind::WaterwayCanal | LineKind::WaterwayStream
        )
    }) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            pix.stroke_path(
                &path,
                &water_edge,
                &round_stroke((l.width_m + 1.4) * scale),
                Transform::identity(),
                None,
            );
            pix.stroke_path(
                &path,
                &water_paint,
                &round_stroke(l.width_m * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // 5. Surface roads & rail (non-bridge)
    let surface_lines: Vec<&OsmLine> = lines.iter().copied().filter(|l| !l.is_bridge).collect();
    draw_transport_network(&mut pix, x0, y0, scale, &surface_lines, false);

    // 6. 2D OSM bridges (only drawn OUTSIDE CityGML 3D bridge footprints, so elevated 3D bridges
    //    show clean Isar water flowing underneath them with zero ghost duplicate road on the water!)
    let bridge_lines: Vec<&OsmLine> = lines.iter().copied().filter(|l| l.is_bridge).collect();
    let has_2d_bridge = !bridge_lines.is_empty()
        || areas.iter().any(|a| a.kind == AreaKind::BridgeDeck);
    if has_2d_bridge {
        if city_bridges.is_empty() {
            fill_kind(
                &mut pix,
                AreaKind::BridgeDeck,
                206,
                198,
                184,
                Some((146, 138, 126, 1.2)),
            );
            draw_transport_network(&mut pix, x0, y0, scale, &bridge_lines, true);
        } else {
            let mut overlay = Pixmap::new(size_px, size_px).expect("valid bridge overlay pixmap");
            fill_kind(
                &mut overlay,
                AreaKind::BridgeDeck,
                206,
                198,
                184,
                Some((146, 138, 126, 1.2)),
            );
            draw_transport_network(&mut overlay, x0, y0, scale, &bridge_lines, true);

            // Punch out CityGML 3D bridge deck footprints so the ground mesh beneath a 3D bridge
            // retains pure turquoise Isar water / park paths rather than a ghost duplicate road.
            let mut clear_paint = Paint::default();
            clear_paint.set_color(Color::from_rgba8(0, 0, 0, 255));
            clear_paint.blend_mode = BlendMode::Clear;
            clear_paint.anti_alias = true;
            let clear_stroke = round_stroke(2.5 * scale);
            for ring in city_bridges {
                if let Some(path) = build_ring_path(ring, x0, y0, scale) {
                    overlay.fill_path(
                        &path,
                        &clear_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                    overlay.stroke_path(
                        &path,
                        &clear_paint,
                        &clear_stroke,
                        Transform::identity(),
                        None,
                    );
                }
            }
            pix.draw_pixmap(
                0,
                0,
                overlay.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                None,
            );
        }
    }

    pix
}

/// Rasterize the top deck surface for CityGML 3D bridges in this chunk:
/// warm Bavarian limestone deck + masonry parapet edges + bridge roads, sidewalks, lanes & trams
/// (including topologically connected approach roads so abutments join seamlessly!).
fn rasterize_bridge_chunk(
    x0: f32,
    y0: f32,
    chunk_m: f32,
    size_px: u32,
    areas: &[&OsmArea],
    lines: &[&OsmLine],
) -> Pixmap {
    let mut pix = Pixmap::new(size_px, size_px).expect("valid bridge chunk pixmap size");
    // Warm Bavarian limestone bridge deck base
    pix.fill(Color::from_rgba8(206, 198, 184, 255));
    let scale = (size_px as f32) / chunk_m;

    let deck_paint = solid_paint(210, 202, 188, true);
    let parapet_paint = solid_paint(146, 138, 126, true);
    let parapet_stroke = round_stroke(1.3 * scale);
    for a in areas.iter().filter(|a| a.kind == AreaKind::BridgeDeck) {
        if let Some(path) = build_area_path(a, x0, y0, scale) {
            pix.fill_path(
                &path,
                &deck_paint,
                FillRule::EvenOdd,
                Transform::identity(),
                None,
            );
            pix.stroke_path(
                &path,
                &parapet_paint,
                &parapet_stroke,
                Transform::identity(),
                None,
            );
        }
    }

    let deck_lines: Vec<&OsmLine> = lines
        .iter()
        .copied()
        .filter(|l| l.on_bridge_deck)
        .collect();
    draw_transport_network(&mut pix, x0, y0, scale, &deck_lines, true);

    pix
}

/// Rasterize a coarse 1 m/px semantic mask for O(1) tree clearance and quadrant tagging:
/// - R = 255: Water
/// - G = 255: Forest/Wood, G = 180: Park/Grass/Cemetery
/// - B = 255: Building / bridge footprint, B = 180: Road/Path/Rail/Plaza (no procedural trees)
fn rasterize_semantic_mask(
    x0: f32,
    y0: f32,
    chunk_m: f32,
    size_px: u32,
    areas: &[&OsmArea],
    lines: &[&OsmLine],
    city_bridges: &[&[[f32; 2]]],
) -> Pixmap {
    let mut pix = Pixmap::new(size_px, size_px).expect("valid mask pixmap size");
    pix.fill(Color::from_rgba8(0, 0, 0, 255));
    let scale = (size_px as f32) / chunk_m;

    let draw_areas = |pix: &mut Pixmap, kinds: &[AreaKind], r: u8, g: u8, b: u8| {
        let paint = solid_paint(r, g, b, false);
        for a in areas.iter().filter(|a| kinds.contains(&a.kind)) {
            if let Some(path) = build_area_path(a, x0, y0, scale) {
                pix.fill_path(&path, &paint, FillRule::EvenOdd, Transform::identity(), None);
            }
        }
    };

    // Park/grass/cemetery -> G=180
    draw_areas(
        &mut pix,
        &[AreaKind::Park, AreaKind::Grass, AreaKind::Cemetery],
        0,
        180,
        0,
    );
    // Forest/wood -> G=255
    draw_areas(&mut pix, &[AreaKind::Forest], 0, 255, 0);
    // Pitches/plazas/rail yards/gravel banks -> B=180 (blocked for trees, not water)
    draw_areas(
        &mut pix,
        &[
            AreaKind::Pitch,
            AreaKind::Plaza,
            AreaKind::RailwayArea,
            AreaKind::GravelBank,
        ],
        0,
        0,
        180,
    );
    // Water -> R=255, B=255
    draw_areas(&mut pix, &[AreaKind::Water], 255, 0, 255);

    // Linear waterways -> R=255, B=255
    let water_paint = solid_paint(255, 0, 255, false);
    for l in lines.iter().filter(|l| {
        matches!(
            l.kind,
            LineKind::WaterwayRiver | LineKind::WaterwayCanal | LineKind::WaterwayStream
        )
    }) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            pix.stroke_path(
                &path,
                &water_paint,
                &round_stroke((l.width_m + 3.0) * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // Roads/paths/rails -> B=180 (keeps procedural trees off streets & Hofgarten paths!)
    let road_paint = solid_paint(0, 0, 180, false);
    for l in lines.iter().filter(|l| {
        !matches!(
            l.kind,
            LineKind::WaterwayRiver
                | LineKind::WaterwayCanal
                | LineKind::WaterwayStream
                | LineKind::TreeRow
        )
    }) {
        if let Some(path) = build_line_path(&l.pts, x0, y0, scale) {
            pix.stroke_path(
                &path,
                &road_paint,
                &round_stroke((l.width_m + 3.5) * scale),
                Transform::identity(),
                None,
            );
        }
    }

    // Building & bridge footprints -> B=255 (blocks both mapped & procedural trees)
    draw_areas(
        &mut pix,
        &[AreaKind::BuildingMask, AreaKind::BridgeDeck],
        0,
        0,
        255,
    );
    let block_paint = solid_paint(0, 0, 255, false);
    let block_stroke = round_stroke(4.0 * scale);
    for ring in city_bridges {
        if let Some(path) = build_ring_path(ring, x0, y0, scale) {
            pix.fill_path(
                &path,
                &block_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            pix.stroke_path(
                &path,
                &block_paint,
                &block_stroke,
                Transform::identity(),
                None,
            );
        }
    }

    pix
}

fn save_pixmap_png(pix: &Pixmap, path: &Path) -> Result<()> {
    let w = pix.width();
    let h = pix.height();
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, pix.data().to_vec()).context("pixmap size mismatch")?;
    img.save(path)
        .with_context(|| format!("failed to save ground PNG {}", path.display()))?;
    Ok(())
}

// ---------------- 3D TREE PLACEMENT & LOW-POLY MESHES ----------------

fn sample_mask(mask: &Pixmap, x0: f32, y0: f32, chunk_m: f32, x: f32, y: f32) -> (u8, u8, u8) {
    let w = mask.width() as i32;
    let h = mask.height() as i32;
    let px = (((x - x0) / chunk_m) * w as f32).floor() as i32;
    let py = (((y - y0) / chunk_m) * h as f32).floor() as i32;
    if px < 0 || px >= w || py < 0 || py >= h {
        return (0, 0, 0);
    }
    let off = ((py * w + px) * 4) as usize;
    let d = mask.data();
    (d[off], d[off + 1], d[off + 2])
}

fn build_chunk_trees(
    x0: f32,
    y0: f32,
    chunk_m: f32,
    mask: &Pixmap,
    mapped: &[OsmTree],
) -> (Vec<OsmTree>, usize, usize) {
    let mut result = Vec::with_capacity(mapped.len() + 64);

    // 1. Keep mapped OSM trees (skip only if directly inside a building footprint or water)
    for &t in mapped {
        let (r, _g, b) = sample_mask(mask, x0, y0, chunk_m, t.x, t.y);
        if r > 128 || b > 220 {
            continue;
        }
        // Light deduplication against duplicate OSM nodes < 2.2m apart
        if result
            .iter()
            .any(|e: &OsmTree| (e.x - t.x).hypot(e.y - t.y) < 2.2)
        {
            continue;
        }
        result.push(t);
    }
    let mapped_used = result.len();

    // 2. Procedural canopy fill for woodland/forest (dense, ~7.5 m spacing) and sparse parks (~15 m)
    let mut procedural_used = 0usize;

    // Woodland pass (global grid aligned to world meters for zero chunk-edge clumping)
    let step_w = 7.5f32;
    let gx0 = (x0 / step_w).floor() as i32;
    let gx1 = ((x0 + chunk_m) / step_w).ceil() as i32;
    let gy0 = (y0 / step_w).floor() as i32;
    let gy1 = ((y0 + chunk_m) / step_w).ceil() as i32;

    for gy in gy0..gy1 {
        for gx in gx0..gx1 {
            let h = hash_xy(gx as f32 * step_w, gy as f32 * step_w);
            let jx = (hash_to_f32(h) - 0.5) * step_w * 0.72;
            let jy = (hash_to_f32(h ^ 0x517c_c1b7) - 0.5) * step_w * 0.72;
            let tx = (gx as f32 + 0.5) * step_w + jx;
            let ty = (gy as f32 + 0.5) * step_w + jy;
            if tx < x0 || tx >= x0 + chunk_m || ty < y0 || ty >= y0 + chunk_m {
                continue;
            }
            let (r, g, b) = sample_mask(mask, x0, y0, chunk_m, tx, ty);
            if g < 220 || r > 128 || b > 128 {
                continue;
            }
            if result
                .iter()
                .any(|e| (e.x - tx).hypot(e.y - ty) < 4.5)
            {
                continue;
            }
            let r1 = hash_to_f32(h ^ 0x9e37_79b9);
            let r2 = hash_to_f32(h ^ 0x2c1b_3c6d);
            let is_conifer = hash_to_f32(h ^ 0x7f4a_7c15) < 0.18;
            result.push(OsmTree {
                x: tx,
                y: ty,
                height_m: 9.0 + r1 * 6.5,
                crown_radius_m: 3.1 + r2 * 2.1,
                is_conifer,
                seed: h,
            });
            procedural_used += 1;
        }
    }

    // Sparse park pass (adds gentle trees only where parks have open canopy gaps > 12 m from mapped trees)
    let step_p = 15.0f32;
    let px0 = (x0 / step_p).floor() as i32;
    let px1 = ((x0 + chunk_m) / step_p).ceil() as i32;
    let py0 = (y0 / step_p).floor() as i32;
    let py1 = ((y0 + chunk_m) / step_p).ceil() as i32;

    for py in py0..py1 {
        for px in px0..px1 {
            let h = hash_xy(px as f32 * step_p + 3.1, py as f32 * step_p + 7.7);
            if hash_to_f32(h ^ 0x1337_cafe) > 0.36 {
                continue;
            }
            let jx = (hash_to_f32(h) - 0.5) * step_p * 0.65;
            let jy = (hash_to_f32(h ^ 0x517c_c1b7) - 0.5) * step_p * 0.65;
            let tx = (px as f32 + 0.5) * step_p + jx;
            let ty = (py as f32 + 0.5) * step_p + jy;
            if tx < x0 || tx >= x0 + chunk_m || ty < y0 || ty >= y0 + chunk_m {
                continue;
            }
            let (r, g, b) = sample_mask(mask, x0, y0, chunk_m, tx, ty);
            if !(140..220).contains(&g) || r > 128 || b > 128 {
                continue;
            }
            if result
                .iter()
                .any(|e| (e.x - tx).hypot(e.y - ty) < 12.0)
            {
                continue;
            }
            let r1 = hash_to_f32(h ^ 0x9e37_79b9);
            let r2 = hash_to_f32(h ^ 0x2c1b_3c6d);
            result.push(OsmTree {
                x: tx,
                y: ty,
                height_m: 8.0 + r1 * 5.0,
                crown_radius_m: 3.0 + r2 * 1.9,
                is_conifer: false,
                seed: h,
            });
            procedural_used += 1;
        }
    }

    (result, mapped_used, procedural_used)
}

/// Emit a clean low-poly 3D tree (trunk + smooth-normal multi-lobe canopy or conifer cone)
/// into `vertices` and `indices`.
fn append_tree_mesh(
    tree: OsmTree,
    base_z: f32,
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
) {
    let trunk_h = (tree.height_m * 0.34).clamp(2.0, 4.8);
    let trunk_r = (tree.crown_radius_m * 0.13).clamp(0.24, 0.55);

    // 1. 5-sided trunk prism (sinks 0.4m below terrain so sloped ground never exposes floating roots)
    append_cylinder(
        [tree.x, tree.y, base_z - 0.4],
        trunk_r,
        trunk_r * 0.72,
        trunk_h + 0.6,
        5,
        SurfaceKind::Trunk,
        0,
        tree.seed,
        vertices,
        indices,
    );

    if tree.is_conifer {
        // 2 stacked spruce cones with smooth outward normals
        let lower_z = base_z + trunk_h * 0.7;
        let total_crown = tree.height_m - trunk_h * 0.7;
        append_cone(
            [tree.x, tree.y, lower_z],
            tree.crown_radius_m * 0.92,
            total_crown * 0.68,
            7,
            SurfaceKind::Foliage,
            1,
            tree.seed,
            vertices,
            indices,
        );
        append_cone(
            [tree.x, tree.y, lower_z + total_crown * 0.36],
            tree.crown_radius_m * 0.68,
            total_crown * 0.64,
            7,
            SurfaceKind::Foliage,
            1,
            tree.seed.wrapping_add(17),
            vertices,
            indices,
        );
    } else {
        // Organic deciduous canopy: main smooth-normal UV-ellipsoid + 2 slightly offset side lobes
        let crown_r = tree.crown_radius_m;
        let crown_h = (tree.height_m - trunk_h).max(3.0);
        let cz = base_z + trunk_h + crown_h * 0.44;
        append_ellipsoid(
            [tree.x, tree.y, cz],
            crown_r,
            crown_r,
            crown_h * 0.54,
            SurfaceKind::Foliage,
            0,
            tree.seed,
            vertices,
            indices,
        );

        let a1 = hash_to_f32(tree.seed ^ 0x1234_5678) * std::f32::consts::TAU;
        let a2 = a1 + 2.2 + hash_to_f32(tree.seed ^ 0x8765_4321) * 1.4;
        let off = crown_r * 0.42;
        append_ellipsoid(
            [
                tree.x + a1.cos() * off,
                tree.y + a1.sin() * off,
                cz - crown_h * 0.08,
            ],
            crown_r * 0.72,
            crown_r * 0.72,
            crown_h * 0.40,
            SurfaceKind::Foliage,
            0,
            tree.seed,
            vertices,
            indices,
        );
        append_ellipsoid(
            [
                tree.x + a2.cos() * off * 0.9,
                tree.y + a2.sin() * off * 0.9,
                cz + crown_h * 0.06,
            ],
            crown_r * 0.64,
            crown_r * 0.64,
            crown_h * 0.38,
            SurfaceKind::Foliage,
            0,
            tree.seed,
            vertices,
            indices,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn append_cylinder(
    base: [f32; 3],
    r_bot: f32,
    r_top: f32,
    height: f32,
    sides: usize,
    kind: SurfaceKind,
    cat: u8,
    hash: u32,
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
) {
    let start = vertices.len() as u32;
    for i in 0..sides {
        let ang = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        let n = [c, s, 0.0];
        vertices.push(MeshVertex {
            pos: [base[0] + c * r_bot, base[1] + s * r_bot, base[2]],
            normal: n,
            surface_kind: kind as u8,
            building_category: cat,
            roof_type: 0,
            building_hash: hash,
        });
        vertices.push(MeshVertex {
            pos: [base[0] + c * r_top, base[1] + s * r_top, base[2] + height],
            normal: n,
            surface_kind: kind as u8,
            building_category: cat,
            roof_type: 0,
            building_hash: hash,
        });
    }
    for i in 0..sides {
        let i0 = start + (i * 2) as u32;
        let i1 = start + (((i + 1) % sides) * 2) as u32;
        indices.extend_from_slice(&[i0, i1, i1 + 1, i0, i1 + 1, i0 + 1]);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_cone(
    base: [f32; 3],
    radius: f32,
    height: f32,
    sides: usize,
    kind: SurfaceKind,
    cat: u8,
    hash: u32,
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
) {
    let start = vertices.len() as u32;
    let apex_idx = start;
    vertices.push(MeshVertex {
        pos: [base[0], base[1], base[2] + height],
        normal: [0.0, 0.0, 1.0],
        surface_kind: kind as u8,
        building_category: cat,
        roof_type: 0,
        building_hash: hash,
    });
    let slope_len = (radius * radius + height * height).sqrt().max(1e-3);
    let nz = radius / slope_len;
    let nr = height / slope_len;

    for i in 0..sides {
        let ang = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        vertices.push(MeshVertex {
            pos: [base[0] + c * radius, base[1] + s * radius, base[2]],
            normal: [c * nr, s * nr, nz],
            surface_kind: kind as u8,
            building_category: cat,
            roof_type: 0,
            building_hash: hash,
        });
    }
    for i in 0..sides {
        let a = start + 1 + i as u32;
        let b = start + 1 + ((i + 1) % sides) as u32;
        indices.extend_from_slice(&[a, b, apex_idx]);
    }
}

/// Low-poly smooth-normal ellipsoid (8 segments × 3 lat rings = 26 verts, 48 tris) so canopies
/// look rounded and avoid harsh internal facet creases in the outline resolve pass.
#[allow(clippy::too_many_arguments)]
fn append_ellipsoid(
    center: [f32; 3],
    rx: f32,
    ry: f32,
    rz: f32,
    kind: SurfaceKind,
    cat: u8,
    hash: u32,
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
) {
    let segs = 8usize;
    let rings = 3usize; // lat bands between south & north poles
    let start = vertices.len() as u32;

    // South pole (index 0)
    vertices.push(MeshVertex {
        pos: [center[0], center[1], center[2] - rz],
        normal: [0.0, 0.0, -1.0],
        surface_kind: kind as u8,
        building_category: cat,
        roof_type: 0,
        building_hash: hash,
    });

    // Intermediate latitude rings
    for r in 0..rings {
        let phi = -std::f32::consts::FRAC_PI_2
            + ((r + 1) as f32 / (rings + 1) as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..segs {
            let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let nx = cp * ct;
            let ny = cp * st;
            let nz = sp;
            vertices.push(MeshVertex {
                pos: [center[0] + rx * nx, center[1] + ry * ny, center[2] + rz * nz],
                normal: [nx, ny, nz],
                surface_kind: kind as u8,
                building_category: cat,
                roof_type: 0,
                building_hash: hash,
            });
        }
    }

    // North pole
    let north_idx = vertices.len() as u32;
    vertices.push(MeshVertex {
        pos: [center[0], center[1], center[2] + rz],
        normal: [0.0, 0.0, 1.0],
        surface_kind: kind as u8,
        building_category: cat,
        roof_type: 0,
        building_hash: hash,
    });

    // Bottom cap
    for s in 0..segs {
        let a = start + 1 + s as u32;
        let b = start + 1 + ((s + 1) % segs) as u32;
        indices.extend_from_slice(&[start, b, a]);
    }
    // Middle quads
    for r in 0..(rings - 1) {
        let row0 = start + 1 + (r * segs) as u32;
        let row1 = start + 1 + ((r + 1) * segs) as u32;
        for s in 0..segs {
            let sn = ((s + 1) % segs) as u32;
            let a = row0 + s as u32;
            let b = row0 + sn;
            let c = row1 + sn;
            let d = row1 + s as u32;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    // Top cap
    let top_row = start + 1 + ((rings - 1) * segs) as u32;
    for s in 0..segs {
        let a = top_row + s as u32;
        let b = top_row + ((s + 1) % segs) as u32;
        indices.extend_from_slice(&[a, b, north_idx]);
    }
}
