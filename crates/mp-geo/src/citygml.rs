use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};
use quick_xml::Reader;
use quick_xml::events::Event;

use crate::cache::SurfaceKind;

#[derive(Debug, Clone)]
pub struct BuildingPolygon {
    pub surface_kind: SurfaceKind,
    /// Exterior ring vertices in absolute UTM 32N + DHHN2016 meters: `[easting, northing, z]`.
    pub exterior: Vec<[f64; 3]>,
    /// Optional interior hole rings in absolute UTM meters.
    pub interiors: Vec<Vec<[f64; 3]>>,
}

#[derive(Debug, Clone)]
pub struct Building {
    pub gml_id: String,
    pub function: Option<String>,
    pub roof_type: u16,
    pub measured_height: Option<f32>,
    pub storeys_above_ground: Option<u16>,
    pub street_name: Option<String>,
    pub polygons: Vec<BuildingPolygon>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextField {
    None,
    Function,
    RoofType,
    MeasuredHeight,
    StoreysAboveGround,
    StreetName,
    PosList,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RingKind {
    None,
    Exterior,
    Interior,
}

fn local_name(raw: &[u8]) -> &[u8] {
    match raw.iter().rposition(|&b| b == b':') {
        Some(idx) => &raw[idx + 1..],
        None => raw,
    }
}

fn parse_pos_list(text: &str) -> Vec<[f64; 3]> {
    let mut vals = text
        .split_ascii_whitespace()
        .filter_map(|tok| tok.parse::<f64>().ok());
    let mut pts = Vec::new();
    while let (Some(x), Some(y), Some(z)) = (vals.next(), vals.next(), vals.next()) {
        pts.push([x, y, z]);
    }
    // Strip duplicate closing vertex of LinearRing if present.
    if pts.len() >= 2 {
        let first = pts[0];
        let last = pts[pts.len() - 1];
        if (first[0] - last[0]).abs() < 1e-6
            && (first[1] - last[1]).abs() < 1e-6
            && (first[2] - last[2]).abs() < 1e-6
        {
            pts.pop();
        }
    }
    pts
}

/// Stream-parse a Bavaria LDBV LoD2 CityGML file into a vector of `Building` records.
///
/// Only polygons inside `<bldg:boundedBy>` are extracted (skipping `<bldg:lod2Solid>` xlink
/// references to avoid duplicating geometry).
pub fn parse_citygml_file(path: impl AsRef<Path>) -> Result<Vec<Building>> {
    let path = path.as_ref();
    let file =
        File::open(path).with_context(|| format!("failed to open CityGML {}", path.display()))?;
    let mut reader = Reader::from_reader(BufReader::with_capacity(256 * 1024, file));
    reader.config_mut().trim_text(true);

    let mut buf = Vec::with_capacity(8192);
    let mut buildings = Vec::new();

    let mut current_building: Option<Building> = None;
    let mut in_bounded_by = false;
    let mut current_surface = SurfaceKind::Other;
    let mut current_polygon: Option<BuildingPolygon> = None;
    let mut ring_kind = RingKind::None;
    let mut text_field = TextField::None;
    let mut text_accum = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let qname = e.name();
                let name = local_name(qname.as_ref());
                match name {
                    b"Building" => {
                        let mut gml_id = String::new();
                        for attr in e.attributes().flatten() {
                            if local_name(attr.key.as_ref()) == b"id"
                                && let Ok(v) = attr.unescape_value()
                            {
                                gml_id = v.into_owned();
                            }
                        }
                        current_building = Some(Building {
                            gml_id,
                            function: None,
                            roof_type: 0,
                            measured_height: None,
                            storeys_above_ground: None,
                            street_name: None,
                            polygons: Vec::new(),
                        });
                    }
                    b"boundedBy" if current_building.is_some() => {
                        in_bounded_by = true;
                    }
                    b"GroundSurface" if in_bounded_by => {
                        current_surface = SurfaceKind::Ground;
                    }
                    b"WallSurface" if in_bounded_by => {
                        current_surface = SurfaceKind::Wall;
                    }
                    b"RoofSurface" if in_bounded_by => {
                        current_surface = SurfaceKind::Roof;
                    }
                    b"Polygon" if in_bounded_by => {
                        current_polygon = Some(BuildingPolygon {
                            surface_kind: current_surface,
                            exterior: Vec::new(),
                            interiors: Vec::new(),
                        });
                    }
                    b"exterior" if current_polygon.is_some() => {
                        ring_kind = RingKind::Exterior;
                    }
                    b"interior" if current_polygon.is_some() => {
                        ring_kind = RingKind::Interior;
                    }
                    b"posList" if current_polygon.is_some() && ring_kind != RingKind::None => {
                        text_field = TextField::PosList;
                        text_accum.clear();
                    }
                    b"function" if current_building.is_some() && !in_bounded_by => {
                        text_field = TextField::Function;
                        text_accum.clear();
                    }
                    b"roofType" if current_building.is_some() && !in_bounded_by => {
                        text_field = TextField::RoofType;
                        text_accum.clear();
                    }
                    b"measuredHeight" if current_building.is_some() && !in_bounded_by => {
                        text_field = TextField::MeasuredHeight;
                        text_accum.clear();
                    }
                    b"storeysAboveGround" if current_building.is_some() && !in_bounded_by => {
                        text_field = TextField::StoreysAboveGround;
                        text_accum.clear();
                    }
                    b"ThoroughfareName" if current_building.is_some() => {
                        text_field = TextField::StreetName;
                        text_accum.clear();
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(e)) if text_field != TextField::None => {
                if let Ok(t) = e.unescape() {
                    if !text_accum.is_empty() {
                        text_accum.push(' ');
                    }
                    text_accum.push_str(&t);
                }
            }
            Ok(Event::End(e)) => {
                let qname = e.name();
                let name = local_name(qname.as_ref());
                match name {
                    b"posList" if text_field == TextField::PosList => {
                        if let Some(poly) = current_polygon.as_mut() {
                            let ring = parse_pos_list(&text_accum);
                            if ring.len() >= 3 {
                                match ring_kind {
                                    RingKind::Exterior => poly.exterior = ring,
                                    RingKind::Interior => poly.interiors.push(ring),
                                    RingKind::None => {}
                                }
                            }
                        }
                        text_field = TextField::None;
                        text_accum.clear();
                    }
                    b"exterior" | b"interior" if current_polygon.is_some() => {
                        ring_kind = RingKind::None;
                    }
                    b"Polygon" if in_bounded_by => {
                        if let (Some(bldg), Some(poly)) =
                            (current_building.as_mut(), current_polygon.take())
                            && poly.exterior.len() >= 3
                        {
                            bldg.polygons.push(poly);
                        }
                        ring_kind = RingKind::None;
                    }
                    b"GroundSurface" | b"WallSurface" | b"RoofSurface" if in_bounded_by => {
                        current_surface = SurfaceKind::Other;
                    }
                    b"boundedBy" if in_bounded_by => {
                        in_bounded_by = false;
                        current_surface = SurfaceKind::Other;
                    }
                    b"function" if text_field == TextField::Function => {
                        if let Some(bldg) = current_building.as_mut() {
                            let trimmed = text_accum.trim();
                            if !trimmed.is_empty() {
                                bldg.function = Some(trimmed.to_string());
                            }
                        }
                        text_field = TextField::None;
                    }
                    b"roofType" if text_field == TextField::RoofType => {
                        if let Some(bldg) = current_building.as_mut()
                            && let Ok(code) = text_accum.trim().parse::<u16>()
                        {
                            bldg.roof_type = code;
                        }
                        text_field = TextField::None;
                    }
                    b"measuredHeight" if text_field == TextField::MeasuredHeight => {
                        if let Some(bldg) = current_building.as_mut()
                            && let Ok(h) = text_accum.trim().parse::<f32>()
                        {
                            bldg.measured_height = Some(h);
                        }
                        text_field = TextField::None;
                    }
                    b"storeysAboveGround" if text_field == TextField::StoreysAboveGround => {
                        if let Some(bldg) = current_building.as_mut()
                            && let Ok(s) = text_accum.trim().parse::<u16>()
                        {
                            bldg.storeys_above_ground = Some(s);
                        }
                        text_field = TextField::None;
                    }
                    b"ThoroughfareName" if text_field == TextField::StreetName => {
                        if let Some(bldg) = current_building.as_mut()
                            && bldg.street_name.is_none()
                        {
                            let trimmed = text_accum.trim();
                            if !trimmed.is_empty() {
                                bldg.street_name = Some(trimmed.to_string());
                            }
                        }
                        text_field = TextField::None;
                    }
                    b"Building" => {
                        if let Some(bldg) = current_building.take()
                            && !bldg.polygons.is_empty()
                        {
                            buildings.push(bldg);
                        }
                        in_bounded_by = false;
                        current_polygon = None;
                        ring_kind = RingKind::None;
                        text_field = TextField::None;
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(anyhow::anyhow!(
                    "XML parse error in {} at byte {}: {}",
                    path.display(),
                    reader.error_position(),
                    err
                ));
            }
            _ => {}
        }
        buf.clear();
    }

    Ok(buildings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pos_list_and_strips_closing_vertex() {
        let pts = parse_pos_list("0 0 10  10 0 10  10 10 10  0 10 10  0 0 10");
        assert_eq!(pts.len(), 4);
        assert_eq!(pts[0], [0.0, 0.0, 10.0]);
        assert_eq!(pts[3], [0.0, 10.0, 10.0]);
    }
}
