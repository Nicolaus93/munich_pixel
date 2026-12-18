use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    pub fn sub(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }

    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn normalize(self) -> Self {
        let len = self.length();
        if len <= 1e-12 {
            Self::new(0.0, 0.0, 1.0)
        } else {
            Self::new(self.x / len, self.y / len, self.z / len)
        }
    }
}

/// A 3D point in ETRS89 / UTM Zone 32N (meters) + DHHN2016 elevation (meters).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UtmPoint {
    pub easting: f64,
    pub northing: f64,
    pub elevation: f64,
}

/// Axis-aligned 2D bounding box in UTM 32N meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UtmBounds {
    pub min_e: f64,
    pub max_e: f64,
    pub min_n: f64,
    pub max_n: f64,
}

impl UtmBounds {
    pub fn empty() -> Self {
        Self {
            min_e: f64::INFINITY,
            max_e: f64::NEG_INFINITY,
            min_n: f64::INFINITY,
            max_n: f64::NEG_INFINITY,
        }
    }

    pub fn include_xy(&mut self, e: f64, n: f64) {
        self.min_e = self.min_e.min(e);
        self.max_e = self.max_e.max(e);
        self.min_n = self.min_n.min(n);
        self.max_n = self.max_n.max(n);
    }

    pub fn expand(self, margin_m: f64) -> Self {
        Self {
            min_e: self.min_e - margin_m,
            max_e: self.max_e + margin_m,
            min_n: self.min_n - margin_m,
            max_n: self.max_n + margin_m,
        }
    }

    pub fn intersects(self, other: Self) -> bool {
        self.min_e <= other.max_e
            && self.max_e >= other.min_e
            && self.min_n <= other.max_n
            && self.max_n >= other.min_n
    }

    pub fn contains_xy(self, e: f64, n: f64) -> bool {
        e >= self.min_e && e <= self.max_e && n >= self.min_n && n <= self.max_n
    }

    pub fn width(self) -> f64 {
        (self.max_e - self.min_e).max(0.0)
    }

    pub fn height(self) -> f64 {
        (self.max_n - self.min_n).max(0.0)
    }
}

/// Integer grid coordinate of a 512x512 px quadrant.
/// `qx` increases rightward (+u), `qy` increases downward (-v), matching image/Deep Zoom convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct QuadrantCoord {
    pub qx: i32,
    pub qy: i32,
}

impl QuadrantCoord {
    pub const fn new(qx: i32, qy: i32) -> Self {
        Self { qx, qy }
    }

    pub fn neighbors4(self) -> [Self; 4] {
        [
            Self::new(self.qx - 1, self.qy),
            Self::new(self.qx + 1, self.qy),
            Self::new(self.qx, self.qy - 1),
            Self::new(self.qx, self.qy + 1),
        ]
    }
}

/// Deterministic orthographic isometric projection anchored at a Munich UTM 32N origin.
///
/// Right-handed camera basis `(right, up, -forward)`:
/// - `right`   = (cos α, -sin α, 0)
/// - `up`      = (sin α sin β, cos α sin β, cos β)
/// - `forward` = (sin α cos β, cos α cos β, -sin β)
///
/// Quadrant `(0, 0)` is centered at screen `(u=0, v=0)` (the origin landmark).
/// Screen meters map to fractional quadrant coordinates via:
/// - `fqx = u / quadrant_meters`
/// - `fqy = -v / quadrant_meters`
/// So quadrant `(qx, qy)` spans:
/// - `u in [(qx - 0.5) * M, (qx + 0.5) * M]`
/// - `v in [-(qy + 0.5) * M, -(qy - 0.5) * M]`
#[derive(Debug, Clone, Copy)]
pub struct IsoProjection {
    pub origin_e: f64,
    pub origin_n: f64,
    pub origin_z: f64,
    pub azimuth_rad: f64,
    pub elevation_rad: f64,
    pub quadrant_meters: f64,
    pub quadrant_px: u32,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

impl IsoProjection {
    pub fn new(
        origin_e: f64,
        origin_n: f64,
        origin_z: f64,
        azimuth_deg: f64,
        elevation_deg: f64,
        quadrant_meters: f64,
        quadrant_px: u32,
    ) -> Self {
        let a = azimuth_deg.to_radians();
        let b = elevation_deg.to_radians();
        let right = Vec3::new(a.cos(), -a.sin(), 0.0);
        let up = Vec3::new(a.sin() * b.sin(), a.cos() * b.sin(), b.cos());
        let forward = Vec3::new(a.sin() * b.cos(), a.cos() * b.cos(), -b.sin());
        Self {
            origin_e,
            origin_n,
            origin_z,
            azimuth_rad: a,
            elevation_rad: b,
            quadrant_meters,
            quadrant_px,
            right,
            up,
            forward,
        }
    }

    pub fn meters_per_pixel(&self) -> f64 {
        self.quadrant_meters / (self.quadrant_px as f64)
    }

    /// Project a 3D UTM point into screen-space meters `(u, v)` and depth along `forward`.
    pub fn project_utm(&self, p: UtmPoint) -> (f64, f64, f64) {
        let rel = Vec3::new(
            p.easting - self.origin_e,
            p.northing - self.origin_n,
            p.elevation - self.origin_z,
        );
        (rel.dot(self.right), rel.dot(self.up), rel.dot(self.forward))
    }

    /// Map screen-space meters `(u, v)` back to a UTM point on the reference ground plane (`z = origin_z`).
    pub fn unproject_ground(&self, u: f64, v: f64) -> UtmPoint {
        let sin_b = self.elevation_rad.sin();
        let d = v / sin_b;
        let cos_a = self.azimuth_rad.cos();
        let sin_a = self.azimuth_rad.sin();
        let rx = u * cos_a + d * sin_a;
        let ry = -u * sin_a + d * cos_a;
        UtmPoint {
            easting: self.origin_e + rx,
            northing: self.origin_n + ry,
            elevation: self.origin_z,
        }
    }

    /// Return the integer quadrant containing the projected 3D UTM point.
    pub fn utm_to_quadrant(&self, p: UtmPoint) -> QuadrantCoord {
        let (u, v, _) = self.project_utm(p);
        let qx = (u / self.quadrant_meters + 0.5).floor() as i32;
        let qy = (-v / self.quadrant_meters + 0.5).floor() as i32;
        QuadrantCoord::new(qx, qy)
    }

    /// Return the screen-space `(min_u, max_u, min_v, max_v)` meters covered by a single quadrant.
    pub fn quadrant_screen_rect(&self, q: QuadrantCoord) -> (f64, f64, f64, f64) {
        let m = self.quadrant_meters;
        let min_u = (q.qx as f64 - 0.5) * m;
        let max_u = (q.qx as f64 + 0.5) * m;
        let min_v = -(q.qy as f64 + 0.5) * m;
        let max_v = -(q.qy as f64 - 0.5) * m;
        (min_u, max_u, min_v, max_v)
    }

    /// Return the screen-space `(min_u, max_u, min_v, max_v)` meters covered by a `2x2` tile
    /// whose top-left quadrant is `top_left = (qx, qy)`.
    pub fn tile_2x2_screen_rect(&self, top_left: QuadrantCoord) -> (f64, f64, f64, f64) {
        let m = self.quadrant_meters;
        let min_u = (top_left.qx as f64 - 0.5) * m;
        let max_u = (top_left.qx as f64 + 1.5) * m;
        let min_v = -(top_left.qy as f64 + 1.5) * m;
        let max_v = -(top_left.qy as f64 - 0.5) * m;
        (min_u, max_u, min_v, max_v)
    }

    /// Return the center of a quadrant on the reference ground plane in UTM 32N.
    pub fn quadrant_center_utm(&self, q: QuadrantCoord) -> UtmPoint {
        let u = q.qx as f64 * self.quadrant_meters;
        let v = -(q.qy as f64) * self.quadrant_meters;
        self.unproject_ground(u, v)
    }

    /// Compute the conservative UTM 2D bounding box of geometry that can project into
    /// a screen rectangle `(min_u, max_u, min_v, max_v)`, accounting for building heights
    /// in `[min_rel_z, max_rel_z]` relative to `origin_z`.
    pub fn screen_rect_utm_bounds(
        &self,
        min_u: f64,
        max_u: f64,
        min_v: f64,
        max_v: f64,
        min_rel_z: f64,
        max_rel_z: f64,
    ) -> UtmBounds {
        // Raising a point by +dz shifts its screen v by +dz * cos(elevation).
        // Therefore, a tall building whose footprint lies at lower ground v can still project up into [min_v, max_v].
        let cos_b = self.elevation_rad.cos();
        let eff_min_v = min_v - max_rel_z * cos_b;
        let eff_max_v = max_v - min_rel_z * cos_b;

        let mut bounds = UtmBounds::empty();
        for &(u, v) in &[
            (min_u, eff_min_v),
            (max_u, eff_min_v),
            (min_u, eff_max_v),
            (max_u, eff_max_v),
        ] {
            let p = self.unproject_ground(u, v);
            bounds.include_xy(p.easting, p.northing);
        }
        bounds
    }

    /// Compute all quadrants whose ground centers fall within a UTM bounding box.
    pub fn quadrants_in_utm_bounds(&self, bounds: UtmBounds) -> Vec<QuadrantCoord> {
        // Project the 4 corners of the UTM box to find the enclosing quadrant index range.
        let corners = [
            UtmPoint {
                easting: bounds.min_e,
                northing: bounds.min_n,
                elevation: self.origin_z,
            },
            UtmPoint {
                easting: bounds.max_e,
                northing: bounds.min_n,
                elevation: self.origin_z,
            },
            UtmPoint {
                easting: bounds.min_e,
                northing: bounds.max_n,
                elevation: self.origin_z,
            },
            UtmPoint {
                easting: bounds.max_e,
                northing: bounds.max_n,
                elevation: self.origin_z,
            },
        ];

        let mut min_qx = i32::MAX;
        let mut max_qx = i32::MIN;
        let mut min_qy = i32::MAX;
        let mut max_qy = i32::MIN;
        for c in corners {
            let q = self.utm_to_quadrant(c);
            min_qx = min_qx.min(q.qx);
            max_qx = max_qx.max(q.qx);
            min_qy = min_qy.min(q.qy);
            max_qy = max_qy.max(q.qy);
        }

        let mut out = Vec::new();
        for qy in min_qy..=max_qy {
            for qx in min_qx..=max_qx {
                let q = QuadrantCoord::new(qx, qy);
                let center = self.quadrant_center_utm(q);
                if bounds.contains_xy(center.easting, center.northing) {
                    out.push(q);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_proj() -> IsoProjection {
        IsoProjection::new(691603.2, 5334752.7, 515.0, 45.0, 30.0, 160.0, 512)
    }

    #[test]
    fn basis_is_orthonormal_right_handed() {
        let p = test_proj();
        assert!((p.right.length() - 1.0).abs() < 1e-12);
        assert!((p.up.length() - 1.0).abs() < 1e-12);
        assert!((p.forward.length() - 1.0).abs() < 1e-12);
        assert!(p.right.dot(p.up).abs() < 1e-12);
        assert!(p.right.dot(p.forward).abs() < 1e-12);
        assert!(p.up.dot(p.forward).abs() < 1e-12);
        // right x up = -forward
        let c = p.right.cross(p.up);
        assert!((c.x + p.forward.x).abs() < 1e-12);
        assert!((c.y + p.forward.y).abs() < 1e-12);
        assert!((c.z + p.forward.z).abs() < 1e-12);
    }

    #[test]
    fn origin_maps_to_quadrant_zero() {
        let p = test_proj();
        let origin = UtmPoint {
            easting: p.origin_e,
            northing: p.origin_n,
            elevation: p.origin_z,
        };
        assert_eq!(p.utm_to_quadrant(origin), QuadrantCoord::new(0, 0));
    }

    #[test]
    fn ground_project_unproject_roundtrip() {
        let p = test_proj();
        let pt = UtmPoint {
            easting: 691459.0,
            northing: 5334912.2,
            elevation: p.origin_z,
        };
        let (u, v, _) = p.project_utm(pt);
        let back = p.unproject_ground(u, v);
        assert!((back.easting - pt.easting).abs() < 1e-9);
        assert!((back.northing - pt.northing).abs() < 1e-9);
        assert!((back.elevation - pt.elevation).abs() < 1e-9);
    }

    #[test]
    fn two_to_one_isometric_ratio_at_30_deg() {
        let p = test_proj();
        // Move +100m East and +100m North -> purely along screen vertical (+v)
        let ne = UtmPoint {
            easting: p.origin_e + 100.0,
            northing: p.origin_n + 100.0,
            elevation: p.origin_z,
        };
        // Move +100m East and -100m North -> purely along screen horizontal (+u)
        let se = UtmPoint {
            easting: p.origin_e + 100.0,
            northing: p.origin_n - 100.0,
            elevation: p.origin_z,
        };
        let (u_ne, v_ne, _) = p.project_utm(ne);
        let (u_se, v_se, _) = p.project_utm(se);
        assert!(u_ne.abs() < 1e-9);
        assert!(v_se.abs() < 1e-9);
        // Classic 2:1 isometric pixel-art ratio: u_se / v_ne == 2.0
        assert!(((u_se / v_ne) - 2.0).abs() < 1e-9);
    }
}
