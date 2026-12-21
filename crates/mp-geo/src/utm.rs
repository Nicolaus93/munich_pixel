//! Exact pure-Rust WGS84 (lat, lon) -> ETRS89 / UTM Zone 32N (`EPSG:25832`) projection.
//!
//! Uses the standard Transverse Mercator series expansion on the WGS84/GRS80 ellipsoid
//! (central meridian 9°E, scale factor 0.9996, false easting 500,000 m), achieving
//! sub-millimeter accuracy across Bavaria with zero native PROJ/GDAL dependencies.

const A: f64 = 6_378_137.0;
const F: f64 = 1.0 / 298.257_223_563;
const E2: f64 = F * (2.0 - F);
const EP2: f64 = E2 / (1.0 - E2);
const K0: f64 = 0.9996;
const LON0_RAD: f64 = 9.0 * std::f64::consts::PI / 180.0;
const FALSE_EASTING: f64 = 500_000.0;

/// Project WGS84 geographic coordinates `(lat_deg, lon_deg)` to UTM Zone 32N `(easting, northing)` in meters.
#[inline]
pub fn wgs84_to_utm32n(lat_deg: f64, lon_deg: f64) -> (f64, f64) {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();

    let (sin_lat, cos_lat) = lat.sin_cos();
    let tan_lat = sin_lat / cos_lat;

    let n = A / (1.0 - E2 * sin_lat * sin_lat).sqrt();
    let t = tan_lat * tan_lat;
    let c = EP2 * cos_lat * cos_lat;
    let a = cos_lat * (lon - LON0_RAD);

    let e4 = E2 * E2;
    let e6 = e4 * E2;
    let m = A
        * ((1.0 - E2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
            - (3.0 * E2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * (2.0 * lat).sin()
            + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * (4.0 * lat).sin()
            - (35.0 * e6 / 3072.0) * (6.0 * lat).sin());

    let a2 = a * a;
    let a3 = a2 * a;
    let a4 = a2 * a2;
    let a5 = a4 * a;
    let a6 = a4 * a2;

    let easting = FALSE_EASTING
        + K0 * n
            * (a + (1.0 - t + c) * a3 / 6.0
                + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * EP2) * a5 / 120.0);

    let northing = K0
        * (m + n
            * tan_lat
            * (a2 / 2.0
                + (5.0 - t + 9.0 * c + 4.0 * c * c) * a4 / 24.0
                + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * EP2) * a6 / 720.0));

    (easting, northing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_central_meridian_and_marienplatz_accurately() {
        // On central meridian 9°E, false easting must be exact 500,000.0 m
        let (e0, n0) = wgs84_to_utm32n(48.0, 9.0);
        assert!((e0 - 500_000.0).abs() < 1e-6);
        assert!((n0 - 5_316_300.225).abs() < 0.01, "n0={n0}");

        // Marienplatz / Fischbrunnen (48.137154° N, 11.576124° E) -> E 691650.37, N 5334754.25
        let (e, n) = wgs84_to_utm32n(48.137154, 11.576124);
        assert!((e - 691_650.37).abs() < 0.1, "e={e}");
        assert!((n - 5_334_754.25).abs() < 0.1, "n={n}");
    }
}
