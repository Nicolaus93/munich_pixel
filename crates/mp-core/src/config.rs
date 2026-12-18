use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::coords::{IsoProjection, UtmBounds};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MunichConfig {
    pub map: MapConfig,
    pub camera: CameraConfig,
    pub grid: GridConfig,
    pub paths: PathsConfig,
    pub pilot_bounds: PilotBoundsConfig,
    #[serde(default)]
    pub landmarks: Vec<LandmarkConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapConfig {
    pub name: String,
    pub crs: String,
    pub origin_easting: f64,
    pub origin_northing: f64,
    pub origin_elevation: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraConfig {
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridConfig {
    pub quadrant_px: u32,
    pub quadrant_meters: f64,
    pub chunk_meters: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathsConfig {
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub renders_dir: PathBuf,
    pub generations_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub dzi_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotBoundsConfig {
    pub min_easting: f64,
    pub max_easting: f64,
    pub min_northing: f64,
    pub max_northing: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandmarkConfig {
    pub id: String,
    pub name: String,
    pub easting: f64,
    pub northing: f64,
    #[serde(default)]
    pub anchor: bool,
}

impl MunichConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn projection(&self) -> IsoProjection {
        IsoProjection::new(
            self.map.origin_easting,
            self.map.origin_northing,
            self.map.origin_elevation,
            self.camera.azimuth_deg,
            self.camera.elevation_deg,
            self.grid.quadrant_meters,
            self.grid.quadrant_px,
        )
    }

    pub fn pilot_utm_bounds(&self) -> UtmBounds {
        UtmBounds {
            min_e: self.pilot_bounds.min_easting,
            max_e: self.pilot_bounds.max_easting,
            min_n: self.pilot_bounds.min_northing,
            max_n: self.pilot_bounds.max_northing,
        }
    }

    pub fn ensure_data_dirs(&self, root: impl AsRef<Path>) -> Result<()> {
        let root = root.as_ref();
        if let Some(parent) = root.join(&self.paths.db_path).parent() {
            fs::create_dir_all(parent)?;
        }
        for dir in [
            &self.paths.cache_dir,
            &self.paths.renders_dir,
            &self.paths.generations_dir,
            &self.paths.datasets_dir,
            &self.paths.dzi_dir,
        ] {
            fs::create_dir_all(root.join(dir))?;
        }
        Ok(())
    }
}
