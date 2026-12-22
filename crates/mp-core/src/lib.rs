pub mod config;
pub mod coords;
pub mod db;
pub mod dzi;
pub mod rules;

pub use config::MunichConfig;
pub use coords::{IsoProjection, QuadrantCoord, UtmBounds, UtmPoint, Vec2, Vec3};
pub use db::{Database, QuadrantRecord, QuadrantStatus, StatusCounts};
pub use dzi::{
    DziExportStats, DziOptions, GridBounds, MapMeta, ViewerLandmark, build_map_meta,
    export_dzi_from_quadrants_dir, export_dzi_pyramid, stitch_quadrants_dir,
};
pub use rules::{GenerationStep, LegalityCheck, SelectionKind, plan_rect, validate_selection};
