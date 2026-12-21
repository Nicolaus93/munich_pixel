use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::config::LandmarkConfig;
use crate::coords::QuadrantCoord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuadrantStatus {
    Empty,
    Rendered,
    Generated,
    Flagged,
    Starred,
    Locked,
}

impl QuadrantStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Rendered => "rendered",
            Self::Generated => "generated",
            Self::Flagged => "flagged",
            Self::Starred => "starred",
            Self::Locked => "locked",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "rendered" => Self::Rendered,
            "generated" => Self::Generated,
            "flagged" => Self::Flagged,
            "starred" => Self::Starred,
            "locked" => Self::Locked,
            _ => Self::Empty,
        }
    }

    /// Returns true if this quadrant already holds generated pixel art.
    pub fn is_generated(self) -> bool {
        matches!(
            self,
            Self::Generated | Self::Flagged | Self::Starred | Self::Locked
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuadrantRecord {
    pub qx: i32,
    pub qy: i32,
    pub status: QuadrantStatus,
    pub center_easting: f64,
    pub center_northing: f64,
    pub render_path: Option<String>,
    pub generation_path: Option<String>,
    pub has_water: bool,
    pub has_park: bool,
    pub is_landmark: bool,
    pub prompt_extra: Option<String>,
    pub negative_prompt: Option<String>,
    pub model_id: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct StatusCounts {
    pub total: usize,
    pub empty: usize,
    pub rendered: usize,
    pub generated: usize,
    pub flagged: usize,
    pub starred: usize,
    pub locked: usize,
}

pub struct Database {
    conn: Connection,
}

impl Database {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite database at {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let db = Self { conn };
        db.migrate()?;
        Ok(db)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let db = Self { conn };
        db.migrate()?;
        Ok(db)
    }

    fn migrate(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS quadrants (
                qx              INTEGER NOT NULL,
                qy              INTEGER NOT NULL,
                status          TEXT NOT NULL DEFAULT 'empty',
                center_easting  REAL NOT NULL,
                center_northing REAL NOT NULL,
                render_path     TEXT,
                generation_path TEXT,
                has_water       INTEGER NOT NULL DEFAULT 0,
                has_park        INTEGER NOT NULL DEFAULT 0,
                is_landmark     INTEGER NOT NULL DEFAULT 0,
                prompt_extra    TEXT,
                negative_prompt TEXT,
                model_id        TEXT,
                notes           TEXT,
                created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (qx, qy)
            );

            CREATE INDEX IF NOT EXISTS idx_quadrants_status ON quadrants(status);

            CREATE TABLE IF NOT EXISTS landmarks (
                id       TEXT PRIMARY KEY,
                name     TEXT NOT NULL,
                easting  REAL NOT NULL,
                northing REAL NOT NULL,
                qx       INTEGER NOT NULL,
                qy       INTEGER NOT NULL,
                anchor   INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS generation_jobs (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                window_qx    INTEGER NOT NULL,
                window_qy    INTEGER NOT NULL,
                targets_json TEXT NOT NULL,
                model_id     TEXT,
                status       TEXT NOT NULL DEFAULT 'queued',
                attempts     INTEGER NOT NULL DEFAULT 0,
                last_error   TEXT,
                created_at   TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_jobs_status ON generation_jobs(status);
            "#,
        )?;
        Ok(())
    }

    /// Insert quadrant rows if they do not already exist (idempotent). Returns number inserted.
    pub fn ensure_quadrants(&mut self, rows: &[(QuadrantCoord, f64, f64)]) -> Result<usize> {
        let tx = self.conn.transaction()?;
        let mut inserted = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO quadrants (qx, qy, center_easting, center_northing)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for &(q, e, n) in rows {
                inserted += stmt.execute(params![q.qx, q.qy, e, n])?;
            }
        }
        tx.commit()?;
        Ok(inserted)
    }

    pub fn upsert_landmark(&self, lm: &LandmarkConfig, q: QuadrantCoord) -> Result<()> {
        self.conn.execute(
            "INSERT INTO landmarks (id, name, easting, northing, qx, qy, anchor)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                easting = excluded.easting,
                northing = excluded.northing,
                qx = excluded.qx,
                qy = excluded.qy,
                anchor = excluded.anchor",
            params![
                lm.id,
                lm.name,
                lm.easting,
                lm.northing,
                q.qx,
                q.qy,
                if lm.anchor { 1 } else { 0 }
            ],
        )?;
        // Also tag the corresponding quadrant if present.
        self.conn.execute(
            "UPDATE quadrants SET is_landmark = 1, updated_at = datetime('now')
             WHERE qx = ?1 AND qy = ?2",
            params![q.qx, q.qy],
        )?;
        Ok(())
    }

    pub fn get_quadrant(&self, q: QuadrantCoord) -> Result<Option<QuadrantRecord>> {
        let rec = self
            .conn
            .query_row(
                "SELECT qx, qy, status, center_easting, center_northing,
                        render_path, generation_path, has_water, has_park, is_landmark,
                        prompt_extra, negative_prompt, model_id, notes
                 FROM quadrants WHERE qx = ?1 AND qy = ?2",
                params![q.qx, q.qy],
                |row| {
                    Ok(QuadrantRecord {
                        qx: row.get(0)?,
                        qy: row.get(1)?,
                        status: QuadrantStatus::from_str(&row.get::<_, String>(2)?),
                        center_easting: row.get(3)?,
                        center_northing: row.get(4)?,
                        render_path: row.get(5)?,
                        generation_path: row.get(6)?,
                        has_water: row.get::<_, i32>(7)? != 0,
                        has_park: row.get::<_, i32>(8)? != 0,
                        is_landmark: row.get::<_, i32>(9)? != 0,
                        prompt_extra: row.get(10)?,
                        negative_prompt: row.get(11)?,
                        model_id: row.get(12)?,
                        notes: row.get(13)?,
                    })
                },
            )
            .optional()?;
        Ok(rec)
    }

    pub fn set_quadrant_status(&self, q: QuadrantCoord, status: QuadrantStatus) -> Result<usize> {
        let n = self.conn.execute(
            "UPDATE quadrants SET status = ?1, updated_at = datetime('now')
             WHERE qx = ?2 AND qy = ?3",
            params![status.as_str(), q.qx, q.qy],
        )?;
        Ok(n)
    }

    pub fn set_render_path(&self, q: QuadrantCoord, path: &str) -> Result<usize> {
        let n = self.conn.execute(
            "UPDATE quadrants
             SET render_path = ?1,
                 status = CASE WHEN status = 'empty' THEN 'rendered' ELSE status END,
                 updated_at = datetime('now')
             WHERE qx = ?2 AND qy = ?3",
            params![path, q.qx, q.qy],
        )?;
        Ok(n)
    }

    /// Update `has_water` and `has_park` semantic tags for existing quadrants in a single transaction.
    pub fn set_quadrant_tags(
        &mut self,
        water: &HashSet<QuadrantCoord>,
        park: &HashSet<QuadrantCoord>,
    ) -> Result<(usize, usize)> {
        let tx = self.conn.transaction()?;
        tx.execute("UPDATE quadrants SET has_water = 0, has_park = 0", [])?;
        let mut water_n = 0usize;
        let mut park_n = 0usize;
        {
            let mut stmt_w = tx.prepare(
                "UPDATE quadrants SET has_water = 1, updated_at = datetime('now')
                 WHERE qx = ?1 AND qy = ?2",
            )?;
            for &q in water {
                water_n += stmt_w.execute(params![q.qx, q.qy])?;
            }
            let mut stmt_p = tx.prepare(
                "UPDATE quadrants SET has_park = 1, updated_at = datetime('now')
                 WHERE qx = ?1 AND qy = ?2",
            )?;
            for &q in park {
                park_n += stmt_p.execute(params![q.qx, q.qy])?;
            }
        }
        tx.commit()?;
        Ok((water_n, park_n))
    }

    pub fn generated_set(&self) -> Result<HashSet<QuadrantCoord>> {
        let mut stmt = self.conn.prepare(
            "SELECT qx, qy FROM quadrants
             WHERE status IN ('generated', 'flagged', 'starred', 'locked')",
        )?;
        let rows = stmt.query_map([], |r| Ok(QuadrantCoord::new(r.get(0)?, r.get(1)?)))?;
        let mut set = HashSet::new();
        for row in rows {
            set.insert(row?);
        }
        Ok(set)
    }

    pub fn status_counts(&self) -> Result<StatusCounts> {
        let mut stmt = self
            .conn
            .prepare("SELECT status, COUNT(*) FROM quadrants GROUP BY status")?;
        let mut counts = StatusCounts::default();
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, usize>(1)?)))?;
        for row in rows {
            let (status, n) = row?;
            counts.total += n;
            match QuadrantStatus::from_str(&status) {
                QuadrantStatus::Empty => counts.empty += n,
                QuadrantStatus::Rendered => counts.rendered += n,
                QuadrantStatus::Generated => counts.generated += n,
                QuadrantStatus::Flagged => counts.flagged += n,
                QuadrantStatus::Starred => counts.starred += n,
                QuadrantStatus::Locked => counts.locked += n,
            }
        }
        Ok(counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_roundtrip_and_status_counts() {
        let mut db = Database::open_in_memory().unwrap();
        let n = db
            .ensure_quadrants(&[
                (QuadrantCoord::new(0, 0), 691603.2, 5334752.7),
                (QuadrantCoord::new(1, 0), 691716.3, 5334639.6),
            ])
            .unwrap();
        assert_eq!(n, 2);

        // Second call is idempotent
        assert_eq!(
            db.ensure_quadrants(&[(QuadrantCoord::new(0, 0), 691603.2, 5334752.7)])
                .unwrap(),
            0
        );

        db.set_render_path(QuadrantCoord::new(0, 0), "renders/0_0.png")
            .unwrap();
        db.set_quadrant_status(QuadrantCoord::new(1, 0), QuadrantStatus::Locked)
            .unwrap();

        let counts = db.status_counts().unwrap();
        assert_eq!(counts.total, 2);
        assert_eq!(counts.rendered, 1);
        assert_eq!(counts.locked, 1);

        let generated = db.generated_set().unwrap();
        assert_eq!(generated.len(), 1);
        assert!(generated.contains(&QuadrantCoord::new(1, 0)));
    }
}
