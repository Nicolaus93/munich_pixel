use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::coords::QuadrantCoord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionKind {
    /// 2x2 seed tile (4 targets, 0 context quadrants).
    Seed2x2,
    /// 1x2 vertical infill strip (2 targets, 2 horizontal context quadrants).
    Infill1x2,
    /// 2x1 horizontal infill strip (2 targets, 2 vertical context quadrants).
    Infill2x1,
    /// 1x1 corner/single infill (1 target, 3 context quadrants).
    Infill1x1,
    /// 3-quadrant L-shape infill (3 targets, 1 context quadrant).
    InfillL3,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationStep {
    /// Top-left quadrant of the 2x2 (1024x1024) model window.
    pub window_top_left: QuadrantCoord,
    /// Target quadrants inside the 2x2 window to generate.
    pub targets: Vec<QuadrantCoord>,
    /// Context quadrants inside the 2x2 window that are already generated.
    pub context: Vec<QuadrantCoord>,
    pub kind: SelectionKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LegalityCheck {
    Legal(GenerationStep),
    Illegal { reason: String },
}

/// Returns the 4 quadrants belonging to the 2x2 window anchored at `top_left`.
pub fn window_quadrants(top_left: QuadrantCoord) -> [QuadrantCoord; 4] {
    [
        QuadrantCoord::new(top_left.qx, top_left.qy),
        QuadrantCoord::new(top_left.qx + 1, top_left.qy),
        QuadrantCoord::new(top_left.qx, top_left.qy + 1),
        QuadrantCoord::new(top_left.qx + 1, top_left.qy + 1),
    ]
}

fn classify_selection(targets: &[QuadrantCoord]) -> Option<SelectionKind> {
    match targets.len() {
        1 => Some(SelectionKind::Infill1x1),
        2 => {
            let a = targets[0];
            let b = targets[1];
            let dx = (a.qx - b.qx).abs();
            let dy = (a.qy - b.qy).abs();
            if dx == 0 && dy == 1 {
                Some(SelectionKind::Infill1x2)
            } else if dx == 1 && dy == 0 {
                Some(SelectionKind::Infill2x1)
            } else {
                // Two diagonal cells are not a connected strip.
                None
            }
        }
        3 => Some(SelectionKind::InfillL3),
        4 => Some(SelectionKind::Seed2x2),
        _ => None,
    }
}

/// Validates whether generating `targets` given the set of already-`generated` quadrants
/// is strictly seam-free.
///
/// Strict seam-free invariant:
/// 1. `targets` contains 1..=4 unique, currently ungenerated quadrants forming a valid
///    connected shape inside some 2x2 window `W`.
/// 2. Every already-generated quadrant that is 4-adjacent to ANY cell in `targets` MUST lie
///    inside `W` (otherwise the model cannot see that neighbor and will create a seam).
/// 3. For infill (`targets.len() < 4`), all remaining cells of `W \ targets` must already
///    be generated (so the model gets full context inside the 2x2 window).
///    For `Seed2x2`, no cell outside `W` may be 4-adjacent to `targets`.
pub fn validate_selection(
    targets: &[QuadrantCoord],
    generated: &HashSet<QuadrantCoord>,
) -> LegalityCheck {
    if targets.is_empty() || targets.len() > 4 {
        return LegalityCheck::Illegal {
            reason: "selection must contain between 1 and 4 quadrants".into(),
        };
    }

    let mut target_set: HashSet<QuadrantCoord> = HashSet::with_capacity(targets.len());
    for &t in targets {
        if !target_set.insert(t) {
            return LegalityCheck::Illegal {
                reason: format!("duplicate quadrant ({}, {}) in selection", t.qx, t.qy),
            };
        }
        if generated.contains(&t) {
            return LegalityCheck::Illegal {
                reason: format!("quadrant ({}, {}) is already generated", t.qx, t.qy),
            };
        }
    }

    let mut sorted_targets: Vec<QuadrantCoord> = target_set.iter().copied().collect();
    sorted_targets.sort();

    let Some(kind) = classify_selection(&sorted_targets) else {
        return LegalityCheck::Illegal {
            reason: "selection must form a 2x2, 1x2, 2x1, 1x1, or 3-cell L shape".into(),
        };
    };

    let min_x = sorted_targets.iter().map(|q| q.qx).min().unwrap();
    let max_x = sorted_targets.iter().map(|q| q.qx).max().unwrap();
    let min_y = sorted_targets.iter().map(|q| q.qy).min().unwrap();
    let max_y = sorted_targets.iter().map(|q| q.qy).max().unwrap();

    if max_x - min_x > 1 || max_y - min_y > 1 {
        return LegalityCheck::Illegal {
            reason: "selection does not fit inside a 2x2 quadrant window".into(),
        };
    }

    // Enumerate all candidate 2x2 windows containing all targets.
    let mut best_window: Option<(QuadrantCoord, Vec<QuadrantCoord>)> = None;
    for wx in (max_x - 1)..=min_x {
        for wy in (max_y - 1)..=min_y {
            let tl = QuadrantCoord::new(wx, wy);
            let win = window_quadrants(tl);
            let win_set: HashSet<QuadrantCoord> = win.into_iter().collect();

            // Every non-target cell in W must already be generated for infill.
            let mut context = Vec::new();
            let mut all_context_present = true;
            for q in win {
                if !target_set.contains(&q) {
                    if generated.contains(&q) {
                        context.push(q);
                    } else {
                        all_context_present = false;
                        break;
                    }
                }
            }
            if !all_context_present {
                continue;
            }

            // Seam check: no target may be 4-adjacent to a generated cell OUTSIDE `win_set`.
            let has_external_seam = sorted_targets.iter().any(|t| {
                t.neighbors4()
                    .into_iter()
                    .any(|n| generated.contains(&n) && !win_set.contains(&n))
            });
            if has_external_seam {
                continue;
            }

            context.sort();
            best_window = Some((tl, context));
            break;
        }
        if best_window.is_some() {
            break;
        }
    }

    match best_window {
        Some((window_top_left, context)) => LegalityCheck::Legal(GenerationStep {
            window_top_left,
            targets: sorted_targets,
            context,
            kind,
        }),
        None => LegalityCheck::Illegal {
            reason: "no seam-free 2x2 window exists (would create a seam with external generated neighbors or lacks context)"
                .into(),
        },
    }
}

/// Produces a strictly seam-free generation plan covering every empty quadrant inside the
/// inclusive rectangle `[min_qx..=max_qx] x [min_qy..=max_qy]`.
///
/// Strategy:
/// 1. If the rectangle touches no generated quadrants yet (and is at least 2x2), seed a 2x2
///    block in its top-left corner `(min_qx, min_qy)`.
/// 2. Repeatedly expand with strictly legal infill steps (`1x1`, `1x2`, `2x1`) until no more
///    strictly legal steps exist inside the rectangle.
///
/// Returns `(steps, remaining_uncovered)` so callers immediately see if a complex boundary
/// leaves cells requiring manual bridge review.
pub fn plan_rect(
    min_qx: i32,
    max_qx: i32,
    min_qy: i32,
    max_qy: i32,
    initial_generated: &HashSet<QuadrantCoord>,
) -> (Vec<GenerationStep>, Vec<QuadrantCoord>) {
    let mut sim = initial_generated.clone();
    let mut steps = Vec::new();

    let mut rect_cells = Vec::new();
    for qy in min_qy..=max_qy {
        for qx in min_qx..=max_qx {
            rect_cells.push(QuadrantCoord::new(qx, qy));
        }
    }

    // Helper: try committing a candidate target list if strictly legal.
    let try_step = |targets: &[QuadrantCoord],
                    sim: &mut HashSet<QuadrantCoord>,
                    steps: &mut Vec<GenerationStep>|
     -> bool {
        if let LegalityCheck::Legal(step) = validate_selection(targets, sim) {
            for &t in &step.targets {
                sim.insert(t);
            }
            steps.push(step);
            true
        } else {
            false
        }
    };

    // Wavefront expansion loop:
    // Priority: 1x1 (3 context cells, cleanest) -> 1x2 / 2x1 (2 context cells) -> 2x2 seed.
    loop {
        let mut progressed = false;

        // Pass 1: 1x1 fills (highest context quality: 3/4 known)
        for &q in &rect_cells {
            if !sim.contains(&q) && try_step(&[q], &mut sim, &mut steps) {
                progressed = true;
            }
        }
        if progressed {
            continue;
        }

        // Pass 2: 2x1 horizontal pairs and 1x2 vertical pairs
        for &q in &rect_cells {
            if sim.contains(&q) {
                continue;
            }
            let right = QuadrantCoord::new(q.qx + 1, q.qy);
            if right.qx <= max_qx
                && !sim.contains(&right)
                && try_step(&[q, right], &mut sim, &mut steps)
            {
                progressed = true;
                break;
            }
            let down = QuadrantCoord::new(q.qx, q.qy + 1);
            if down.qy <= max_qy
                && !sim.contains(&down)
                && try_step(&[q, down], &mut sim, &mut steps)
            {
                progressed = true;
                break;
            }
        }
        if progressed {
            continue;
        }

        // Pass 3: 2x2 seed (when starting in an empty region)
        for &q in &rect_cells {
            if q.qx + 1 > max_qx || q.qy + 1 > max_qy {
                continue;
            }
            let block = window_quadrants(q);
            if block.iter().all(|c| !sim.contains(c)) && try_step(&block, &mut sim, &mut steps) {
                progressed = true;
                break;
            }
        }
        if !progressed {
            break;
        }
    }

    let remaining: Vec<QuadrantCoord> = rect_cells
        .into_iter()
        .filter(|q| !sim.contains(q))
        .collect();

    (steps, remaining)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_2x2_legal_when_isolated_and_illegal_when_touching() {
        let mut generated = HashSet::new();
        let block = window_quadrants(QuadrantCoord::new(0, 0));
        assert!(matches!(
            validate_selection(&block, &generated),
            LegalityCheck::Legal(GenerationStep {
                kind: SelectionKind::Seed2x2,
                ..
            })
        ));

        // Add an adjacent generated quadrant right next to (1, 0)
        generated.insert(QuadrantCoord::new(2, 0));
        assert!(matches!(
            validate_selection(&block, &generated),
            LegalityCheck::Illegal { .. }
        ));
    }

    #[test]
    fn infill_1x2_and_1x1_are_seam_free() {
        let mut generated: HashSet<QuadrantCoord> = window_quadrants(QuadrantCoord::new(0, 0))
            .into_iter()
            .collect();

        // Grow rightward with 1x2 column at x=2
        let col = [QuadrantCoord::new(2, 0), QuadrantCoord::new(2, 1)];
        let check = validate_selection(&col, &generated);
        match check {
            LegalityCheck::Legal(step) => {
                assert_eq!(step.kind, SelectionKind::Infill1x2);
                assert_eq!(step.window_top_left, QuadrantCoord::new(1, 0));
                assert_eq!(step.context.len(), 2);
                for t in step.targets {
                    generated.insert(t);
                }
            }
            other => panic!("expected legal 1x2 infill, got {other:?}"),
        }

        // Grow downward with 2x1 row at y=2, x=0..=1
        let row = [QuadrantCoord::new(0, 2), QuadrantCoord::new(1, 2)];
        match validate_selection(&row, &generated) {
            LegalityCheck::Legal(step) => {
                assert_eq!(step.kind, SelectionKind::Infill2x1);
                for t in step.targets {
                    generated.insert(t);
                }
            }
            other => panic!("expected legal 2x1 infill, got {other:?}"),
        }

        // Corner (2, 2) now has 3 generated neighbors inside window (1, 1) -> legal 1x1!
        let corner = [QuadrantCoord::new(2, 2)];
        match validate_selection(&corner, &generated) {
            LegalityCheck::Legal(step) => {
                assert_eq!(step.kind, SelectionKind::Infill1x1);
                assert_eq!(step.window_top_left, QuadrantCoord::new(1, 1));
                assert_eq!(step.context.len(), 3);
            }
            other => panic!("expected legal 1x1 infill, got {other:?}"),
        }
    }

    #[test]
    fn strip_planner_fills_empty_rectangle_completely_with_zero_seams() {
        let initial = HashSet::new();
        let (steps, remaining) = plan_rect(-2, 3, -1, 2, &initial);
        assert!(remaining.is_empty(), "leftover quadrants: {remaining:?}");
        assert!(!steps.is_empty());

        // Replay every step against validate_selection to prove every step is strictly legal!
        let mut sim = initial;
        for step in &steps {
            match validate_selection(&step.targets, &sim) {
                LegalityCheck::Legal(_) => {
                    for &t in &step.targets {
                        sim.insert(t);
                    }
                }
                LegalityCheck::Illegal { reason } => {
                    panic!("planner emitted illegal step {step:?}: {reason}");
                }
            }
        }
        assert_eq!(sim.len(), 6 * 4);
    }

    #[test]
    fn strip_planner_expands_outward_from_existing_anchor() {
        let initial: HashSet<QuadrantCoord> = window_quadrants(QuadrantCoord::new(0, 0))
            .into_iter()
            .collect();
        let (steps, remaining) = plan_rect(-2, 2, -2, 2, &initial);
        assert!(remaining.is_empty(), "leftover quadrants: {remaining:?}");
        // Should NOT emit any new 2x2 seeds since it can expand seamlessly from the anchor!
        assert!(steps.iter().all(|s| s.kind != SelectionKind::Seed2x2));
    }
}
