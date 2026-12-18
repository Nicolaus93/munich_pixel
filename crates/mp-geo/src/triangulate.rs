use mp_core::Vec3;

/// Computes the unit polygon normal via Newell's method (robust for non-convex 3D polygons).
pub fn newell_normal(ring: &[[f64; 3]]) -> Option<Vec3> {
    if ring.len() < 3 {
        return None;
    }
    let mut nx = 0.0;
    let mut ny = 0.0;
    let mut nz = 0.0;
    let n = ring.len();
    for i in 0..n {
        let curr = ring[i];
        let next = ring[(i + 1) % n];
        nx += (curr[1] - next[1]) * (curr[2] + next[2]);
        ny += (curr[2] - next[2]) * (curr[0] + next[0]);
        nz += (curr[0] - next[0]) * (curr[1] + next[1]);
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len <= 1e-10 {
        return None;
    }
    Some(Vec3::new(nx / len, ny / len, nz / len))
}

/// Triangulates a planar 3D polygon (with optional interior hole rings) into triangle indices
/// indexing into the returned flattened 3D vertex list, along with the polygon's unit normal.
///
/// Triangle winding is guaranteed to agree with `normal`.
pub fn triangulate_polygon_3d(
    exterior: &[[f64; 3]],
    interiors: &[Vec<[f64; 3]>],
) -> Option<(Vec<[f64; 3]>, Vec<u32>, Vec3)> {
    let normal = newell_normal(exterior)?;

    // Fast path for triangles/quads without holes.
    if interiors.is_empty() && exterior.len() == 3 {
        let mut idx = vec![0u32, 1, 2];
        ensure_winding(exterior, &mut idx, normal);
        return Some((exterior.to_vec(), idx, normal));
    }

    // Build orthonormal tangent frame `(u_axis, v_axis)` on the polygon's plane.
    let helper = if normal.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u_axis = helper.cross(normal).normalize();
    let v_axis = normal.cross(u_axis).normalize();
    let origin = exterior[0];

    let total_verts: usize = exterior.len() + interiors.iter().map(Vec::len).sum::<usize>();
    let mut all_pts = Vec::with_capacity(total_verts);
    let mut coords_2d = Vec::with_capacity(total_verts * 2);
    let mut hole_indices = Vec::with_capacity(interiors.len());

    let project = |p: [f64; 3]| -> (f64, f64) {
        let d = Vec3::new(p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]);
        (d.dot(u_axis), d.dot(v_axis))
    };

    for &p in exterior {
        all_pts.push(p);
        let (u, v) = project(p);
        coords_2d.push(u);
        coords_2d.push(v);
    }

    for hole in interiors {
        if hole.len() < 3 {
            continue;
        }
        hole_indices.push(all_pts.len());
        for &p in hole {
            all_pts.push(p);
            let (u, v) = project(p);
            coords_2d.push(u);
            coords_2d.push(v);
        }
    }

    let raw_indices = earcutr::earcut(&coords_2d, &hole_indices, 2).ok()?;
    if raw_indices.len() < 3 {
        return None;
    }

    let mut indices: Vec<u32> = raw_indices.into_iter().map(|i| i as u32).collect();
    ensure_winding(&all_pts, &mut indices, normal);

    Some((all_pts, indices, normal))
}

fn ensure_winding(pts: &[[f64; 3]], indices: &mut [u32], normal: Vec3) {
    for tri in indices.chunks_exact_mut(3) {
        let a = pts[tri[0] as usize];
        let b = pts[tri[1] as usize];
        let c = pts[tri[2] as usize];
        let ab = Vec3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let ac = Vec3::new(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
        if ab.cross(ac).dot(normal) < 0.0 {
            tri.swap(1, 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangulates_vertical_wall_quad() {
        let wall = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 0.0, 12.0],
            [0.0, 0.0, 12.0],
        ];
        let (pts, idx, n) = triangulate_polygon_3d(&wall, &[]).unwrap();
        assert_eq!(pts.len(), 4);
        assert_eq!(idx.len(), 6);
        assert!((n.y + 1.0).abs() < 1e-9);
    }

    #[test]
    fn triangulates_courtyard_polygon_with_hole() {
        let outer = [
            [0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [20.0, 20.0, 0.0],
            [0.0, 20.0, 0.0],
        ];
        let hole = vec![
            [5.0, 5.0, 0.0],
            [5.0, 15.0, 0.0],
            [15.0, 15.0, 0.0],
            [15.0, 5.0, 0.0],
        ];
        let (pts, idx, n) = triangulate_polygon_3d(&outer, &[hole]).unwrap();
        assert_eq!(pts.len(), 8);
        assert_eq!(idx.len(), 8 * 3);
        assert!((n.z - 1.0).abs() < 1e-9);
    }
}
