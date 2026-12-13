use std::collections::BTreeMap;

use crate::{mesh::MeshBuffers, metrics::Buffers};
use parry3d_f64::math::Vector;

/// Greedily merge consistently wound pairs, only if either triangulation of
/// the resulting quad stays on essentially the same patch of surface.
pub(crate) fn merge(
    (positions, corners, offsets): Buffers<'_>,
) -> Result<MeshBuffers, &'static str> {
    crate::mesh::validate_surface(positions, corners, offsets)?;
    if offsets.windows(2).any(|p| p[1] - p[0] != 3) {
        return Err("Смешанный режим ожидает треугольники.");
    }
    let points = positions.as_chunks::<3>().0;
    let faces = corners.as_chunks::<3>().0;
    let mut edges = BTreeMap::new();
    for (f, t) in faces.iter().enumerate() {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let entry = edges
                .entry((a.min(b), a.max(b)))
                .or_insert((0usize, [(0, 0); 2]));
            if entry.0 < 2 {
                entry.1[entry.0] = (f, i);
            }
            entry.0 += 1;
        }
    }
    let mut candidates = Vec::new();
    for (count, [(f, i), (g, j)]) in edges.values().copied() {
        if count != 2 {
            continue;
        }
        let [a, b, c] = std::array::from_fn(|k| faces[f][(i + k) % 3]);
        let [bb, aa, d] = std::array::from_fn(|k| faces[g][(j + k) % 3]);
        if (a, b) != (aa, bb)
            || c == d
            || a == b
            || [a, b].contains(&c)
            || [a, b].contains(&d)
            || edges.contains_key(&(c.min(d), c.max(d)))
        {
            continue;
        }
        let quad = [a, d, b, c];
        let p = quad.map(|v| Vector::from_array(points[v as usize].map(f64::from)));
        let normal = (p[2] - p[0]).cross(p[3] - p[0]);
        let length = normal.length();
        let side = std::array::from_fn::<_, 4, _>(|k| p[(k + 1) % 4] - p[k]);
        let scale = side.iter().map(|v| v.length()).fold(0.0, f64::max);
        if length == 0.0 || normal.dot(p[1] - p[0]).abs() > 0.0001 * length * scale {
            continue;
        }
        let turns = std::array::from_fn::<_, 4, _>(|k| {
            let u = side[k];
            let v = side[(k + 1) % 4];
            normal.dot(u.cross(v)) / (length * u.length() * v.length())
        });
        if turns.iter().any(|&v| !v.is_finite() || v <= 0.05) {
            continue;
        }
        let score = turns.into_iter().fold(1.0, f64::min);
        candidates.push((score, f, g, quad));
    }
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut used = vec![false; faces.len()];
    let mut merged = vec![None; faces.len()];
    for (_, f, g, quad) in candidates {
        if !used[f] && !used[g] {
            used[f] = true;
            used[g] = true;
            merged[f] = Some(quad);
        }
    }
    let mut indices = Vec::with_capacity(corners.len());
    let mut starts = vec![0];
    for (i, face) in faces.iter().enumerate() {
        if let Some(quad) = merged[i] {
            indices.extend(quad);
        } else if !used[i] {
            indices.extend(face);
        } else {
            continue;
        }
        starts.push(indices.len() as i32);
    }
    Ok((positions.to_vec(), indices, starts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_a_square_but_keeps_a_fold() {
        let mut p = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        let run = |p: &[f32]| merge((p, &[0, 1, 2, 0, 2, 3], &[0, 3, 6])).unwrap();
        assert_eq!(run(&p).2, [0, 4]);
        p[11] = 0.1;
        assert_eq!(run(&p).2, [0, 3, 6]);
    }
}
