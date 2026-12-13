use std::collections::HashSet;

use parry3d_f64::math::Vector;

use crate::{
    mesh::MeshBuffers,
    metrics::Buffers,
    refine::{self, StepVertex},
    simplify,
};

/// Back off the fitted displacement if either diagonal of a quad would
/// acquire a flipped or nearly collapsed triangle.
pub(crate) fn guard_quads(
    mesh: Buffers<'_>,
    fitted: &[f32],
) -> Result<(Vec<f32>, f64), &'static str> {
    let (positions, corners, offsets) = mesh;
    crate::mesh::validate_surface(positions, corners, offsets)?;
    if offsets.windows(2).any(|p| p[1] - p[0] != 4)
        || fitted.len() != positions.len()
        || fitted.iter().any(|v| !v.is_finite())
    {
        return Err("Подгонка должна сохранять все вершины и четырёхугольники.");
    }
    let normals = |points: &[f32], face: &[i32; 4]| {
        let p =
            face.map(|i| Vector::from_array(points.as_chunks::<3>().0[i as usize].map(f64::from)));
        std::array::from_fn::<_, 4, _>(|i| (p[(i + 1) % 4] - p[i]).cross(p[(i + 2) % 4] - p[i]))
    };
    let faces = corners.as_chunks::<4>().0;
    let original: Vec<_> = faces.iter().map(|f| normals(positions, f)).collect();
    for scale in [1.0, 0.5, 0.25, 0.125] {
        let candidate: Vec<_> = positions
            .iter()
            .zip(fitted)
            .map(|(&a, &b)| (f64::from(a) + scale * (f64::from(b) - f64::from(a))) as f32)
            .collect();
        if faces.iter().zip(&original).all(|(f, old)| {
            normals(&candidate, f)
                .into_iter()
                .zip(old)
                .all(|(n, &old)| {
                    old.length_squared() == 0.0 || n.dot(old) >= 0.1 * old.length_squared()
                })
        }) {
            return Ok((candidate, scale));
        }
    }
    Ok((positions.to_vec(), 0.0))
}

pub(crate) type Layer = (Vec<Vec<f32>>, Vec<f32>);

fn validate(layers: &[Layer]) -> Result<(), &'static str> {
    let dimensions = [(14, 32), (64, 32), (32, 1)];
    if layers.len() != dimensions.len()
        || layers
            .iter()
            .zip(dimensions)
            .any(|((w, b), (input, output))| {
                w.len() != input
                    || b.len() != output
                    || w.iter().any(|r| r.len() != output)
                    || w.iter()
                        .flatten()
                        .chain(b)
                        .any(|x| !x.is_finite() || x.abs() > 1e6)
            })
    {
        return Err("Некорректные параметры GNN.");
    }
    Ok(())
}

fn graph(corners: &[i32], n: usize) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); n];
    for &[a, b, c] in corners.as_chunks::<3>().0 {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            neighbors[u as usize].push(v as usize);
            neighbors[v as usize].push(u as usize);
        }
    }
    for row in &mut neighbors {
        row.sort_unstable();
        row.dedup();
    }
    neighbors
}

fn layer<const N: usize>(x: &[[f32; N]], graph: &[Vec<usize>], (w, b): &Layer) -> Vec<[f32; 32]> {
    x.iter()
        .zip(graph)
        .map(|(row, neighbors)| {
            let mut mean = [0.0; N];
            for &idx in neighbors {
                for (s, v) in mean.iter_mut().zip(x[idx]) {
                    *s += v;
                }
            }
            mean.iter_mut()
                .for_each(|s| *s /= neighbors.len().max(1) as f32);
            let mut out: [f32; 32] = b.as_slice().try_into().expect("validated width");
            for (&value, weights) in row.iter().chain(&mean).zip(w) {
                for (s, &weight) in out.iter_mut().zip(weights) {
                    *s += value * weight;
                }
            }
            out.map(|v| v.max(0.0))
        })
        .collect()
}

fn gains(rows: &[StepVertex], graph: &[Vec<usize>], layers: &[Layer]) -> Vec<f64> {
    let x: Vec<[f32; 7]> = rows.iter().map(|r| std::array::from_fn(|i| r[i])).collect();
    let hidden = layer(&x, graph, &layers[0]);
    let hidden = layer(&hidden, graph, &layers[1]);
    let (weights, bias) = &layers[2];
    hidden
        .into_iter()
        .map(|row| {
            let output = row
                .into_iter()
                .zip(weights)
                .fold(bias[0], |sum, (v, w)| sum + v * w[0]);
            f64::from(0.25 + 1.5 / (1.0 + (-output.clamp(-60.0, 60.0)).exp()))
        })
        .collect()
}

pub(crate) fn fit(
    source: Buffers<'_>,
    mut lod: MeshBuffers,
    layers: Option<&[Layer]>,
) -> Result<MeshBuffers, &'static str> {
    let locks = simplify::fit_locks((&lod.0, &lod.1, &lod.2))?;
    fit_locked(source, &mut lod, &locks, layers)?;
    Ok(lod)
}

fn fit_locked(
    source: Buffers<'_>,
    lod: &mut MeshBuffers,
    locks: &[bool],
    layers: Option<&[Layer]>,
) -> Result<(), &'static str> {
    crate::mesh::validate_surface(source.0, source.1, source.2)?;
    if source.2.windows(2).any(|p| p[1] - p[0] != 3) {
        return Err("Подгонка ожидает треугольники.");
    }
    if let Some(layers) = layers {
        validate(layers)?;
        let neighbors = graph(&lod.1, locks.len());
        refine::refine_with(source.0, source.1, lod, locks, 0, &mut |rows, _| {
            Ok(gains(rows, &neighbors, layers))
        })?;
    } else {
        refine::refine(source.0, source.1, lod, locks)?;
    }
    Ok(())
}

/// Clean only the auxiliary triangle graph. Scatter fitted positions back by
/// original index; coincident but distinct quad vertices are never welded.
pub(crate) fn fit_quad_positions(
    source: Buffers<'_>,
    quads: Buffers<'_>,
    triangles: Buffers<'_>,
    layers: Option<&[Layer]>,
) -> Result<(Vec<f32>, f64), &'static str> {
    crate::mesh::validate_surface(triangles.0, triangles.1, triangles.2)?;
    if triangles.2.windows(2).any(|p| p[1] - p[0] != 3) || triangles.0 != quads.0 {
        return Err("Рабочие треугольники должны использовать вершины quad-сетки.");
    }
    let points = triangles.0.as_chunks::<3>().0;
    let mut used = vec![false; points.len()];
    let mut frozen = vec![false; points.len()];
    let mut kept = Vec::new();
    let mut seen = HashSet::new();
    for &face in triangles.1.as_chunks::<3>().0 {
        let [a, b, c] = face.map(|i| Vector::from_array(points[i as usize].map(f64::from)));
        let mut key = face;
        key.sort_unstable();
        if (b - a).cross(c - a).length_squared() == 0.0 {
            for i in face {
                frozen[i as usize] = true;
            }
            continue;
        }
        if !seen.insert(key) {
            continue;
        }
        for i in face.map(|v| v as usize) {
            used[i] = true;
        }
        kept.extend(face);
    }
    let mut ids = vec![-1; points.len()];
    let back: Vec<_> = used
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    for (j, &i) in back.iter().enumerate() {
        ids[i] = j as i32;
    }
    let mut lod: MeshBuffers = (
        back.iter().flat_map(|&i| points[i]).collect(),
        kept.iter().map(|&i| ids[i as usize]).collect(),
        (0..=kept.len() as i32).step_by(3).collect(),
    );
    let mut locks = simplify::fit_locks((&lod.0, &lod.1, &lod.2))?;
    for (lock, &i) in locks.iter_mut().zip(&back) {
        *lock |= frozen[i];
    }
    fit_locked(source, &mut lod, &locks, layers)?;
    let mut positions = quads.0.to_vec();
    for (point, i) in lod.0.as_chunks::<3>().0.iter().zip(back) {
        positions[3 * i..3 * i + 3].copy_from_slice(point);
    }
    guard_quads(quads, &positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_fit_ignores_auxiliary_duplicates_and_leaves_unused_vertices_in_place() {
        let p = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 7., 8., 9.];
        let quads = (&p[..], &[0, 1, 2, 3][..], &[0, 4][..]);
        let source = (&p[..12], &[0, 1, 2, 0, 2, 3][..], &[0, 3, 6][..]);
        let triangles = (
            &p[..],
            &[0, 1, 2, 0, 2, 3, 2, 1, 0, 4, 4, 4][..],
            &[0, 3, 6, 9, 12][..],
        );
        assert!(simplify::fit_locks(triangles).is_err());
        let (fitted, _) = fit_quad_positions(source, quads, triangles, None).unwrap();
        assert_eq!(fitted, p);
    }

    #[test]
    fn quad_guard_accepts_translation_and_damps_a_corner_flip() {
        let p = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        let input = (&p[..], &[0, 1, 2, 3][..], &[0, 4][..]);
        let translated = p.map(|x| x + 1.0);
        assert_eq!(
            guard_quads(input, &translated).unwrap(),
            (translated.to_vec(), 1.0)
        );
        let mut inverted = p;
        inverted[6] = -1.0;
        let (safe, scale) = guard_quads(input, &inverted).unwrap();
        assert_eq!(scale, 0.25);
        assert_eq!(safe[6], 0.5);
    }
}
