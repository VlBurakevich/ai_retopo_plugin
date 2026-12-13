use parry3d_f64::{
    math::Vector,
    query::{PointQuery, PointQueryWithLocation},
    shape::TriMesh,
};
use smallvec::SmallVec;

use crate::mesh::MeshBuffers;

fn points(positions: &[f32]) -> Vec<Vector> {
    positions
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| Vector::from_array(p.map(f64::from)))
        .collect()
}

fn triangles(corners: &[i32]) -> impl Iterator<Item = [u32; 3]> + '_ {
    corners
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as u32))
}

fn face_normal([a, b, c]: [Vector; 3]) -> Vector {
    (b - a).cross(c - a)
}

#[derive(Clone, Default)]
struct Fit {
    sum: Vector,
    weight: f64,
    diagonal: f64,
    residual: f64,
}

fn accumulate(fit: &mut [Fit], ids: [u32; 3], barycentric: [f64; 3], delta: Vector, area: f64) {
    for (id, w) in ids.into_iter().zip(barycentric) {
        let entry = &mut fit[id as usize];
        entry.sum += delta * (area * w);
        entry.weight += area * w;
        entry.diagonal += area * w * w;
        entry.residual += delta.length_squared() * (area * w);
    }
}

pub(crate) fn refine(
    source_positions: &[f32],
    source_corners: &[i32],
    mesh: &mut MeshBuffers,
    locked: &[bool],
) -> Result<(), &'static str> {
    refine_impl(source_positions, source_corners, mesh, locked, None)
}

pub(crate) type StepVertex = [f32; 15];
pub(crate) type Probe = ([u32; 3], [f32; 3], [f32; 3], f32);
pub(crate) type StepPolicy<'a> =
    dyn FnMut(&[StepVertex], &[Probe]) -> Result<Vec<f64>, &'static str> + 'a;

pub(crate) fn refine_with(
    source_positions: &[f32],
    source_corners: &[i32],
    mesh: &mut MeshBuffers,
    locked: &[bool],
    samples: usize,
    policy: &mut StepPolicy<'_>,
) -> Result<(), &'static str> {
    refine_impl(
        source_positions,
        source_corners,
        mesh,
        locked,
        Some((samples, policy)),
    )
}

fn refine_impl(
    source_positions: &[f32],
    source_corners: &[i32],
    mesh: &mut MeshBuffers,
    locked: &[bool],
    mut policy: Option<(usize, &mut StepPolicy<'_>)>,
) -> Result<(), &'static str> {
    let source = points(source_positions);
    let source_faces: Vec<_> = triangles(source_corners)
        .filter(|t| face_normal(t.map(|i| source[i as usize])).length_squared() > 0.0)
        .collect();
    let mut source_weights = vec![0.0; source.len()];
    for &face in &source_faces {
        let area = face_normal(face.map(|i| source[i as usize])).length() * 0.5;
        for id in face {
            source_weights[id as usize] += area / 3.0;
        }
    }
    let source = TriMesh::new(source, source_faces)
        .map_err(|_| "Не удалось построить BVH исходной сетки.")?;
    let mut vertices = points(&mesh.0);
    let initial = vertices.clone();
    let faces: Vec<_> = triangles(&mesh.1).collect();
    let mut incident = vec![SmallVec::<[usize; 8]>::new(); vertices.len()];
    let (normals, limits) = prepare(&initial, &faces, &mut incident);
    let units = source.local_aabb().extents().length();
    let area_units = units * units;
    let samples = policy.as_ref().map_or(0, |p| p.0);
    let probe_count = source.vertices().len() + 3 * faces.len();
    let stride = probe_count.div_ceil(samples.max(1)).max(1);

    // Fit in both directions: vertex samples of the dense surface and interior
    // quadrature samples of the LOD. Fixed connectivity keeps the triangle budget.
    for iteration in 0..6 {
        let target = TriMesh::new(vertices.clone(), faces.clone())
            .map_err(|_| "Не удалось построить BVH LOD.")?;
        let mut fit = vec![Fit::default(); vertices.len()];
        let mut probes = Vec::new();
        let mut record = |index: usize, ids, bary: [f64; 3], delta: Vector, area: f64| {
            if samples > 0 && index % stride == iteration % stride {
                probes.push((
                    ids,
                    bary.map(|v| v as f32),
                    (delta / units).to_array().map(|v| v as f32),
                    (area / area_units) as f32,
                ));
            }
        };
        for (index, (&p, &weight)) in source.vertices().iter().zip(&source_weights).enumerate() {
            if weight == 0.0 {
                continue;
            }
            let (projection, (face, location)) =
                target.project_local_point_and_get_location(p, false);
            if let Some(barycentric) = location.barycentric_coordinates() {
                record(
                    index,
                    faces[face as usize],
                    barycentric,
                    p - projection.point,
                    weight,
                );
                accumulate(
                    &mut fit,
                    faces[face as usize],
                    barycentric,
                    p - projection.point,
                    weight,
                );
            }
        }
        for (face_index, (&ids, &normal)) in faces.iter().zip(&normals).enumerate() {
            let [a, b, c] = ids.map(|i| vertices[i as usize]);
            for (j, bary) in [
                [2. / 3., 1. / 6., 1. / 6.],
                [1. / 6., 2. / 3., 1. / 6.],
                [1. / 6., 1. / 6., 2. / 3.],
            ]
            .into_iter()
            .enumerate()
            {
                let p = a * bary[0] + b * bary[1] + c * bary[2];
                let q = source.project_local_point(p, false).point;
                record(
                    source.vertices().len() + 3 * face_index + j,
                    ids,
                    bary,
                    q - p,
                    normal.length() / 6.0,
                );
                accumulate(&mut fit, ids, bary, q - p, normal.length() / 6.0);
            }
        }

        let gains = if let Some((_, callback)) = &mut policy {
            let rows: Vec<StepVertex> = fit
                .iter()
                .enumerate()
                .map(|(i, update)| {
                    let active = !locked[i] && update.weight > 0.0;
                    let delta = if active {
                        update.sum / update.weight
                    } else {
                        Vector::ZERO
                    };
                    let shift = vertices[i] - initial[i];
                    let limit = limits[i];
                    let scale = limit.max(f64::MIN_POSITIVE);
                    let [dx, dy, dz] = (delta / units).to_array();
                    let [sx, sy, sz] = (shift / units).to_array();
                    [
                        (delta.length() / scale).min(8.0),
                        ((update.residual / update.weight.max(f64::MIN_POSITIVE)).sqrt() / scale)
                            .min(8.0),
                        (incident[i].len() as f64).ln_1p(),
                        iteration as f64 / 5.0,
                        (shift.length() / scale).min(1.0),
                        (delta.length_squared() * update.weight
                            / update.residual.max(f64::MIN_POSITIVE))
                        .clamp(0.0, 1.0),
                        f64::from(active),
                        dx,
                        dy,
                        dz,
                        sx,
                        sy,
                        sz,
                        limit / units,
                        if active {
                            (update.weight / update.diagonal).clamp(1.0, 1.75)
                        } else {
                            1.0
                        },
                    ]
                    .map(|v| v as f32)
                })
                .collect();
            let gains = callback(&rows, &probes)?;
            if gains.len() != vertices.len()
                || gains
                    .iter()
                    .any(|g| !g.is_finite() || !(0.25..=1.75).contains(g))
            {
                return Err("Expected one bounded gain per LOD vertex");
            }
            Some(gains)
        } else {
            None
        };
        for (i, update) in fit.into_iter().enumerate() {
            if locked[i] || update.weight <= 0.0 {
                continue;
            }
            let old = vertices[i];
            let delta = update.sum / update.weight;
            let gain = gains.as_ref().map_or(1.0, |g| g[i]);
            let proposed = old + delta * gain;
            let step = (proposed - initial[i]).clamp_length_max(limits[i]);
            for alpha in [1.0, 0.5, 0.25] {
                let point = old.lerp(initial[i] + step, alpha);
                // Check the coordinates as they will actually be stored in Blender.
                let point = Vector::from_array(point.to_array().map(|v| f64::from(v as f32)));
                if !point.is_finite() {
                    continue;
                }
                vertices[i] = point;
                if incident[i].iter().all(|&f| {
                    let new = face_normal(faces[f].map(|v| vertices[v as usize]));
                    new.dot(normals[f]) >= normals[f].length_squared() * 0.1
                }) {
                    break;
                }
                vertices[i] = old;
            }
        }
    }
    for (p, xyz) in vertices.iter().zip(mesh.0.as_chunks_mut::<3>().0) {
        *xyz = p.to_array().map(|v| v as f32);
    }
    Ok(())
}

fn prepare(
    vertices: &[Vector],
    faces: &[[u32; 3]],
    incident: &mut [SmallVec<[usize; 8]>],
) -> (Vec<Vector>, Vec<f64>) {
    let mut limits = vec![f64::INFINITY; vertices.len()];
    let normals = faces
        .iter()
        .enumerate()
        .map(|(i, face)| {
            let ids = face.map(|id| id as usize);
            let p = ids.map(|id| vertices[id]);
            for j in 0..3 {
                incident[ids[j]].push(i);
                let next = (j + 1) % 3;
                let limit = p[j].distance(p[next]) * 0.35;
                for v in [ids[j], ids[next]] {
                    limits[v] = limits[v].min(limit);
                }
            }
            face_normal(p)
        })
        .collect();
    (normals, limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_moves_towards_surface_without_moving_protected_vertex() {
        let source = [0., 0., 0., 1., 0., 0., 0., 1., 0.];
        let mut mesh = (
            vec![0., 0., 0.1, 1., 0., 0.1, 0., 1., 0.1],
            vec![0, 1, 2],
            vec![0, 3],
        );
        refine(&source, &[0, 1, 2], &mut mesh, &[true, false, false]).unwrap();
        assert_eq!(&mesh.0[..3], &[0., 0., 0.1]);
        // The fixed corner remains above the plane, so the best movable
        // corners need not lie on it exactly.
        assert!(mesh.0[5].abs() < 0.06 && mesh.0[8].abs() < 0.06);
        assert_eq!(mesh.1, [0, 1, 2]);
        assert_eq!(mesh.2, [0, 3]);
    }
}
