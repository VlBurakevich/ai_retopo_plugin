use std::collections::{HashMap, HashSet};

use crate::mesh::{MeshBuffers, validate_surface};
use crate::metrics::Buffers;

type Point = [f64; 3];

#[derive(Default)]
struct Cell {
    sum: Point,
    count: usize,
}

fn root(parents: &mut [usize], mut id: usize) -> usize {
    while id != parents[id] {
        parents[id] = parents[parents[id]];
        id = parents[id];
    }
    id
}

fn connected_groups(groups: &[usize], faces: &[[i32; 3]]) -> Vec<usize> {
    let mut parents: Vec<_> = (0..groups.len()).collect();
    let mut sizes = vec![1; groups.len()];
    for &face in faces {
        let [a, b, c] = face.map(|i| i as usize);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if groups[u] != groups[v] {
                continue;
            }
            let (mut u, mut v) = (root(&mut parents, u), root(&mut parents, v));
            if u == v {
                continue;
            }
            if sizes[u] < sizes[v] {
                std::mem::swap(&mut u, &mut v);
            }
            parents[v] = u;
            sizes[u] += sizes[v];
        }
    }
    (0..groups.len()).map(|i| root(&mut parents, i)).collect()
}

fn grid(
    points: &[Point],
    faces: &[[i32; 3]],
    low: Point,
    scale: f64,
    pins: &[bool],
) -> MeshBuffers {
    let mut keys = HashMap::new();
    let mut cells = Vec::<Cell>::new();
    let remap: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if pins.get(i) == Some(&true) {
                let id = cells.len();
                cells.push(Cell::default());
                return id;
            }
            let key = std::array::from_fn::<_, 3, _>(|i| ((p[i] - low[i]) * scale).floor() as u32);
            *keys.entry(key).or_insert_with(|| {
                let id = cells.len();
                cells.push(Cell::default());
                id
            })
        })
        .collect();
    // Nearby sheets with no edge path inside a cell must not be welded.
    let remap = if pins.is_empty() {
        remap
    } else {
        cells.resize_with(points.len(), Cell::default);
        connected_groups(&remap, faces)
    };
    for (p, &id) in points.iter().zip(&remap) {
        let cell = &mut cells[id];
        for (sum, &x) in cell.sum.iter_mut().zip(p) {
            *sum += x;
        }
        cell.count += 1;
    }
    let representatives: Vec<_> = cells
        .iter()
        .map(|c| {
            if c.count == 0 {
                [0.0; 3]
            } else {
                c.sum.map(|v| (v / c.count as f64) as f32)
            }
        })
        .collect();
    let mut seen = HashSet::new();
    let mut output_ids = vec![-1; cells.len()];
    let mut positions = Vec::new();
    let mut corners = Vec::new();
    for face in faces {
        let ids = face.map(|i| remap[i as usize]);
        let mut key = ids;
        key.sort_unstable();
        if key[0] == key[1] || key[1] == key[2] || seen.contains(&key) {
            continue;
        }
        let [a, b, c] = ids.map(|id| representatives[id].map(f64::from));
        let u: Point = std::array::from_fn(|i| b[i] - a[i]);
        let v: Point = std::array::from_fn(|i| c[i] - a[i]);
        if (0..3).all(|i| u[i] * v[(i + 1) % 3] == u[(i + 1) % 3] * v[i]) {
            continue;
        }
        seen.insert(key);
        for id in ids {
            if output_ids[id] < 0 {
                output_ids[id] = (positions.len() / 3) as i32;
                positions.extend(representatives[id]);
            }
            corners.push(output_ids[id]);
        }
    }
    let offsets = (0..=corners.len() as i32).step_by(3).collect();
    (positions, corners, offsets)
}

/// A uniform-grid baseline. Resolution search is approximate: grids are not
/// nested, so the resulting triangle count is not guaranteed to be monotonic.
pub(crate) fn simplify(
    (positions, corners, offsets): Buffers<'_>,
    target: usize,
    preserve_boundary: bool,
) -> Result<MeshBuffers, &'static str> {
    validate_surface(positions, corners, offsets)?;
    if target == 0 || offsets.windows(2).any(|p| p[1] - p[0] != 3) {
        return Err("Кластеризация ожидает треугольную сетку и положительный бюджет.");
    }
    // Drop unused vertices so they don't bias cell centroids or the grid bounds.
    let mut ids = vec![-1; positions.len() / 3];
    let mut points = Vec::<Point>::new();
    let mut faces = Vec::with_capacity(corners.len() / 3);
    for tri in corners.as_chunks::<3>().0 {
        faces.push(tri.map(|i| {
            let id = &mut ids[i as usize];
            if *id < 0 {
                *id = points.len() as i32;
                points.push(positions.as_chunks::<3>().0[i as usize].map(f64::from));
            }
            *id
        }));
    }
    let low = std::array::from_fn(|i| points.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min));
    let span = (0..3)
        .map(|i| points.iter().map(|p| p[i] - low[i]).fold(0.0, f64::max))
        .fold(0.0, f64::max);
    if span == 0.0 {
        return Err("Сетка вырождена.");
    }
    let pins = if preserve_boundary {
        crate::topology::boundary_pins(&faces, points.len())
    } else {
        Vec::new()
    };
    let mut best = None;
    let mut evaluate = |resolution| {
        // Keep the maximum on the longest axis inside the final cell.
        let mesh = grid(
            &points,
            &faces,
            low,
            (f64::from(resolution) - 0.5) / span,
            &pins,
        );
        let count = mesh.1.len() / 3;
        let rank = (count.abs_diff(target), count > target, resolution);
        if count > 0 && best.as_ref().is_none_or(|(previous, _)| rank < *previous) {
            best = Some((rank, mesh));
        }
        count
    };
    let mut lo = 1;
    let mut hi = 2;
    const LIMIT: u32 = 1 << 20;
    let mut count = evaluate(hi);
    while count < target && count < faces.len() && hi < LIMIT {
        lo = hi + 1;
        hi *= 2;
        count = evaluate(hi);
    }
    hi -= 1;
    while count != target && lo <= hi {
        let resolution = (lo + hi) / 2;
        count = evaluate(resolution);
        if count < target {
            lo = resolution + 1;
        } else {
            hi = resolution - 1;
        }
    }
    best.map(|(_, mesh)| mesh)
        .ok_or("Кластеризация не сохранила ни одного треугольника.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disconnected_sheets_in_same_cell_get_distinct_groups() {
        let groups = connected_groups(&[0, 0, 1, 0, 0, 1], &[[0, 1, 2], [3, 4, 5]]);
        assert_eq!(groups[0], groups[1]);
        assert_eq!(groups[3], groups[4]);
        assert_ne!(groups[0], groups[3]);
        assert_ne!(groups[0], groups[2]);
    }

    #[test]
    fn coincident_faces_are_removed_and_result_is_repeatable() {
        let p = [0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 0., 0.];
        let input = (&p[..], &[0, 1, 2, 0, 2, 3, 0, 1, 3][..], &[0, 3, 6, 9][..]);
        let a = simplify(input, 1, false).unwrap();
        assert_eq!(a.1, [0, 1, 2]);
        assert_eq!(a.2, [0, 3]);
        assert_eq!(a, simplify(input, 1, false).unwrap());
        validate_surface(&a.0, &a.1, &a.2).unwrap();
    }

    #[test]
    fn boundary_faces_survive_an_unreachable_budget() {
        let p = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        let f = [0, 1, 2, 0, 2, 3];
        let m = simplify((&p, &f, &[0, 3, 6]), 1, true).unwrap();
        assert_eq!(m.0, p);
        assert_eq!(m.1, f);
    }
}
