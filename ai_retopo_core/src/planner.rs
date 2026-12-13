use std::collections::HashSet;

use smallvec::SmallVec;

use crate::{
    mesh::{MeshBuffers, validate_surface},
    metrics::Buffers,
    regional::Partition,
    simplify::{self, Strategy},
    topology,
};

pub(crate) const BASE: u8 = 1;

type Point = [f64; 3];

fn normal([a, b, c]: [Point; 3]) -> Point {
    let [x, y, z] = std::array::from_fn(|i| b[i] - a[i]);
    let [u, v, w] = std::array::from_fn(|i| c[i] - a[i]);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) struct Planner {
    mesh: MeshBuffers,
    partition: Partition,
    owners: Vec<usize>,
    areas: Vec<f64>,
}

impl Planner {
    pub fn new((positions, corners, offsets): Buffers<'_>) -> Result<Self, &'static str> {
        validate_surface(positions, corners, offsets)?;
        if offsets.windows(2).any(|p| p[1] - p[0] != 3) {
            return Err("Planner requires triangles");
        }
        let points = positions.as_chunks::<3>().0;
        let mut faces = Vec::new();
        let mut normals = Vec::new();
        let mut face_areas = Vec::new();
        let mut seen = HashSet::new();
        for &face in corners.as_chunks::<3>().0 {
            let ids = face.map(|i| i as usize);
            let n = normal(ids.map(|i| points[i].map(f64::from)));
            let length = dot(n, n).sqrt();
            let mut key = ids;
            key.sort_unstable();
            if length > 0.0 && seen.insert(key) {
                faces.push(ids);
                normals.push(n.map(|x| x / length));
                face_areas.push(length * 0.5);
            }
        }
        if faces.is_empty() {
            return Err("Planner requires a nondegenerate surface");
        }
        let partition = Partition::build(&faces, &normals, points.len());
        let mut owners = vec![usize::MAX; points.len()];
        let mut areas = vec![0.0; partition.counts.len()];
        for ((face, &r), area) in faces.iter().zip(&partition.labels).zip(face_areas) {
            areas[r] += area;
            for &v in face {
                owners[v] = r;
            }
        }
        let indices: Vec<_> = faces.into_iter().flatten().map(|i| i as i32).collect();
        let offsets = (0..=indices.len() as i32).step_by(3).collect();
        Ok(Self {
            mesh: (positions.to_vec(), indices, offsets),
            partition,
            owners,
            areas,
        })
    }

    /// Face count, area fraction, normal variation and seam-vertex fraction.
    pub fn features(&self) -> Vec<[f64; 4]> {
        let area: f64 = self.areas.iter().sum();
        let mut vertices = vec![[0usize; 2]; self.areas.len()];
        for (&r, &seam) in self.owners.iter().zip(&self.partition.seams) {
            if let Some(v) = vertices.get_mut(r) {
                v[0] += 1;
                v[1] += usize::from(seam);
            }
        }
        self.areas
            .iter()
            .enumerate()
            .map(|(i, a)| {
                [
                    self.partition.counts[i] as f64,
                    a / area,
                    self.partition.detail[i],
                    vertices[i][1] as f64 / vertices[i][0].max(1) as f64,
                ]
            })
            .collect()
    }

    pub fn solve(
        &self,
        budget: usize,
        actions: &[u8],
    ) -> Result<(MeshBuffers, bool, usize), &'static str> {
        if actions.len() != self.areas.len() || actions.iter().any(|&a| a > 4) {
            return Err("Expected one action (0..4) per region");
        }
        let weights: Vec<_> = self
            .owners
            .iter()
            .zip(&self.partition.seams)
            .map(|(&id, &seam)| {
                if seam {
                    2.0
                } else {
                    match actions.get(id) {
                        Some(0) => 0.5,
                        Some(2) => 4.0,
                        _ => 2.0,
                    }
                }
            })
            .collect();
        let proposed = actions.iter().any(|&a| a >= 3);
        let clustered = if proposed {
            self.precluster(actions, budget)
        } else {
            None
        };
        let source = clustered.as_ref().unwrap_or(&self.mesh);
        let pre_triangles = source.1.len() / 3;
        let strategy = if actions.iter().all(|&a| a == BASE) {
            simplify::DEFAULT_CONTOUR
        } else {
            Strategy::VertexContour(&weights)
        };
        let (mesh, _) = simplify::simplify(
            &source.0,
            &source.1,
            &source.2,
            budget,
            true,
            Some(45.),
            strategy,
        )?;
        Ok((mesh, proposed && clustered.is_none(), pre_triangles))
    }

    fn precluster(&self, actions: &[u8], budget: usize) -> Option<MeshBuffers> {
        let points = self.mesh.0.as_chunks::<3>().0;
        let faces = self.mesh.1.as_chunks::<3>().0;
        let pins = topology::boundary_pins(faces, points.len());
        let mut groups = vec![None; points.len()];
        for (i, p) in points.iter().enumerate() {
            let r = self.owners[i];
            let action = actions.get(r).copied().unwrap_or(BASE);
            if self.partition.seams[i] || pins[i] || action < 3 {
                continue;
            }
            let size = (self.areas[r] / self.partition.counts[r] as f64).sqrt()
                * if action == 3 { 1.5 } else { 2.5 };
            let cell = p.map(|x| (f64::from(x) / size).floor() as i64);
            groups[i] = Some((r, cell));
        }
        // Use disjoint two-vertex clusters, so a failed local check does not
        // discard all the other legal contractions in the region.
        let mut incident = vec![SmallVec::<[usize; 8]>::new(); points.len()];
        for (f, face) in faces.iter().enumerate() {
            for &v in face {
                incident[v as usize].push(f);
            }
        }
        let neighbors = |v: usize| {
            let mut list: SmallVec<[usize; 12]> = incident[v]
                .iter()
                .flat_map(|&f| faces[f].map(|i| i as usize))
                .filter(|&i| i != v)
                .collect();
            list.sort_unstable();
            list.dedup();
            list
        };
        let mut occupied = vec![false; points.len()];
        let mut remap: Vec<_> = (0..points.len()).collect();
        let mut positions = self.mesh.0.clone();
        let mut remaining = faces.len();
        for a in 0..points.len() {
            if remaining.saturating_sub(budget) < 2 {
                break;
            }
            if groups[a].is_none() || occupied[a] {
                continue;
            }
            let an = neighbors(a);
            for &b in &an {
                if b <= a || occupied[b] || groups[a] != groups[b] {
                    continue;
                }
                let bn = neighbors(b);
                let shared: SmallVec<[usize; 2]> = incident[a]
                    .iter()
                    .copied()
                    .filter(|f| incident[b].contains(f))
                    .collect();
                if shared.len() != 2
                    || an.iter().filter(|v| bn.binary_search(v).is_ok()).count() != 2
                {
                    continue;
                }
                let point: [f32; 3] = std::array::from_fn(|i| {
                    ((f64::from(points[a][i]) + f64::from(points[b][i])) * 0.5) as f32
                });
                let mut keys = SmallVec::<[[i32; 3]; 16]>::new();
                let valid = incident[a]
                    .iter()
                    .chain(&incident[b])
                    .filter(|f| !shared.contains(f))
                    .all(|&f| {
                        let old = faces[f];
                        let mut key = old.map(|v| if v as usize == b { a as i32 } else { v });
                        key.sort_unstable();
                        if keys.contains(&key) {
                            return false;
                        }
                        keys.push(key);
                        let n = normal(old.map(|v| points[v as usize].map(f64::from)));
                        let m = normal(
                            old.map(|v| {
                                if v as usize == a || v as usize == b {
                                    point
                                } else {
                                    points[v as usize]
                                }
                            })
                            .map(|p| p.map(f64::from)),
                        );
                        dot(n, m) > 0.0 && dot(m, m) >= dot(n, n) * 1e-12
                    });
                if !valid || keys.is_empty() {
                    continue;
                }
                remap[b] = a;
                positions.as_chunks_mut::<3>().0[a] = point;
                for v in an.iter().chain(&bn).copied().chain([a, b]) {
                    occupied[v] = true;
                }
                remaining -= 2;
                break;
            }
        }
        let mut corners = Vec::new();
        let mut seen = HashSet::new();
        for &face in faces {
            let ids = face.map(|v| remap[v as usize]);
            let mut key = ids;
            key.sort_unstable();
            if key[0] == key[1] || key[1] == key[2] {
                continue;
            }
            if !seen.insert(key) {
                return None;
            }
            let old = normal(face.map(|v| points[v as usize].map(f64::from)));
            let new = normal(ids.map(|v| positions.as_chunks::<3>().0[v].map(f64::from)));
            if dot(old, new) <= 0.0 {
                return None;
            }
            corners.extend(ids.map(|x| x as i32));
        }
        if corners.len() / 3 < budget
            || corners.len() == self.mesh.1.len()
            || topology::edge_counts(faces) != topology::edge_counts(corners.as_chunks::<3>().0)
        {
            return None;
        }
        let offsets = (0..=corners.len() as i32).step_by(3).collect();
        Some((positions, corners, offsets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_does_not_remove_the_open_rim_of_a_grid() {
        const N: usize = 17;
        let positions: Vec<_> = (0..N * N)
            .flat_map(|i| [(i % N) as f32, (i / N) as f32, 0.0])
            .collect();
        let corners: Vec<_> = (0..N - 1)
            .flat_map(|y| {
                (0..N - 1).flat_map(move |x| {
                    let i = (y * N + x) as i32;
                    let n = N as i32;
                    [i, i + 1, i + n, i + 1, i + n + 1, i + n]
                })
            })
            .collect();
        let offsets: Vec<_> = (0..=corners.len() as i32).step_by(3).collect();
        let p = Planner::new((&positions, &corners, &offsets)).unwrap();
        let mut actions = vec![3; p.features().len()];
        actions[0] = 4;
        let (mesh, fallback, pre) = p.solve(300, &actions).unwrap();
        assert!(!fallback && pre < corners.len() / 3);
        assert_eq!(mesh.1.len() / 3, 300);
        assert_eq!(topology::edge_counts(mesh.1.as_chunks::<3>().0), (64, 0, 0));
        assert!(p.solve(300, &[5]).is_err());
    }
}
