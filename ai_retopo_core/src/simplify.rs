use smallvec::SmallVec;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashSet};
use std::time::Instant;

use crate::adaptive::{EdgeFeatures, Patch};
use crate::mesh::{MeshBuffers, validate_surface};
use crate::regional::{Mode, Partition};

type Point = [f64; 3];
type Triangle = [usize; 3];
type Quadric = [f64; 10];

fn plane_quadric([x, y, z]: Point, p: Point, weight: f64) -> Quadric {
    let w = -dot([x, y, z], p);
    [
        x * x,
        x * y,
        x * z,
        x * w,
        y * y,
        y * z,
        y * w,
        z * z,
        z * w,
        w * w,
    ]
    .map(|entry| entry * weight)
}

fn contour_quadric(a: Point, b: Point, n: Point, m: Point, strength: Point) -> Quadric {
    let edge = sub(b, a);
    let edge_squared = dot(edge, edge);
    let mut result = [0.0; 10];
    // Project the edge into each principal view. The lifted 2D line normal
    // penalizes screen-space drift without penalizing motion along the edge.
    for (view, u, v) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        // A single edge-on face can contribute a contour regardless of winding.
        if n[view] * m[view] > 0.0 || n[view] == 0.0 && m[view] == 0.0 {
            continue;
        }
        // Differences of finite f32 coordinates cannot overflow f64 here.
        let length = (edge[u] * edge[u] + edge[v] * edge[v]).sqrt();
        if length == 0.0 {
            continue;
        }
        let mut perpendicular = [0.0; 3];
        perpendicular[u] = -edge[v] / length;
        perpendicular[v] = edge[u] / length;
        // Squared length gives these terms the same units as area quadrics.
        for (sum, entry) in result.iter_mut().zip(plane_quadric(
            perpendicular,
            a,
            strength[view] * edge_squared,
        )) {
            *sum += entry;
        }
    }
    result
}
type Ring = SmallVec<[usize; 12]>;

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normal([a, b, c]: [Point; 3]) -> Point {
    let [x, y, z] = sub(b, a);
    let [u, v, w] = sub(c, a);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

// Store only the upper triangle of the symmetric plane-error matrix.
fn product(q: Quadric, a: [f64; 4], b: [f64; 4]) -> f64 {
    let [xx, xy, xz, xw, yy, yz, yw, zz, zw, ww] = q;
    a[0] * (xx * b[0] + xy * b[1] + xz * b[2] + xw * b[3])
        + a[1] * (xy * b[0] + yy * b[1] + yz * b[2] + yw * b[3])
        + a[2] * (xz * b[0] + yz * b[1] + zz * b[2] + zw * b[3])
        + a[3] * (xw * b[0] + yw * b[1] + zw * b[2] + ww * b[3])
}

#[derive(Default)]
struct Vertex {
    point: Point,
    q: Quadric,
    faces: Ring,
    revision: usize,
    locked: bool,
    irregular: bool,
    boundary: bool,
}

#[derive(Clone, Copy)]
struct Candidate {
    cost: f64,
    a: usize,
    b: usize,
    revisions: [usize; 2],
    point: Point,
    fallback: Option<(Point, f64)>,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| {
            (other.a, other.b, other.revisions).cmp(&(self.a, self.b, self.revisions))
        })
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}

enum Rejection {
    Budget,
    Topology,
    Geometry,
}

struct Surface {
    vertices: Vec<Vertex>,
    faces: Vec<Option<Triangle>>,
    count: usize,
}

#[derive(Default)]
pub(crate) struct Profile {
    pub rank_trace: Vec<RankEvent>,
    pub locked_vertices: usize,
    pub irregular_vertices: usize,
    pub boundary_vertices: usize,
    pub rejected_budget: usize,
    pub rejected_topology: usize,
    pub rejected_geometry: usize,
    pub patch_edges: usize,
    pub patch_feature_sum: [f64; 3],
    pub build_ms: f64,
    pub features_ms: f64,
    pub seed_ms: f64,
    pub collapse_ms: f64,
    pub output_ms: f64,
    pub refine_ms: f64,
    pub pushed: usize,
    pub popped: usize,
    pub stale: usize,
    pub rejected: usize,
    pub collapsed: usize,
    pub compacted: usize,
    pub peak_queue: usize,
}

pub(crate) type RankFeatures = [f64; 7];
pub(crate) type RankEvent = (usize, usize, Vec<RankFeatures>);

#[derive(Clone, Copy)]
pub(crate) enum Ranking {
    Probe {
        checkpoint: usize,
        choice: usize,
    },
    Policy {
        coefficients: RankFeatures,
        min_gain: f64,
        interval: usize,
    },
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

impl Surface {
    fn rank_features(&self, c: &Candidate, first: f64, initial: usize) -> RankFeatures {
        let a = &self.vertices[c.a];
        let b = &self.vertices[c.b];
        let mut sum = [0.0; 3];
        let mut count = 0;
        let mut area = 0.0;
        for &face in a.faces.iter().chain(&b.faces) {
            let n = self.point_normal(self.triangle(face));
            let length = dot(n, n).sqrt();
            if length == 0.0 {
                continue;
            }
            for (s, x) in sum.iter_mut().zip(n) {
                *s += x / length;
            }
            area += length;
            count += 1;
        }
        let edge_len = sub(a.point, b.point);
        let movement = sub(c.point, a.point);
        [
            (c.cost / first.max(1e-300)).min(32.0).ln_1p(),
            (1.0 - dot(sum, sum).sqrt() / count.max(1) as f64).clamp(0.0, 1.0),
            ((a.faces.len() + b.faces.len()) as f64).ln_1p(),
            (dot(edge_len, edge_len) * count as f64 / area.max(1e-300))
                .min(32.0)
                .ln_1p(),
            (dot(movement, movement) / dot(edge_len, edge_len).max(1e-300)).min(32.0),
            f64::from(a.locked || a.boundary || b.boundary),
            self.count as f64 / initial as f64,
        ]
    }

    fn rerank(
        &self,
        first: Candidate,
        remaining: usize,
        initial: usize,
        ranking: Ranking,
        profile: &mut Profile,
    ) -> Candidate {
        // Disjoint low-cost edges often commute. Compete only with operations
        // that share an endpoint and would change each other's opportunity.
        let mut local = BinaryHeap::new();
        for endpoint in [first.a, first.b] {
            for other in self.neighbors(endpoint) {
                if other == first.a || other == first.b {
                    continue;
                }
                self.enqueue(endpoint.min(other), endpoint.max(other), &mut local, true);
            }
        }
        let mut options = vec![first];
        while let Some(c) = local.pop() {
            if options.len() == 4 || c.cost > first.cost * 32.0 {
                break;
            }
            if self.collapse_check(&c, remaining).is_ok() {
                options.push(c);
            }
        }
        let features: Vec<_> = options
            .iter()
            .map(|c| self.rank_features(c, first.cost, initial))
            .collect();
        let choice = match ranking {
            Ranking::Probe { choice, .. } => {
                if choice < options.len() {
                    choice
                } else {
                    0
                }
            }
            Ranking::Policy {
                coefficients,
                min_gain,
                ..
            } => {
                let score =
                    |x: &RankFeatures| x.iter().zip(coefficients).map(|(x, w)| x * w).sum::<f64>();
                let mut best = (0, score(&features[0]) - min_gain);
                for (i, x) in features.iter().enumerate().skip(1) {
                    let value = score(x);
                    if value < best.1 {
                        best = (i, value);
                    }
                }
                best.0
            }
        };
        profile
            .rank_trace
            .push((profile.collapsed, choice, features));
        options[choice]
    }
    fn triangle(&self, f: usize) -> Triangle {
        self.faces[f].expect("incident faces are live")
    }

    fn shared(&self, a: usize, b: usize) -> impl Iterator<Item = usize> + '_ {
        let a = &self.vertices[a].faces;
        let b = &self.vertices[b].faces;
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        small.iter().copied().filter(move |f| large.contains(f))
    }

    fn neighbors(&self, a: usize) -> Ring {
        let mut result = Ring::new();
        for &face in &self.vertices[a].faces {
            for b in self.triangle(face) {
                if b != a && !result.contains(&b) {
                    result.push(b);
                }
            }
        }
        result.sort_unstable();
        result
    }

    fn point_normal(&self, t: Triangle) -> Point {
        normal(t.map(|v| self.vertices[v].point))
    }

    fn protect_features(
        &mut self,
        preserve_boundary: bool,
        sharp_cos: Option<f64>,
        strategy: Strategy<'_>,
        profile: &mut Profile,
    ) {
        let adaptive = matches!(strategy, Strategy::Adaptive);
        let curvature = matches!(strategy, Strategy::Curvature);
        let soft_sharp = matches!(strategy, Strategy::SoftSharp);
        let patch = match strategy {
            Strategy::Patch(patch, weight) => Some((patch, weight)),
            _ => None,
        };
        let contour_strength = match strategy {
            Strategy::Contour(weight) | Strategy::RefinedContour(weight) => [weight; 3],
            Strategy::Patch(..) | Strategy::Regions(_) | Strategy::VertexContour(_) => [2.0; 3],
            Strategy::SoftSharp => [2.0; 3],
            _ => [0.0; 3],
        };
        let mut locked = vec![false; self.vertices.len()];
        let mut irregular_vertices = vec![false; self.vertices.len()];
        let mut boundary = vec![false; self.vertices.len()];
        let mut contours = if adaptive || contour_strength.iter().any(|&v| v > 0.0) {
            vec![[0.0; 10]; self.vertices.len()]
        } else {
            Vec::new()
        };
        let analysis = (adaptive || patch.is_some()).then(|| {
            let normals: Vec<_> = self
                .faces
                .iter()
                .map(|t| self.point_normal(t.expect("original faces are live")))
                .collect();
            let (unit, area): (Vec<_>, Vec<_>) = normals
                .iter()
                .map(|&n| {
                    let area = dot(n, n).sqrt();
                    (n.map(|v| v / area), area)
                })
                .unzip();
            let mean_area = area.iter().sum::<f64>() / self.count as f64;
            let roughness: Vec<_> = self
                .vertices
                .iter()
                .map(|v| {
                    let mut n = [0.0; 3];
                    for &f in &v.faces {
                        for (dst, src) in n.iter_mut().zip(unit[f]) {
                            *dst += src;
                        }
                    }
                    if v.faces.is_empty() {
                        0.0
                    } else {
                        (1.0 - dot(n, n).sqrt() / v.faces.len() as f64).clamp(0.0, 1.0)
                    }
                })
                .collect();
            (normals, unit, area, mean_area, roughness)
        });
        let mut bends = if curvature {
            vec![0.0_f64; self.vertices.len()]
        } else {
            Vec::new()
        };
        for a in 0..self.vertices.len() {
            for b in self.neighbors(a).into_iter().filter(|&b| b > a) {
                let mut shared = self.shared(a, b);
                let first = shared.next().expect("neighbors share a face");
                let second = shared.next();
                let protect = if let Some(second) = second {
                    let forward = |f| {
                        let t = self.triangle(f);
                        t[(t.iter().position(|&i| i == a).unwrap() + 1) % 3] == b
                    };
                    let irregular = shared.next().is_some() || forward(first) == forward(second);
                    if irregular {
                        irregular_vertices[a] = true;
                        irregular_vertices[b] = true;
                    }
                    if !irregular && !contours.is_empty() {
                        let (n, m, strength) =
                            if let Some((normals, unit, area, mean_area, roughness)) = &analysis {
                                let cosine = dot(unit[first], unit[second]).clamp(-1.0, 1.0);
                                let features = EdgeFeatures {
                                    bend: ((1.0 - cosine) * 0.5).sqrt(),
                                    roughness: (roughness[a] + roughness[b]) * 0.5,
                                    relative_area: (area[first] + area[second]) * 0.5 / mean_area,
                                };
                                let strength = if adaptive {
                                    [features.contour_weight(); 3]
                                } else if let Some((patch, weight)) = patch
                                    && patch.contains(std::array::from_fn(|i| {
                                        (self.vertices[a].point[i] + self.vertices[b].point[i])
                                            * 0.5
                                    }))
                                {
                                    if normals[first]
                                        .into_iter()
                                        .zip(normals[second])
                                        .any(|(n, m)| n * m <= 0.0 && (n != 0.0 || m != 0.0))
                                    {
                                        profile.patch_edges += 1;
                                        for (sum, feature) in
                                            profile.patch_feature_sum.iter_mut().zip([
                                                features.bend,
                                                features.roughness,
                                                features.relative_area,
                                            ])
                                        {
                                            *sum += feature;
                                        }
                                    }
                                    [weight; 3]
                                } else {
                                    contour_strength
                                };
                                (normals[first], normals[second], strength)
                            } else {
                                (
                                    self.point_normal(self.triangle(first)),
                                    self.point_normal(self.triangle(second)),
                                    contour_strength,
                                )
                            };
                        let strength = if let Strategy::Regions(regions) = strategy {
                            let midpoint = std::array::from_fn(|i| {
                                (self.vertices[a].point[i] + self.vertices[b].point[i]) * 0.5
                            });
                            regions
                                .iter()
                                .find(|(patch, _)| patch.contains(midpoint))
                                .map_or(strength, |(_, weight)| [*weight; 3])
                        } else {
                            strength
                        };
                        let strength = if let Strategy::VertexContour(weights) = strategy {
                            [(weights[a] + weights[b]) * 0.5; 3]
                        } else {
                            strength
                        };
                        let q = contour_quadric(
                            self.vertices[a].point,
                            self.vertices[b].point,
                            n,
                            m,
                            strength,
                        );
                        for i in [a, b] {
                            for (sum, add) in contours[i].iter_mut().zip(q) {
                                *sum += add;
                            }
                        }
                    }
                    let cosine = (!irregular && (curvature || sharp_cos.is_some())).then(|| {
                        let n = self.point_normal(self.triangle(first));
                        let m = self.point_normal(self.triangle(second));
                        (dot(n, m) / (dot(n, n).sqrt() * dot(m, m).sqrt())).clamp(-1.0, 1.0)
                    });
                    if curvature && let Some(cosine) = cosine {
                        let bend = (1.0 - cosine) * 0.5;
                        bends[a] = bends[a].max(bend);
                        bends[b] = bends[b].max(bend);
                    }
                    let sharp = cosine
                        .zip(sharp_cos)
                        .is_some_and(|(actual, limit)| actual < limit);
                    if soft_sharp && sharp {
                        let point = self.vertices[a].point;
                        let edge = sub(self.vertices[b].point, point);
                        let weight = 8.0 * dot(edge, edge);
                        // Both incident planes contain the crease. Penalize drift
                        // away from their intersection while allowing shorter edges.
                        for face in [first, second] {
                            let n = self.point_normal(self.triangle(face));
                            let length = dot(n, n).sqrt();
                            let q = plane_quadric(n.map(|v| v / length), point, weight);
                            for i in [a, b] {
                                for (sum, add) in contours[i].iter_mut().zip(q) {
                                    *sum += add;
                                }
                            }
                        }
                    }
                    irregular || (sharp && !soft_sharp)
                } else {
                    boundary[a] = true;
                    boundary[b] = true;
                    preserve_boundary
                };
                if protect {
                    locked[a] = true;
                    locked[b] = true;
                }
            }
        }
        // Freeze bow-tie vertices (several independent fans meeting at a point).
        for (a, lock) in locked.iter_mut().enumerate() {
            let incident = &self.vertices[a].faces;
            if irregular_vertices[a] || incident.len() < 2 {
                continue;
            }
            let mut seen = Ring::new();
            let mut stack = Ring::new();
            stack.push(incident[0]);
            while let Some(f) = stack.pop() {
                if seen.contains(&f) {
                    continue;
                }
                seen.push(f);
                for b in self.triangle(f).into_iter().filter(|&b| b != a) {
                    stack.extend(self.shared(a, b).filter(|f| !seen.contains(f)));
                }
            }
            if seen.len() != incident.len() {
                *lock = true;
                irregular_vertices[a] = true;
            }
        }
        for (((v, flag), rim), irregular) in self
            .vertices
            .iter_mut()
            .zip(locked)
            .zip(boundary)
            .zip(irregular_vertices)
        {
            v.locked = flag;
            v.boundary = rim;
            v.irregular = irregular;
            profile.locked_vertices += usize::from(flag);
            profile.boundary_vertices += usize::from(rim);
            profile.irregular_vertices += usize::from(irregular);
        }
        for (v, bend) in self.vertices.iter_mut().zip(bends) {
            for entry in &mut v.q {
                *entry *= 1.0 + 8.0 * bend;
            }
        }
        for (v, q) in self.vertices.iter_mut().zip(contours) {
            for (sum, add) in v.q.iter_mut().zip(q) {
                *sum += add;
            }
        }
    }

    fn enqueue(&self, a: usize, b: usize, queue: &mut BinaryHeap<Candidate>, optimal: bool) {
        // Keep a protected endpoint as the survivor without moving it.
        let (a, b) = if self.vertices[b].locked {
            (b, a)
        } else {
            (a, b)
        };
        let (u, v) = (&self.vertices[a], &self.vertices[b]);
        if u.irregular || v.locked || (u.locked && v.boundary) {
            return;
        }
        let q = std::array::from_fn(|i| u.q[i] + v.q[i]);
        if u.locked {
            let [x, y, z] = u.point;
            let p = [x, y, z, 1.0];
            queue.push(Candidate {
                a,
                b,
                point: u.point,
                cost: product(q, p, p).max(0.0),
                revisions: [u.revision, v.revision],
                fallback: None,
            });
            return;
        }
        let [x, y, z] = u.point;
        let [dx, dy, dz] = sub(v.point, u.point);
        let base = [x, y, z, 1.0];
        let dir = [dx, dy, dz, 0.0];
        let curvature = product(q, dir, dir);
        let t = if curvature > 0.0 {
            (-product(q, base, dir) / curvature).clamp(0.0, 1.0)
        } else {
            0.5
        };
        // Validate the same f32 coordinates that Blender will receive.
        let point = std::array::from_fn(|i| f64::from((base[i] + dir[i] * t) as f32));
        let cost_at = |[x, y, z]: Point| {
            let p = [x, y, z, 1.0];
            product(q, p, p).max(0.0)
        };
        let cost = cost_at(point);
        let better = optimal
            .then(|| optimal_point(q, u.point, v.point))
            .flatten()
            .map(|p| (p, cost_at(p)))
            .filter(|&(_, error)| error < cost);
        queue.push(Candidate {
            a,
            b,
            revisions: [u.revision, v.revision],
            point: better.map_or(point, |p| p.0),
            cost: better.map_or(cost, |p| p.1),
            fallback: better.map(|_| (point, cost)),
        });
    }

    fn collapse_check(&self, c: &Candidate, remaining: usize) -> Result<(), Rejection> {
        let Candidate { a, b, point, .. } = *c;
        let mut shared = self.shared(a, b);
        let Some(f) = shared.next() else {
            return Err(Rejection::Topology);
        };
        let g = shared.next();
        let removed = 1 + usize::from(g.is_some());
        if removed > remaining {
            return Err(Rejection::Budget);
        }
        if shared.next().is_some() {
            return Err(Rejection::Topology);
        }
        // Never join two boundary vertices through the interior, or pull an open rim inward.
        // Legal collapses leave the boundary status of surviving vertices unchanged.
        if g.is_some()
            && (self.vertices[b].boundary
                || (self.vertices[a].boundary && !self.vertices[a].locked))
        {
            return Err(Rejection::Topology);
        }
        let an = self.neighbors(a);
        let bn = self.neighbors(b);
        if an.iter().filter(|v| bn.binary_search(v).is_ok()).count() != removed {
            return Err(Rejection::Topology);
        }

        let mut keys = SmallVec::<[Triangle; 24]>::new();
        for &face in self.vertices[a].faces.iter().chain(&self.vertices[b].faces) {
            if face == f || Some(face) == g {
                continue;
            }
            let old = self.triangle(face);
            let new = old.map(|v| if v == b { a } else { v });
            let mut key = new;
            key.sort_unstable();
            keys.push(key);
            let original = self.point_normal(old);
            let updated = normal(new.map(|v| {
                if v == a {
                    point
                } else {
                    self.vertices[v].point
                }
            }));
            if dot(original, updated) <= 0.0
                || dot(updated, updated) < dot(original, original) * 1e-12
            {
                return Err(Rejection::Geometry);
            }
        }
        keys.sort_unstable();
        (!keys.is_empty() && keys.windows(2).all(|p| p[0] != p[1]))
            .then_some(())
            .ok_or(Rejection::Topology)
    }

    fn collapse(
        &mut self,
        c: Candidate,
        queue: &mut BinaryHeap<Candidate>,
        blocked: Option<&mut [BTreeSet<usize>]>,
        optimal: bool,
    ) {
        let Candidate { a, b, point, .. } = c;
        let mut dirty = self.neighbors(a);
        dirty.extend(self.neighbors(b));
        dirty.extend([a, b]);
        dirty.sort_unstable();
        dirty.dedup();
        let incident = std::mem::take(&mut self.vertices[b].faces);
        for f in incident {
            let t = self.triangle(f);
            if t.contains(&a) {
                self.faces[f] = None;
                self.count -= 1;
                for v in t {
                    let faces = &mut self.vertices[v].faces;
                    if let Some(i) = faces.iter().position(|&id| id == f) {
                        faces.swap_remove(i);
                    }
                }
            } else {
                self.faces[f] = Some(t.map(|v| if v == b { a } else { v }));
                self.vertices[a].faces.push(f);
            }
        }
        self.vertices[a].point = point;
        for i in 0..10 {
            self.vertices[a].q[i] += self.vertices[b].q[i];
        }
        if let Some(blocked) = blocked {
            // Only a and b changed position/quadric. Other live candidates can keep
            // their priority; admissibility is always checked with current topology.
            self.vertices[a].revision += 1;
            self.vertices[b].revision += 1;
            for v in [a, b] {
                for w in std::mem::take(&mut blocked[v]) {
                    blocked[w].remove(&v);
                }
            }
            for w in self.neighbors(a) {
                self.enqueue(a.min(w), a.max(w), queue, optimal);
            }
            // Previously rejected edges may become legal when their one-ring changes.
            for v in dirty {
                for w in std::mem::take(&mut blocked[v]) {
                    blocked[w].remove(&v);
                    self.enqueue(v.min(w), v.max(w), queue, optimal);
                }
            }
            return;
        }
        for &v in &dirty {
            self.vertices[v].revision += 1;
        }
        for &v in &dirty {
            for w in self.neighbors(v) {
                if v < w || !dirty.contains(&w) {
                    self.enqueue(v.min(w), v.max(w), queue, optimal);
                }
            }
        }
    }

    fn buffers(&self, locked: &mut Vec<bool>) -> MeshBuffers {
        let mut positions = Vec::new();
        let mut corners = Vec::with_capacity(self.count * 3);
        let mut map = vec![-1; self.vertices.len()];
        for t in self.faces.iter().flatten() {
            for &v in t {
                if map[v] == -1 {
                    map[v] = (positions.len() / 3) as i32;
                    positions.extend(self.vertices[v].point.map(|x| x as f32));
                    locked.push(self.vertices[v].locked);
                }
                corners.push(map[v]);
            }
        }
        (
            positions,
            corners,
            (0..=self.count).map(|i| (3 * i) as i32).collect(),
        )
    }
}

fn optimal_point(q: Quadric, a: Point, b: Point) -> Option<Point> {
    let [xx, xy, xz, xw, yy, yz, yw, zz, zw, _] = q;
    let scale = xx.max(yy).max(zz);
    if scale <= 0.0 {
        return None;
    }
    let [xx, xy, xz, yy, yz, zz] = [xx, xy, xz, yy, yz, zz].map(|v| v / scale);
    let adj = [
        yy * zz - yz * yz,
        xz * yz - xy * zz,
        xy * yz - xz * yy,
        xx * zz - xz * xz,
        xy * xz - xx * yz,
        xx * yy - xy * xy,
    ];
    let [i, j, k, l, m, n] = adj;
    let det = xx * i + xy * j + xz * k;
    if det <= 1e-10 {
        return None;
    }
    let center = std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
    let rhs = sub(
        [-xw / scale, -yw / scale, -zw / scale],
        [
            dot([xx, xy, xz], center),
            dot([xy, yy, yz], center),
            dot([xz, yz, zz], center),
        ],
    );
    let delta = [
        dot([i, j, k], rhs),
        dot([j, l, m], rhs),
        dot([k, m, n], rhs),
    ]
    .map(|v| v / det);
    let edge = sub(b, a);
    if dot(delta, delta) > dot(edge, edge) {
        return None;
    }
    let point = std::array::from_fn(|i| f64::from((center[i] + delta[i]) as f32));
    point.iter().all(|v| v.is_finite()).then_some(point)
}

#[derive(Clone, Copy)]
pub(crate) enum Strategy<'a> {
    Baseline,
    Cached,
    Optimal,
    Area,
    Curvature,
    Contour(f64),
    Adaptive,
    SoftSharp,
    Patch(Patch, f64),
    Regions(&'a [(Patch, f64)]),
    VertexContour(&'a [f64]),
    Refined,
    RefinedContour(f64),
}

pub(crate) const DEFAULT_CONTOUR: Strategy<'static> = Strategy::Contour(2.0);

pub(crate) fn simplify(
    positions: &[f32],
    corners: &[i32],
    offsets: &[i32],
    target: usize,
    preserve_boundary: bool,
    sharp_angle: Option<f64>,
    strategy: Strategy<'_>,
) -> Result<(MeshBuffers, Profile), &'static str> {
    let (mut levels, profile) = simplify_chain(
        (positions, corners, offsets),
        &[target],
        preserve_boundary,
        sharp_angle,
        strategy,
    )?;
    Ok((levels.pop().expect("one requested level"), profile))
}

pub(crate) fn clean_triangles(
    source: crate::metrics::Buffers<'_>,
) -> Result<MeshBuffers, &'static str> {
    Ok(build_surface(source, DEFAULT_CONTOUR)?.buffers(&mut Vec::new()))
}

pub(crate) fn fit_locks(source: crate::metrics::Buffers<'_>) -> Result<Vec<bool>, &'static str> {
    let mut surface = build_surface(source, DEFAULT_CONTOUR)?;
    if surface.count != source.1.len() / 3 || surface.vertices.iter().any(|v| v.faces.is_empty()) {
        return Err("Fit requires a compact, nondegenerate triangular LOD");
    }
    surface.protect_features(
        true,
        Some(45_f64.to_radians().cos()),
        DEFAULT_CONTOUR,
        &mut Profile::default(),
    );
    Ok(surface.vertices.iter().map(|v| v.locked).collect())
}

fn build_surface(
    (positions, corners, offsets): (&[f32], &[i32], &[i32]),
    strategy: Strategy<'_>,
) -> Result<Surface, &'static str> {
    validate_surface(positions, corners, offsets)?;
    if offsets.windows(2).any(|p| p[1] - p[0] != 3) {
        return Err("Для упрощения ядро ожидает триангулированную сетку.");
    }
    let mut surface = Surface {
        vertices: positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Vertex {
                point: [p[0], p[1], p[2]].map(f64::from),
                ..Vertex::default()
            })
            .collect(),
        faces: Vec::with_capacity(corners.len() / 3),
        count: 0,
    };
    let mut seen = HashSet::new();
    for tri in corners.as_chunks::<3>().0 {
        let t = [tri[0], tri[1], tri[2]].map(|v| v as usize);
        let n = surface.point_normal(t);
        let length = dot(n, n).sqrt();
        let mut key = t;
        key.sort_unstable();
        if length == 0.0 || !seen.insert(key) {
            continue;
        }
        let [x, y, z] = n.map(|v| v / length);
        let w = -dot([x, y, z], surface.vertices[t[0]].point);
        let q = [
            x * x,
            x * y,
            x * z,
            x * w,
            y * y,
            y * z,
            y * w,
            z * z,
            z * w,
            w * w,
        ]
        .map(|entry| {
            if matches!(
                strategy,
                Strategy::Area
                    | Strategy::Contour(_)
                    | Strategy::Refined
                    | Strategy::RefinedContour(_)
                    | Strategy::Adaptive
                    | Strategy::SoftSharp
                    | Strategy::Patch(..)
                    | Strategy::Regions(_)
                    | Strategy::VertexContour(_)
            ) {
                entry * length
            } else {
                entry
            }
        });
        for v in t {
            let vertex = &mut surface.vertices[v];
            vertex.faces.push(surface.faces.len());
            for (dst, add) in vertex.q.iter_mut().zip(q) {
                *dst += add;
            }
        }
        surface.faces.push(Some(t));
    }
    drop(seen);
    surface.count = surface.faces.len();
    if surface.count == 0 {
        return Err("В сетке нет невырожденных треугольников.");
    }
    Ok(surface)
}

pub(crate) type PatchFeatures = Vec<Option<(usize, [f64; 3])>>;

pub(crate) fn patch_features(
    source: crate::metrics::Buffers<'_>,
    patches: &[Patch],
) -> Result<PatchFeatures, &'static str> {
    let mut surface = build_surface(source, DEFAULT_CONTOUR)?;
    Ok(patches
        .iter()
        .map(|&patch| {
            let mut profile = Profile::default();
            surface.protect_features(
                true,
                Some(45_f64.to_radians().cos()),
                Strategy::Patch(patch, 2.0),
                &mut profile,
            );
            (profile.patch_edges > 0).then(|| {
                (
                    profile.patch_edges,
                    profile
                        .patch_feature_sum
                        .map(|v| v / profile.patch_edges as f64),
                )
            })
        })
        .collect())
}

pub(crate) fn simplify_chain(
    source: crate::metrics::Buffers<'_>,
    targets: &[usize],
    preserve_boundary: bool,
    sharp_angle: Option<f64>,
    strategy: Strategy<'_>,
) -> Result<(Vec<MeshBuffers>, Profile), &'static str> {
    let (levels, profile, _) = solve(
        source,
        targets,
        preserve_boundary,
        sharp_angle,
        strategy,
        None,
        None,
    )?;
    Ok((levels, profile))
}

pub(crate) type RegionReport = Vec<(usize, Option<usize>, usize, f64)>;
type SolveResult = (Vec<MeshBuffers>, Profile, RegionReport);

pub(crate) fn regional_lod(
    source: crate::metrics::Buffers<'_>,
    target: usize,
    mode: Mode,
) -> Result<(MeshBuffers, RegionReport), &'static str> {
    let (mut levels, _, report) = solve(
        source,
        &[target],
        true,
        Some(45.0),
        DEFAULT_CONTOUR,
        Some(mode),
        None,
    )?;
    Ok((levels.pop().expect("one requested level"), report))
}

pub(crate) fn ranked_lod(
    source: crate::metrics::Buffers<'_>,
    target: usize,
    ranking: Ranking,
) -> Result<(MeshBuffers, Vec<RankEvent>), &'static str> {
    let (mut levels, profile, _) = solve(
        source,
        &[target],
        true,
        Some(45.0),
        DEFAULT_CONTOUR,
        None,
        Some(ranking),
    )?;
    Ok((
        levels.pop().expect("one requested level"),
        profile.rank_trace,
    ))
}

fn solve(
    source @ (positions, corners, _): (&[f32], &[i32], &[i32]),
    targets: &[usize],
    preserve_boundary: bool,
    sharp_angle: Option<f64>,
    strategy: Strategy<'_>,
    allocation: Option<Mode>,
    ranking: Option<Ranking>,
) -> Result<SolveResult, &'static str> {
    if !(1..=8).contains(&targets.len())
        || targets.iter().any(|t| !(1..=2_000_000).contains(t))
        || targets.windows(2).any(|p| p[0] <= p[1])
    {
        return Err("Задайте от 1 до 8 строго убывающих бюджетов от 1 до 2 000 000.");
    }
    let start = Instant::now();
    let mut surface = build_surface(source, strategy)?;
    let initial = surface.count;
    let mut profile = Profile {
        build_ms: ms(start),
        ..Profile::default()
    };
    if allocation.is_none() && surface.count <= targets[targets.len() - 1] {
        let start = Instant::now();
        let mesh = surface.buffers(&mut Vec::new());
        profile.output_ms = ms(start);
        return Ok((vec![mesh; targets.len()], profile, Vec::new()));
    }
    let start = Instant::now();
    surface.protect_features(
        preserve_boundary,
        sharp_angle.map(|v| v.to_radians().cos()),
        strategy,
        &mut profile,
    );
    let mut regional = allocation.map(|mode| {
        let faces: Vec<_> = surface.faces.iter().flatten().copied().collect();
        let normals: Vec<_> = faces
            .iter()
            .map(|&face| {
                let n = surface.point_normal(face);
                let length = dot(n, n).sqrt();
                n.map(|v| v / length)
            })
            .collect();
        let partition = Partition::build(&faces, &normals, surface.vertices.len());
        let budgets = if let Mode::Quotas { policy, .. } = mode {
            partition.budgets(&faces, targets[0], policy)
        } else {
            Vec::new()
        };
        if let Mode::Soft { strength } = mode {
            let weights = partition.detail_weights(strength);
            for v in &mut surface.vertices {
                if v.faces.is_empty() {
                    continue;
                }
                // Average across shared vertices to avoid a hard jump at the seam.
                let weight = v
                    .faces
                    .iter()
                    .map(|&f| weights[partition.labels[f]])
                    .sum::<f64>()
                    / v.faces.len() as f64;
                for entry in &mut v.q {
                    *entry *= weight;
                }
            }
        } else {
            for (v, &seam) in surface.vertices.iter_mut().zip(&partition.seams) {
                v.locked |= seam;
            }
        }
        let remaining = partition.counts.clone();
        (partition, budgets, remaining)
    });
    profile.features_ms = ms(start);
    let start = Instant::now();
    let optimal = matches!(
        strategy,
        Strategy::Optimal
            | Strategy::Area
            | Strategy::Curvature
            | Strategy::Contour(_)
            | Strategy::Refined
            | Strategy::RefinedContour(_)
            | Strategy::Adaptive
            | Strategy::SoftSharp
            | Strategy::Patch(..)
            | Strategy::Regions(_)
            | Strategy::VertexContour(_)
    );
    let mut blocked = (!matches!(strategy, Strategy::Baseline))
        .then(|| vec![BTreeSet::new(); surface.vertices.len()]);
    let mut queue = BinaryHeap::new();
    let seed = |s: &Surface, queue: &mut BinaryHeap<Candidate>| {
        for a in 0..s.vertices.len() {
            for b in s.neighbors(a).into_iter().filter(|&b| b > a) {
                s.enqueue(a, b, queue, optimal);
            }
        }
    };
    seed(&surface, &mut queue);
    profile.seed_ms = ms(start);
    profile.pushed = queue.len();
    profile.peak_queue = queue.len();
    let mut levels = Vec::with_capacity(targets.len());
    let mut deferred = Vec::new();
    let mut quota_deferred = Vec::new();
    let mut quotas_active = matches!(allocation, Some(Mode::Quotas { .. }));
    let flexible = matches!(allocation, Some(Mode::Quotas { flexible: true, .. }));
    for (level, &target) in targets.iter().enumerate() {
        let start = Instant::now();
        while surface.count > target {
            let Some(c) = queue.pop() else {
                if flexible && quotas_active {
                    // Spend the remaining global reduction where a legal
                    // collapse is still available. Keep all seam pins active.
                    quotas_active = false;
                    queue.extend(quota_deferred.drain(..));
                    profile.peak_queue = profile.peak_queue.max(queue.len());
                    continue;
                }
                break;
            };
            profile.popped += 1;
            if c.revisions
                != [
                    surface.vertices[c.a].revision,
                    surface.vertices[c.b].revision,
                ]
            {
                profile.stale += 1;
                continue;
            }
            // A two-face collapse may overshoot this snapshot, but still be useful
            // at the next budget. Preserve its priority and revision for that level.
            if level + 1 < targets.len()
                && surface.count - target == 1
                && surface.shared(c.a, c.b).nth(1).is_some()
            {
                deferred.push(c);
                continue;
            }
            let mut allowance = surface.count - target;
            if quotas_active && let Some((partition, budgets, remaining)) = &regional {
                // The removed endpoint cannot be a seam vertex. Its original
                // incident region never changes, even when the survivor is pinned.
                let Some(&face) = surface.vertices[c.b].faces.first() else {
                    continue;
                };
                let id = partition.labels[face];
                allowance = allowance.min(remaining[id].saturating_sub(budgets[id]));
                if allowance == 0 {
                    if flexible {
                        quota_deferred.push(c);
                    }
                    continue;
                }
            }
            let check = surface.collapse_check(&c, allowance);
            if flexible
                && allowance < surface.count - target
                && matches!(check, Err(Rejection::Budget))
            {
                quota_deferred.push(c);
                continue;
            }
            let allowed = check.is_ok();
            if !allowed && let Some(fallback) = c.fallback {
                // Reinsert at the fallback's actual priority rather than jumping the queue.
                queue.push(Candidate {
                    point: fallback.0,
                    cost: fallback.1,
                    fallback: None,
                    ..c
                });
                profile.pushed += 1;
                profile.peak_queue = profile.peak_queue.max(queue.len());
                continue;
            }
            if allowed {
                let c = if let Some(rank) = ranking
                    && match rank {
                        Ranking::Probe { checkpoint, .. } => profile.collapsed == checkpoint,
                        Ranking::Policy { interval, .. } => {
                            (profile.collapsed + 1).is_multiple_of(interval)
                        }
                    } {
                    surface.rerank(c, allowance, initial, rank, &mut profile)
                } else {
                    c
                };
                let before = queue.len();
                if let Some((partition, _, remaining)) = &mut regional {
                    for face in surface.shared(c.a, c.b) {
                        remaining[partition.labels[face]] -= 1;
                    }
                }
                surface.collapse(c, &mut queue, blocked.as_deref_mut(), optimal);
                profile.collapsed += 1;
                profile.pushed += queue.len() - before;
                profile.peak_queue = profile.peak_queue.max(queue.len());
                // Bound memory used by stale entries on dense meshes.
                let compact = if blocked.is_some() {
                    profile.collapsed.is_multiple_of(4096)
                        && queue.len() > surface.count.saturating_mul(2).max(256)
                } else {
                    queue.len() > surface.count.saturating_mul(8).max(256)
                };
                if compact {
                    let before = queue.len();
                    queue.retain(|c| {
                        c.revisions
                            == [
                                surface.vertices[c.a].revision,
                                surface.vertices[c.b].revision,
                            ]
                    });
                    profile.compacted += before - queue.len();
                }
            } else {
                profile.rejected += 1;
                match check {
                    Err(Rejection::Budget) => profile.rejected_budget += 1,
                    Err(Rejection::Topology) => profile.rejected_topology += 1,
                    Err(Rejection::Geometry) => profile.rejected_geometry += 1,
                    Ok(()) => unreachable!(),
                }
                if let Some(blocked) = &mut blocked {
                    blocked[c.a].insert(c.b);
                    blocked[c.b].insert(c.a);
                }
            }
        }
        queue.extend(deferred.drain(..));
        profile.peak_queue = profile.peak_queue.max(queue.len());
        profile.collapse_ms += ms(start);
        let start = Instant::now();
        let mut locked = Vec::new();
        let mut mesh = surface.buffers(&mut locked);
        profile.output_ms += ms(start);
        if matches!(strategy, Strategy::Refined | Strategy::RefinedContour(_))
            && profile.collapsed > 0
        {
            let start = Instant::now();
            crate::refine::refine(positions, corners, &mut mesh, &locked)?;
            profile.refine_ms += ms(start);
        }
        levels.push(mesh);
    }
    let report = regional.map_or_else(Vec::new, |(partition, budgets, remaining)| {
        partition
            .counts
            .into_iter()
            .zip(budgets.into_iter().map(Some).chain(std::iter::repeat(None)))
            .zip(remaining)
            .zip(partition.detail)
            .map(|(((input, budget), actual), detail)| (input, budget, actual, detail))
            .collect()
    });
    Ok((levels, profile, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_rank_policy_preserves_qem_and_probes_only_legal_choices() {
        let p = [
            1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.,
        ];
        let f = [
            4, 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 5, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3,
        ];
        let o = [0, 3, 6, 9, 12, 15, 18, 21, 24];
        let source = (&p[..], &f[..], &o[..]);
        let plain = simplify(&p, &f, &o, 4, true, None, DEFAULT_CONTOUR)
            .unwrap()
            .0;
        let run = |rank| {
            let (mut levels, profile, _) =
                solve(source, &[4], true, None, DEFAULT_CONTOUR, None, Some(rank)).unwrap();
            (levels.pop().unwrap(), profile.rank_trace)
        };
        let (neutral, trace) = run(Ranking::Policy {
            coefficients: [0.; 7],
            min_gain: 0.,
            interval: 1,
        });
        assert_eq!(neutral, plain);
        assert!(trace.iter().all(|(_, choice, _)| *choice == 0));
        let (alternate, trace) = run(Ranking::Probe {
            checkpoint: 0,
            choice: 1,
        });
        assert_eq!(trace.len(), 1);
        assert_eq!(trace[0].1, 1);
        assert_eq!(alternate.1.len(), 12);
        assert_eq!(
            crate::topology::edge_counts(alternate.1.as_chunks::<3>().0),
            (0, 0, 0)
        );
    }
    use crate::regional::Allocation;

    #[test]
    fn regional_lod_keeps_shared_edges_in_a_single_mesh() {
        const SIDE: usize = 17;
        let points: Vec<_> = (0..SIDE * SIDE)
            .flat_map(|i| [(i % SIDE) as f32, (i / SIDE) as f32, 0.0])
            .collect();
        let faces: Vec<_> = (0..SIDE - 1)
            .flat_map(|y| {
                (0..SIDE - 1).flat_map(move |x| {
                    let i = y * SIDE + x;
                    [[i, i + 1, i + SIDE], [i + 1, i + SIDE + 1, i + SIDE]]
                })
            })
            .collect();
        let corners: Vec<_> = faces.iter().flatten().map(|&v| v as i32).collect();
        let offsets: Vec<_> = (0..=corners.len() as i32).step_by(3).collect();
        let input = (&points[..], &corners[..], &offsets[..]);
        let partition = Partition::build(&faces, &vec![[0., 0., 1.]; faces.len()], SIDE * SIDE);
        let run = |flexible| {
            regional_lod(
                input,
                383,
                Mode::Quotas {
                    policy: Allocation::Uniform,
                    flexible,
                },
            )
            .unwrap()
        };
        let (mesh, report) = run(false);
        let (flex, flex_report) = run(true);
        assert!(flex.1.len() < mesh.1.len());
        assert_eq!(flex.1.len() / 3, 384); // Only two-face interior collapses are legal.
        assert_eq!(flex_report.iter().map(|r| r.2).sum::<usize>(), 384);
        assert!(
            flex_report
                .iter()
                .any(|r| r.1.is_some_and(|budget| r.2 < budget))
        );
        let (control, control_report) = regional_lod(input, 383, Mode::SeamsOnly).unwrap();
        assert_eq!(
            crate::topology::edge_counts(control.1.as_chunks::<3>().0),
            (64, 0, 0)
        );
        assert!(control_report.iter().all(|r| r.1.is_none()));
        let (soft, soft_report) = regional_lod(input, 383, Mode::Soft { strength: 0.0 }).unwrap();
        assert_eq!(
            soft,
            simplify(
                &points,
                &corners,
                &offsets,
                383,
                true,
                Some(45.0),
                DEFAULT_CONTOUR
            )
            .unwrap()
            .0
        );
        assert_eq!(
            soft_report.iter().map(|r| r.2).sum::<usize>(),
            soft.1.len() / 3
        );
        assert_eq!(
            crate::topology::edge_counts(flex.1.as_chunks::<3>().0),
            (64, 0, 0)
        );
        assert!(report.len() > 1);
        assert!(report.iter().map(|r| r.0).sum::<usize>() > mesh.1.len() / 3);
        assert_eq!(report.iter().map(|r| r.2).sum::<usize>(), mesh.1.len() / 3);
        assert_eq!(
            crate::topology::edge_counts(mesh.1.as_chunks::<3>().0),
            (64, 0, 0)
        );

        let edge_keys = |tris: &[[usize; 3]]| {
            tris.iter()
                .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
                .map(|mut edge| {
                    edge.sort_unstable();
                    edge
                })
                .collect::<Vec<_>>()
        };
        let mut owners = std::collections::HashMap::new();
        let seams: Vec<_> = edge_keys(&faces)
            .into_iter()
            .zip(partition.labels.iter().flat_map(|&id| [id; 3]))
            .filter_map(|(edge, id)| {
                owners
                    .insert(edge, id)
                    .filter(|&old| old != id)
                    .map(|_| edge)
            })
            .collect();
        let output_tris: Vec<_> = flex
            .1
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                t.map(|id| {
                    let [x, y, _] = flex.0.as_chunks::<3>().0[id as usize];
                    y as usize * SIDE + x as usize
                })
            })
            .collect();
        let output_edges = edge_keys(&output_tris);
        assert!(!seams.is_empty());
        assert!(
            seams
                .iter()
                .all(|edge| output_edges.iter().filter(|e| *e == edge).count() == 2)
        );
    }

    #[test]
    fn regional_solver_matches_single_patch_and_neutral_baseline() {
        let p = [
            1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.,
        ];
        let f = [
            4, 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 5, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3,
        ];
        let o = [0, 3, 6, 9, 12, 15, 18, 21, 24];
        let patch = Patch::from_bounds([0., -2., -2., 2., 2., 2.]).unwrap();
        let run = |strategy| {
            simplify(&p, &f, &o, 4, true, Some(45.), strategy)
                .unwrap()
                .0
        };
        let strong = [(patch, 4.)];
        let neutral = [(patch, 2.)];
        assert_eq!(
            run(Strategy::Regions(&strong)),
            run(Strategy::Patch(patch, 4.))
        );
        assert_eq!(run(Strategy::Regions(&neutral)), run(DEFAULT_CONTOUR));
    }

    #[test]
    fn interior_vertex_can_collapse_into_fixed_rim_without_changing_boundary() {
        let p = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0.5, 0.5, 0.];
        let f = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
        let (mesh, profile) =
            simplify(&p, &f, &[0, 3, 6, 9, 12], 2, true, None, DEFAULT_CONTOUR).unwrap();
        assert_eq!(profile.locked_vertices, 4);
        assert_eq!(mesh.1.len(), 6);
        assert_eq!(
            crate::topology::edge_counts(mesh.1.as_chunks::<3>().0),
            (4, 0, 0)
        );
        assert!(
            p[..12]
                .as_chunks::<3>()
                .0
                .iter()
                .all(|v| mesh.0.as_chunks::<3>().0.contains(v))
        );
    }

    #[test]
    fn chain_retains_collapses_that_would_overshoot_an_intermediate_budget() {
        let points = [
            1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.,
        ];
        let faces = [
            4, 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 5, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3,
        ];
        let offsets = [0, 3, 6, 9, 12, 15, 18, 21, 24];
        let input = (&points[..], &faces[..], &offsets[..]);
        let (levels, _) = simplify_chain(input, &[9, 7, 4], true, None, DEFAULT_CONTOUR).unwrap();
        assert_eq!(
            levels.iter().map(|m| m.1.len() / 3).collect::<Vec<_>>(),
            [8, 8, 4]
        );
        let (single, _) =
            simplify(&points, &faces, &offsets, 4, true, None, DEFAULT_CONTOUR).unwrap();
        assert_eq!(levels[2], single);
        for invalid in [&[][..], &[4, 6], &[4, 4], &[0], &[2_000_001]] {
            assert!(simplify_chain(input, invalid, true, None, DEFAULT_CONTOUR).is_err());
        }
    }

    #[test]
    fn contour_penalizes_crossing_projected_edge() {
        let q = contour_quadric(
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
            [0.5; 3],
        );
        let along = [0.5, 0., 0., 1.];
        let across = [0.5, 0.25, 0., 1.];
        assert_eq!(product(q, along, along), 0.0);
        assert!(product(q, across, across) > 0.0);
        assert_eq!(
            contour_quadric(
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 1.],
                [0., 0., 1.],
                [0.5; 3]
            ),
            [0.; 10]
        );
    }

    fn run(
        points: &[f32],
        faces: &[i32],
        target: usize,
        rim: bool,
        sharp: Option<f64>,
    ) -> MeshBuffers {
        simplify(
            points,
            faces,
            &(0..=faces.len() as i32).step_by(3).collect::<Vec<_>>(),
            target,
            rim,
            sharp,
            Strategy::Cached,
        )
        .unwrap()
        .0
    }

    #[test]
    fn preserves_open_rim_but_can_shorten_it_when_requested() {
        let points = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        let faces = [0, 1, 2, 0, 2, 3];
        assert_eq!(run(&points, &faces, 1, true, None).1.len(), 6);
        assert_eq!(run(&points, &faces, 1, false, None).1.len(), 3);
    }

    #[test]
    fn sharp_fold_keeps_its_edge() {
        let points = [0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let faces = [0, 1, 2, 1, 0, 3];
        assert_eq!(run(&points, &faces, 1, false, Some(45.)).1.len(), 6);
        assert_eq!(run(&points, &faces, 1, false, None).1.len(), 3);
    }

    #[test]
    fn soft_sharp_can_reduce_a_fold_without_unlocking_a_protected_rim() {
        let points = [0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let faces = [0, 1, 2, 1, 0, 3];
        for (preserve_rim, expected) in [(false, 3), (true, 6)] {
            let (mesh, _) = simplify(
                &points,
                &faces,
                &[0, 3, 6],
                1,
                preserve_rim,
                Some(45.),
                Strategy::SoftSharp,
            )
            .unwrap();
            assert_eq!(mesh.1.len(), expected);
        }
    }

    #[test]
    fn closed_octahedron_simplifies_to_manifold_tetrahedron() {
        let points = [
            1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.,
        ];
        let faces = [
            4, 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 5, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3,
        ];
        let out = run(&points, &faces, 2, true, None);
        assert_eq!(out.0.len(), 12);
        assert_eq!(out.1.len(), 12);
        assert_eq!(out, run(&points, &faces, 2, true, None));
        let mut edges = std::collections::BTreeMap::new();
        for t in out.1.as_chunks::<3>().0 {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        assert!(
            edges
                .iter()
                .all(|(&(a, b), &n)| n == 1 && edges.get(&(b, a)) == Some(&1))
        );
    }

    #[test]
    fn rejects_nontriangles_and_cleans_invalid_triangles() {
        let points = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        assert!(
            simplify(
                &points,
                &[0, 1, 2, 3],
                &[0, 4],
                1,
                false,
                None,
                Strategy::Cached
            )
            .is_err()
        );
        assert_eq!(
            run(&points, &[0, 1, 2, 2, 1, 0, 0, 0, 3], 8, true, None).1,
            [0, 1, 2]
        );
    }

    #[test]
    fn optimal_point_solves_full_rank_planes_and_rejects_distant_solution() {
        // Squared distance to the intersection of x=0, y=1/2, z=0.
        let q = [1., 0., 0., 0., 1., 0., -0.5, 1., 0., 0.25];
        let p = optimal_point(q, [-0.5, 0., 0.], [0.5, 0., 0.]).unwrap();
        assert_eq!(p, [0., 0.5, 0.]);
        assert!(optimal_point(q, [-0.1, 0., 0.], [0.1, 0., 0.]).is_none());
        assert!(optimal_point([0.; 10], [-0.5, 0., 0.], [0.5, 0., 0.]).is_none());
    }

    #[test]
    fn cached_queue_preserves_baseline_output_on_closed_mesh() {
        let points = [
            1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.,
        ];
        let faces = [
            4, 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 5, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3,
        ];
        let offsets = (0..=faces.len() as i32).step_by(3).collect::<Vec<_>>();
        let run = |strategy| {
            simplify(&points, &faces, &offsets, 4, true, None, strategy)
                .unwrap()
                .0
        };
        assert_eq!(run(Strategy::Baseline), run(Strategy::Cached));
        let mesh = run(Strategy::Optimal);
        assert_eq!(mesh.2.len(), 5);
        validate_surface(&mesh.0, &mesh.1, &mesh.2).unwrap();
    }
}
