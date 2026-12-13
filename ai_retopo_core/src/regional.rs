use std::collections::{HashMap, VecDeque};

const UNASSIGNED: usize = usize::MAX;

#[derive(Clone, Copy)]
pub(crate) enum Allocation {
    Uniform,
    Detail,
}

#[derive(Clone, Copy)]
pub(crate) enum Mode {
    Quotas { policy: Allocation, flexible: bool },
    SeamsOnly,
    Soft { strength: f64 },
}

pub(crate) struct Partition {
    pub labels: Vec<usize>,
    pub seams: Vec<bool>,
    pub counts: Vec<usize>,
    pub detail: Vec<f64>,
}

impl Partition {
    pub fn detail_weights(&self, strength: f64) -> Vec<f64> {
        let total = self.counts.iter().sum::<usize>() as f64;
        let mean = self
            .counts
            .iter()
            .zip(&self.detail)
            .map(|(&count, &detail)| count as f64 * detail)
            .sum::<f64>()
            / total;
        // Relative contrast is bounded so that low-variation meshes stay stable.
        self.detail
            .iter()
            .map(|&detail| {
                let contrast = ((detail - mean) / mean.max(0.05)).clamp(-1.0, 1.0);
                (strength * contrast).exp2()
            })
            .collect()
    }

    pub fn build(faces: &[[usize; 3]], normals: &[[f64; 3]], vertices: usize) -> Self {
        let chunk = faces.len().div_ceil(8).max(64);
        let mut edges = HashMap::new();
        let mut adjacent = vec![[UNASSIGNED; 3]; faces.len()];
        for (f, t) in faces.iter().enumerate() {
            for i in 0..3 {
                let (u, v) = (t[i], t[(i + 1) % 3]);
                let entry = edges.entry([u.min(v), u.max(v)]).or_insert((f, i, 0usize));
                entry.2 += 1;
                let (g, j, count) = *entry;
                if count == 2 {
                    adjacent[f][i] = g;
                    adjacent[g][j] = f;
                } else if count == 3 {
                    let previous = adjacent[g][j];
                    adjacent[g][j] = UNASSIGNED;
                    adjacent[previous]
                        .iter_mut()
                        .filter(|n| **n == g)
                        .for_each(|n| *n = UNASSIGNED);
                }
            }
        }
        drop(edges);
        let mut labels = vec![UNASSIGNED; faces.len()];
        let mut counts = Vec::new();
        let mut detail = Vec::new();
        let mut frontier = VecDeque::new();
        for seed in 0..faces.len() {
            if labels[seed] != UNASSIGNED {
                continue;
            }
            let id = counts.len();
            let mut count = 1;
            let mut bend = 0.0;
            labels[seed] = id;
            frontier.push_back(seed);
            while let Some(f) = frontier.pop_front() {
                let mut max_bend: f64 = 0.0;
                for &g in &adjacent[f] {
                    if g == UNASSIGNED {
                        continue;
                    }
                    let cosine = normals[f]
                        .into_iter()
                        .zip(normals[g])
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                    max_bend = max_bend.max((0.5 * (1.0 - cosine.clamp(-1.0, 1.0))).sqrt());
                    if count < chunk && labels[g] == UNASSIGNED {
                        labels[g] = id;
                        count += 1;
                        frontier.push_back(g);
                    }
                }
                bend += max_bend;
            }
            counts.push(count);
            detail.push(bend / count as f64);
        }
        // A capped flood fill can strand small islands along its front.
        // Absorb each small component through an actual shared edge.
        let mut contacts = vec![Vec::new(); counts.len()];
        for (f, neighbors) in adjacent.iter().enumerate() {
            for &g in neighbors {
                if g != UNASSIGNED && labels[f] != labels[g] {
                    contacts[labels[f]].push(labels[g]);
                }
            }
        }
        let mut parents: Vec<_> = (0..counts.len()).collect();
        let mut order = parents.clone();
        order.sort_unstable_by_key(|&id| (counts[id], id));
        for id in order {
            if parents[id] != id || counts[id] >= chunk / 4 {
                continue;
            }
            let neighbor = contacts[id]
                .iter()
                .map(|&g| root(&parents, g))
                .filter(|&g| g != id)
                .max_by_key(|&g| (counts[g], std::cmp::Reverse(g)));
            if let Some(g) = neighbor {
                detail[g] = (detail[g] * counts[g] as f64 + detail[id] * counts[id] as f64)
                    / (counts[g] + counts[id]) as f64;
                counts[g] += counts[id];
                parents[id] = g;
                let inherited = std::mem::take(&mut contacts[id]);
                contacts[g].extend(inherited);
            }
        }
        let mut compact = vec![UNASSIGNED; counts.len()];
        let mut compact_counts = Vec::new();
        let mut compact_detail = Vec::new();
        for id in &mut labels {
            let g = root(&parents, *id);
            if compact[g] == UNASSIGNED {
                compact[g] = compact_counts.len();
                compact_counts.push(counts[g]);
                compact_detail.push(detail[g]);
            }
            *id = compact[g];
        }
        let mut owner = vec![UNASSIGNED; vertices];
        let mut seams = vec![false; vertices];
        for (&id, t) in labels.iter().zip(faces) {
            for &v in t {
                seams[v] |= owner[v] != UNASSIGNED && owner[v] != id;
                owner[v] = id;
            }
        }
        Self {
            labels,
            seams,
            counts: compact_counts,
            detail: compact_detail,
        }
    }

    pub fn budgets(&self, faces: &[[usize; 3]], target: usize, policy: Allocation) -> Vec<usize> {
        let mut floors = vec![1; self.counts.len()];
        let mut pinned = vec![0; self.counts.len()];
        for (t, &id) in faces.iter().zip(&self.labels) {
            if t.iter().all(|&v| self.seams[v]) {
                pinned[id] += 1;
            }
        }
        for (floor, count) in floors.iter_mut().zip(pinned) {
            *floor = (*floor).max(count);
        }
        allocate(&self.counts, &floors, &self.detail, target, policy)
    }
}

fn root(parents: &[usize], mut id: usize) -> usize {
    while parents[id] != id {
        id = parents[id];
    }
    id
}

fn allocate(
    counts: &[usize],
    floors: &[usize],
    detail: &[f64],
    target: usize,
    policy: Allocation,
) -> Vec<usize> {
    let target = target.min(counts.iter().sum());
    if target <= floors.iter().sum() {
        return floors.to_vec();
    }
    let mut budget = floors.to_vec();
    let shares: Vec<_> = counts
        .iter()
        .zip(detail)
        .map(|(&n, &bend)| {
            n as f64
                * match policy {
                    Allocation::Uniform => 1.0,
                    Allocation::Detail => 1.0 + 8.0 * bend,
                }
        })
        .collect();
    // Water-fill subject to regional capacity, then round by largest remainder.
    let (mut lo, mut hi) = (0.0, 1.0);
    let extra = target - floors.iter().sum::<usize>();
    let capacity = |i: usize| (counts[i] - floors[i]) as f64;
    for _ in 0..52 {
        let mid = (lo + hi) * 0.5;
        let sum = shares
            .iter()
            .enumerate()
            .map(|(i, w)| (mid * w).min(capacity(i)))
            .sum::<f64>();
        if sum <= extra as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut ranks = Vec::new();
    let mut remaining = extra;
    for (i, &weight) in shares.iter().enumerate() {
        let ideal = (lo * weight).min(capacity(i));
        let n = (ideal.floor() as usize).min(remaining);
        budget[i] += n;
        remaining -= n;
        if budget[i] < counts[i] {
            ranks.push((i, ideal - n as f64));
        }
    }
    ranks.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for &(i, _) in &ranks {
        if remaining == 0 {
            break;
        }
        budget[i] += 1;
        remaining -= 1;
    }
    budget
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_preserves_budget_and_favors_detail() {
        let counts = [100, 100];
        let floors = [8, 8];
        let detail = [0.0, 0.5];
        assert_eq!(
            allocate(&counts, &floors, &detail, 80, Allocation::Uniform),
            [40, 40]
        );
        let weighted = allocate(&counts, &floors, &detail, 80, Allocation::Detail);
        assert_eq!(weighted.iter().sum::<usize>(), 80);
        assert!(weighted[1] > weighted[0]);
        assert_eq!(
            allocate(&counts, &floors, &detail, 10, Allocation::Detail),
            floors
        );
        assert_eq!(
            allocate(&counts, &floors, &detail, 200, Allocation::Detail),
            counts
        );
    }

    #[test]
    fn vertex_only_contact_is_not_a_connected_region() {
        let p = Partition::build(&[[0, 1, 2], [0, 3, 4]], &[[0., 0., 1.]; 2], 5);
        assert_eq!(p.labels, [0, 1]);
        assert_eq!(p.seams, [true, false, false, false, false]);
    }
}
