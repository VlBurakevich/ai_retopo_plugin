use std::collections::HashMap;

#[derive(Default)]
struct Edge {
    faces: usize,
    forward: usize,
}

fn edges(faces: &[[i32; 3]]) -> HashMap<[i32; 2], Edge> {
    let mut edges = HashMap::<_, Edge>::new();
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let edge = edges.entry([u.min(v), u.max(v)]).or_default();
            edge.faces += 1;
            edge.forward += usize::from(u < v);
        }
    }
    edges
}

pub(crate) fn edge_counts(faces: &[[i32; 3]]) -> (usize, usize, usize) {
    let mut counts = (0, 0, 0);
    for edge in edges(faces).values() {
        counts.0 += usize::from(edge.faces == 1);
        counts.1 += usize::from(edge.faces > 2);
        counts.2 += usize::from(edge.faces == 2 && edge.forward != 1);
    }
    counts
}

/// Preserve the original triangles incident to an open edge. Pinning only
/// endpoints would still let the third corner collapse or cross the rim.
pub(crate) fn boundary_pins(faces: &[[i32; 3]], vertex_count: usize) -> Vec<bool> {
    let edges = edges(faces);
    let mut pins = vec![false; vertex_count];
    for &[a, b, c] in faces {
        if [(a, b), (b, c), (c, a)]
            .into_iter()
            .any(|(u, v)| edges[&[u.min(v), u.max(v)]].faces == 1)
        {
            for id in [a, b, c] {
                pins[id as usize] = true;
            }
        }
    }
    pins
}
