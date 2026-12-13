use parry3d_f64::{math::Vector, query::PointQuery, shape::TriMesh};

use crate::{adaptive::Patch, mesh::validate_surface};

struct Surface {
    mesh: TriMesh,
    areas: Vec<f64>,
}

impl Surface {
    fn new((positions, indices, offsets): (&[f32], &[i32], &[i32])) -> Result<Self, &'static str> {
        validate_surface(positions, indices, offsets)?;
        if offsets.windows(2).any(|p| p[1] - p[0] != 3) {
            return Err("Метрика ожидает треугольники.");
        }
        let vertices: Vec<_> = positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&p| Vector::from_array(p.map(f64::from)))
            .collect();
        let mut triangles = Vec::new();
        let mut areas = Vec::new();
        let mut total = 0.0;
        for &t in indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| vertices[i as usize]);
            let area = (b - a).cross(c - a).length() * 0.5;
            if area > 0.0 {
                total += area;
                areas.push(total);
                triangles.push(t.map(|i| i as u32));
            }
        }
        let mesh = TriMesh::new(vertices, triangles)
            .map_err(|_| "Не удалось построить поверхность для сравнения.")?;
        Ok(Self { mesh, areas })
    }

    fn sample(&self, seed: &mut u64) -> Vector {
        let mut unit = || {
            // SplitMix64; fixed streams for reproducible sampling across runs.
            *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
        };
        let target = unit() * self.areas[self.areas.len() - 1];
        let i = self
            .areas
            .partition_point(|&area| area <= target)
            .min(self.areas.len() - 1);
        let [a, b, c] = self.mesh.indices()[i].map(|v| self.mesh.vertices()[v as usize]);
        let (mut u, mut v) = (unit(), unit());
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        a + (b - a) * u + (c - a) * v
    }
}

pub(crate) type Buffers<'a> = (&'a [f32], &'a [i32], &'a [i32]);

pub(crate) type Region = (usize, [f64; 4]);
pub(crate) type Silhouette = (
    usize,
    [([usize; 2], [Option<f64>; 5]); 3],
    Vec<Option<f64>>,
    Option<f64>,
);

fn raster(
    mesh: &TriMesh,
    basis: [Vector; 2],
    center: Vector,
    scale: f64,
    size: usize,
) -> Vec<bool> {
    let vertices: Vec<_> = mesh
        .vertices()
        .iter()
        .map(|p| basis.map(|axis| (*p - center).dot(axis) * scale + size as f64 * 0.5))
        .collect();
    let mut mask = vec![false; size * size];
    let edge = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    for &tri in mesh.indices() {
        let [a, mut b, mut c] = tri.map(|i| vertices[i as usize]);
        let area = edge(a, b, c);
        if area == 0.0 {
            continue;
        }
        if area < 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        let pixels = |axis: usize| {
            let lo = a[axis].min(b[axis]).min(c[axis]);
            let hi = a[axis].max(b[axis]).max(c[axis]);
            let limit = |v: f64| v.clamp(0.0, size as f64) as usize;
            limit((lo - 0.5).ceil())..limit((hi + 0.5).floor())
        };
        let xs = pixels(0);
        for y in pixels(1) {
            for x in xs.clone() {
                let i = y * size + x;
                if mask[i] {
                    continue;
                }
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                mask[i] = edge(a, b, p) >= 0.0 && edge(b, c, p) >= 0.0 && edge(c, a, p) >= 0.0;
            }
        }
    }
    mask
}

pub(crate) fn silhouette(
    source: Buffers<'_>,
    result: Buffers<'_>,
    size: usize,
    regions: &[Region],
    frame: Option<[f64; 6]>,
) -> Result<Silhouette, &'static str> {
    if !(64..=2048).contains(&size) {
        return Err("Разрешение силуэта должно быть от 64 до 2048.");
    }
    if regions.len() > 32
        || regions.iter().any(|&(view, [u0, v0, u1, v1])| {
            view >= 3 || !(0.0 <= u0 && u0 < u1 && u1 <= 1.0 && 0.0 <= v0 && v0 < v1 && v1 <= 1.0)
        })
    {
        return Err("Ожидается до 32 областей с корректными координатами от 0 до 1.");
    }
    let a = Surface::new(source)?.mesh;
    let b = Surface::new(result)?.mesh;
    let bounds = a.local_aabb();
    let axis = (0..3)
        .max_by(|&i, &j| bounds.extents()[i].total_cmp(&bounds.extents()[j]))
        .unwrap();
    // Fit both meshes so that outward deviation is counted, not clipped.
    let mesh_lo = bounds.mins.min(b.local_aabb().mins);
    let mesh_hi = bounds.maxs.max(b.local_aabb().maxs);
    let (lo, hi) = if let Some([x0, y0, z0, x1, y1, z1]) = frame {
        let lo = Vector::new(x0, y0, z0);
        let hi = Vector::new(x1, y1, z1);
        if !lo.is_finite()
            || !hi.is_finite()
            || !lo.cmple(mesh_lo).all()
            || !hi.cmpge(mesh_hi).all()
        {
            return Err("Кадр должен вмещать обе поверхности.");
        }
        (lo, hi)
    } else {
        (mesh_lo, mesh_hi)
    };
    let center = (lo + hi) * 0.5;
    let scale = (size as f64 - 2.0) / (hi - lo).max_element();
    let mut regional = vec![None; regions.len()];
    let views = [([0, 1], 0), ([0, 2], 1), ([1, 2], 2)].map(|(axes, view)| {
        let basis = axes.map(|i| [Vector::X, Vector::Y, Vector::Z][i]);
        let reference = raster(&a, basis, center, scale, size);
        let candidate = raster(&b, basis, center, scale, size);
        for (index, &(_, [u0, v0, u1, v1])) in
            regions.iter().enumerate().filter(|(_, r)| r.0 == view)
        {
            let pixel_range = |axis: usize, start: f64, end: f64| {
                let to_pixel = |t: f64| {
                    let coord = bounds.mins[axis] + t * bounds.extents()[axis];
                    ((coord - center[axis]) * scale + size as f64 * 0.5 - 0.5)
                        .ceil()
                        .clamp(0.0, size as f64) as usize
                };
                to_pixel(start)..to_pixel(end)
            };
            let xs = pixel_range(axes[0], u0, u1);
            let mut union = 0;
            let mut diff = 0;
            for y in pixel_range(axes[1], v0, v1) {
                for x in xs.clone() {
                    let i = y * size + x;
                    union += usize::from(reference[i] || candidate[i]);
                    diff += usize::from(reference[i] != candidate[i]);
                }
            }
            regional[index] = (union > 0).then(|| 100.0 * diff as f64 / union as f64);
        }
        let mut union = [0; 5];
        let mut diff = [0; 5];
        for (i, (a, b)) in reference.into_iter().zip(candidate).enumerate() {
            if !(a || b) {
                continue;
            }
            union[0] += 1;
            diff[0] += usize::from(a != b);
            if let Some(position) = axes.iter().position(|&i| i == axis) {
                let pixel = if position == 0 { i % size } else { i / size };
                let coord = (pixel as f64 + 0.5 - size as f64 * 0.5) / scale + center[axis];
                let band = (((coord - bounds.mins[axis]) / bounds.extents()[axis] * 4.0) as usize)
                    .min(3)
                    + 1;
                union[band] += 1;
                diff[band] += usize::from(a != b);
            }
        }
        (
            axes,
            std::array::from_fn(|i| {
                (union[i] > 0).then(|| 100.0 * diff[i] as f64 / union[i] as f64)
            }),
        )
    });
    let diagonal_basis = [
        Vector::new(1.0, -1.0, 0.0).normalize(),
        Vector::new(-1.0, -1.0, 2.0).normalize(),
    ];
    let extents = hi - lo;
    let diagonal_span = diagonal_basis
        .map(|v| v.abs().dot(extents))
        .into_iter()
        .fold(0.0_f64, f64::max);
    let scale = (size as f64 - 2.0) / diagonal_span;
    let a = raster(&a, diagonal_basis, center, scale, size);
    let b = raster(&b, diagonal_basis, center, scale, size);
    let (diff, union) = a.into_iter().zip(b).fold((0, 0), |(diff, union), (a, b)| {
        (diff + usize::from(a != b), union + usize::from(a || b))
    });
    Ok((
        axis,
        views,
        regional,
        (union > 0).then(|| 100.0 * diff as f64 / union as f64),
    ))
}

pub(crate) fn compare(
    source: Buffers<'_>,
    result: Buffers<'_>,
    count: usize,
) -> Result<(f64, f64, f64), &'static str> {
    if !(1..=1_000_000).contains(&count) {
        return Err("Число точек на поверхность должно быть от 1 до 1 000 000.");
    }
    let a = Surface::new(source)?;
    let b = Surface::new(result)?;
    let diagonal = a.mesh.local_aabb().extents().length();
    let mut errors = Vec::with_capacity(2 * count);
    for (from, to, mut seed) in [(&a, &b, 10), (&b, &a, 23)] {
        for _ in 0..count {
            let p = from.sample(&mut seed);
            let nearest = to.mesh.project_local_point(p, false).point;
            errors.push(p.distance(nearest) * (100.0 / diagonal));
        }
    }
    errors.sort_unstable_by(f64::total_cmp);
    let rms = (errors.iter().map(|d| d * d).sum::<f64>() / errors.len() as f64).sqrt();
    Ok((
        rms,
        errors[(95 * errors.len()).div_ceil(100) - 1],
        errors[errors.len() - 1],
    ))
}

pub(crate) type SampleStats = (usize, f64, f64);

/// Select occupied, disjoint cells spanning low to high normal dispersion.
pub(crate) fn select_patches(source: Buffers<'_>) -> Result<Vec<[f64; 6]>, &'static str> {
    const GRID: usize = 3;
    let surface = Surface::new(source)?;
    let bounds = surface.mesh.local_aabb();
    let extents = bounds.extents();
    let margin = extents.max_element() * 1e-7;
    let lo = bounds.mins - Vector::splat(margin);
    let step = (bounds.maxs + Vector::splat(margin) - lo) / GRID as f64;
    let mut cells = [(0.0, Vector::ZERO); GRID * GRID * GRID];
    for &face in surface.mesh.indices() {
        let [a, b, c] = face.map(|i| surface.mesh.vertices()[i as usize]);
        let center = (a + b + c) / 3.0;
        let normal = (b - a).cross(c - a);
        let [x, y, z] = ((center - lo) / step)
            .to_array()
            .map(|t| (t as usize).min(GRID - 1));
        let cell = &mut cells[x + GRID * (y + GRID * z)];
        cell.0 += normal.length();
        cell.1 += normal;
    }
    let total = cells.iter().map(|c| c.0).sum::<f64>();
    let mut candidates: Vec<_> = cells
        .iter()
        .enumerate()
        .filter(|&(_, &(area, _))| area >= total * 0.025)
        .map(|(i, &(area, normal))| (i, (1.0 - normal.length() / area).clamp(0.0, 1.0)))
        .collect();
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let last = candidates.len() - 1; // At least one of the 27 cells carries >= 1/27 of the area.
    let mut ranks = vec![0, last / 2, last];
    ranks.dedup();
    Ok(ranks
        .into_iter()
        .map(|rank| {
            let i = candidates[rank].0;
            let cell = Vector::new(
                (i % GRID) as f64,
                (i / GRID % GRID) as f64,
                (i / (GRID * GRID)) as f64,
            );
            let [x0, y0, z0] = (lo + cell * step).to_array();
            let [x1, y1, z1] = (lo + (cell + Vector::ONE) * step).to_array();
            [x0, y0, z0, x1, y1, z1]
        })
        .collect())
}

/// Paired source-to-LOD probes: the same seed always samples the same source points,
/// independently of the LOD's triangle ordering or area distribution.
pub(crate) fn compare_patch(
    source: Buffers<'_>,
    result: Buffers<'_>,
    patch: Patch,
    count: usize,
    mut seed: u64,
) -> Result<[SampleStats; 3], &'static str> {
    if !(1..=1_000_000).contains(&count) {
        return Err("Число точек должно быть от 1 до 1 000 000.");
    }
    let a = Surface::new(source)?;
    let b = Surface::new(result)?;
    let scale = 100.0 / a.mesh.local_aabb().extents().length();
    let mut groups = [Vec::new(), Vec::new(), Vec::with_capacity(count)];
    for _ in 0..count {
        let p = a.sample(&mut seed);
        let distance = p.distance(b.mesh.project_local_point(p, false).point) * scale;
        groups[usize::from(!patch.contains(p.to_array()))].push(distance);
        groups[2].push(distance);
    }
    Ok(groups.map(|mut values| {
        let n = values.len();
        if n == 0 {
            return (0, 0.0, 0.0);
        }
        values.sort_unstable_by(f64::total_cmp);
        let rms = (values.iter().map(|d| d * d).sum::<f64>() / n as f64).sqrt();
        (n, rms, values[(95 * n).div_ceil(100) - 1])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_selection_handles_flat_surfaces_deterministically() {
        let positions = [0., 0., 0., 1., 0., 0., 0., 1., 0.];
        let input = (&positions[..], &[0, 1, 2][..], &[0, 3][..]);
        let selected = select_patches(input).unwrap();
        assert_eq!(selected, select_patches(input).unwrap());
        assert_eq!(selected.len(), 1);
        assert!(
            Patch::from_bounds(selected[0])
                .unwrap()
                .contains([1. / 3., 1. / 3., 0.])
        );
    }

    #[test]
    fn parallel_triangles_have_known_distance() {
        let a = [0., 0., 0., 1., 0., 0., 0., 1., 0.];
        let b = [0., 0., 1., 1., 0., 1., 0., 1., 1.];
        fn buffers(p: &[f32]) -> Buffers<'_> {
            (p, &[0, 1, 2], &[0, 3])
        }
        let (rms, p95, max) = compare(buffers(&a), buffers(&b), 256).unwrap();
        for d in [rms, p95, max] {
            assert!((d - 100.0 / 2.0_f64.sqrt()).abs() < 1e-10);
        }
        assert!(compare(buffers(&a), buffers(&a), 256).unwrap().2 < 1e-10);
        assert!(compare(buffers(&a), buffers(&[0.; 9]), 256).is_err());
    }

    #[test]
    fn patch_uses_same_source_probes_for_each_candidate() {
        let a = [0., 0., 0., 1., 0., 0., 0., 1., 0.];
        let b = [0., 0., 1., 1., 0., 1., 0., 1., 1.];
        let patch = Patch::from_bounds([0., 0., -1., 0.5, 1., 1.]).unwrap();
        let input = (&a[..], &[0, 1, 2][..], &[0, 3][..]);
        let same = compare_patch(input, input, patch, 256, 10).unwrap();
        let shifted = compare_patch(input, (&b, &[0, 1, 2], &[0, 3]), patch, 256, 10).unwrap();
        assert_eq!(same.map(|s| s.0), shifted.map(|s| s.0));
        assert_eq!(same[0].0 + same[1].0, 256);
        for (_, rms, p95) in shifted {
            assert!((rms - 100.0 / 2.0_f64.sqrt()).abs() < 1e-10);
            assert!((p95 - rms).abs() < 1e-10);
        }
    }

    #[test]
    fn silhouette_compares_coverage_and_reports_missing_views() {
        let square = [0., 0., 0., 2., 0., 0., 2., 1., 0., 0., 1., 0.];
        let a = (&square[..], &[0, 1, 2, 0, 2, 3][..], &[0, 3, 6][..]);
        let same = (&square[..], &[3, 1, 0, 2, 1, 3][..], &[0, 3, 6][..]);
        let half = (&square[..], &[0, 1, 2][..], &[0, 3][..]);
        let (axis, views, _, diagonal) = silhouette(a, same, 256, &[], None).unwrap();
        assert_eq!(axis, 0);
        assert_eq!(views[0].1, [Some(0.); 5]);
        assert_eq!(views[1].1, [None; 5]);
        assert_eq!(diagonal, Some(0.));
        let (_, views, regions, _) = silhouette(
            a,
            half,
            256,
            &[(0, [0.0, 0.0, 0.25, 0.75]), (0, [0.0, 0.75, 0.25, 1.0])],
            None,
        )
        .unwrap();
        assert!((views[0].1[0].unwrap() - 50.0).abs() < 0.5);
        assert_eq!(regions[1], Some(100.0));
    }
}
