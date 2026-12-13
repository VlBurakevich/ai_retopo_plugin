use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::Instant;

mod adaptive;
mod cluster;
mod gnn;
mod mesh;
mod metrics;
mod mixed;
mod planner;
mod quality;
mod refine;
mod regional;
mod simplify;
mod topology;

use mesh::{MeshBuffers, validate_surface};

const MESH_API_VERSION: u32 = 15;

fn copy_buffer<T: Element>(py: Python<'_>, buffer: &PyBuffer<T>) -> PyResult<Vec<T>> {
    if buffer.dimensions() != 1 || !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "Ожидается непрерывный одномерный буфер.",
        ));
    }

    buffer.to_vec(py)
}

fn inspect_surface(
    name: &str,
    positions: &[f32],
    corner_vertices: &[i32],
    face_offsets: &[i32],
) -> Result<String, &'static str> {
    validate_surface(positions, corner_vertices, face_offsets)?;

    let vertex_count = positions.len() / 3;
    let face_count = face_offsets.len() - 1;
    let corner_count = corner_vertices.len();

    Ok(format!(
        "Rust принял «{name}»: вершин — {vertex_count}, \
         граней — {face_count}, углов — {corner_count}."
    ))
}
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct RetopoOptions {
    target_face_count: u32,
    face_type: String,
    symmetry_axis: String,
    preserve_boundary: bool,
    preserve_sharp: bool,
    sharp_angle_degrees: f64,
}

impl RetopoOptions {
    fn validate(&self) -> Result<(), &'static str> {
        if !(1..=2_000_000).contains(&self.target_face_count) {
            return Err("Целевое число граней должно быть от 1 до 2 000 000.");
        }
        if !matches!(self.face_type.as_str(), "QUADS" | "TRIANGLES" | "MIXED") {
            return Err("Неизвестный тип граней.");
        }
        if !matches!(self.symmetry_axis.as_str(), "NONE" | "X" | "Y" | "Z") {
            return Err("Неизвестная ось симметрии.");
        }
        if !(0.0..=180.0).contains(&self.sharp_angle_degrees) {
            return Err("Порог резкости должен быть от 0 до 180 градусов.");
        }
        Ok(())
    }
}

#[pyfunction]
fn inspect_mesh(
    py: Python<'_>,
    name: String,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
) -> PyResult<String> {
    options.validate().map_err(PyValueError::new_err)?;

    let positions = copy_buffer(py, &positions)?;
    let corner_vertices = copy_buffer(py, &corner_vertices)?;
    let face_offsets = copy_buffer(py, &face_offsets)?;

    py.detach(move || {
        let mesh = inspect_surface(&name, &positions, &corner_vertices, &face_offsets)?;
        Ok::<_, &'static str>(format!(
            "{mesh} Цель: {}; тип: {}; симметрия: {}; \
             границы: {}; перегибы: {}; порог: {:.1}°.",
            options.target_face_count,
            options.face_type,
            options.symmetry_axis,
            if options.preserve_boundary {
                "да"
            } else {
                "нет"
            },
            if options.preserve_sharp {
                "да"
            } else {
                "нет"
            },
            options.sharp_angle_degrees,
        ))
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn roundtrip_mesh(
    py: Python<'_>,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
) -> PyResult<MeshBuffers> {
    options.validate().map_err(PyValueError::new_err)?;

    let positions = copy_buffer(py, &positions)?;
    let corner_vertices = copy_buffer(py, &corner_vertices)?;
    let face_offsets = copy_buffer(py, &face_offsets)?;

    py.detach(move || {
        validate_surface(&positions, &corner_vertices, &face_offsets)?;
        Ok::<_, &'static str>((positions, corner_vertices, face_offsets))
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (positions, corner_vertices, face_offsets, options, *, refine_surface=false, adaptive=false))]
fn simplify_mesh(
    py: Python<'_>,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
    refine_surface: bool,
    adaptive: bool,
) -> PyResult<MeshBuffers> {
    run_simplify(
        py,
        positions,
        corner_vertices,
        face_offsets,
        options,
        lod_strategy(refine_surface, adaptive)?,
    )
    .map(|(mesh, _, _)| mesh)
}

fn lod_strategy(refine_surface: bool, adaptive: bool) -> PyResult<simplify::Strategy<'static>> {
    match (refine_surface, adaptive) {
        (true, true) => Err(PyValueError::new_err("Выберите один режим качества LOD.")),
        (true, false) => Ok(simplify::Strategy::Refined),
        (false, true) => Ok(simplify::Strategy::Adaptive),
        (false, false) => Ok(simplify::DEFAULT_CONTOUR),
    }
}

fn run_simplify(
    py: Python<'_>,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
    strategy: simplify::Strategy<'_>,
) -> PyResult<(MeshBuffers, simplify::Profile, f64)> {
    options.validate().map_err(PyValueError::new_err)?;
    if options.face_type != "TRIANGLES" || options.symmetry_axis != "NONE" {
        return Err(PyValueError::new_err(
            "Треугольный LOD поддерживает только TRIANGLES без симметрии.",
        ));
    }
    let start = Instant::now();
    let positions = copy_buffer(py, &positions)?;
    let corners = copy_buffer(py, &corner_vertices)?;
    let offsets = copy_buffer(py, &face_offsets)?;
    let input_copy_ms = start.elapsed().as_secs_f64() * 1000.0;
    py.detach(move || {
        simplify::simplify(
            &positions,
            &corners,
            &offsets,
            options.target_face_count as usize,
            options.preserve_boundary,
            options
                .preserve_sharp
                .then_some(options.sharp_angle_degrees),
            strategy,
        )
    })
    .map(|(mesh, profile)| (mesh, profile, input_copy_ms))
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (positions, corner_vertices, face_offsets, options, budgets, *, refine_surface=false, adaptive=false))]
#[allow(clippy::too_many_arguments)] // Preserve the shared Python buffer and keyword interface.
fn simplify_lod_chain(
    py: Python<'_>,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
    budgets: Vec<usize>,
    refine_surface: bool,
    adaptive: bool,
) -> PyResult<Vec<MeshBuffers>> {
    let strategy = lod_strategy(refine_surface, adaptive)?;
    options.validate().map_err(PyValueError::new_err)?;
    if options.face_type != "TRIANGLES" || options.symmetry_axis != "NONE" {
        return Err(PyValueError::new_err(
            "Треугольный LOD поддерживает только TRIANGLES без симметрии.",
        ));
    }
    let positions = copy_buffer(py, &positions)?;
    let corners = copy_buffer(py, &corner_vertices)?;
    let offsets = copy_buffer(py, &face_offsets)?;
    py.detach(move || {
        simplify::simplify_chain(
            (&positions, &corners, &offsets),
            &budgets,
            options.preserve_boundary,
            options
                .preserve_sharp
                .then_some(options.sharp_angle_degrees),
            strategy,
        )
    })
    .map(|(levels, _)| levels)
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn profile_simplify_mesh<'py>(
    py: Python<'py>,
    positions: PyBuffer<f32>,
    corner_vertices: PyBuffer<i32>,
    face_offsets: PyBuffer<i32>,
    options: RetopoOptions,
    strategy: &str,
) -> PyResult<(MeshBuffers, Bound<'py, PyDict>)> {
    let strategy = match strategy {
        "baseline" => simplify::Strategy::Baseline,
        "cached" => simplify::Strategy::Cached,
        "optimal" => simplify::Strategy::Optimal,
        "area" => simplify::Strategy::Area,
        "curvature" => simplify::Strategy::Curvature,
        "contour-light" => simplify::Strategy::Contour(0.1),
        "contour" => simplify::Strategy::Contour(0.5),
        "contour-4" => simplify::Strategy::Contour(4.0),
        "contour-strong" => simplify::DEFAULT_CONTOUR,
        "refined-area" => simplify::Strategy::Refined,
        "refined-contour" => simplify::Strategy::RefinedContour(0.5),
        "refined-contour-strong" => simplify::Strategy::RefinedContour(2.0),
        "adaptive" => simplify::Strategy::Adaptive,
        "soft-sharp" => simplify::Strategy::SoftSharp,
        _ => return Err(PyValueError::new_err("Неизвестная стратегия упрощения.")),
    };
    let (mesh, p, input_copy_ms) = run_simplify(
        py,
        positions,
        corner_vertices,
        face_offsets,
        options,
        strategy,
    )?;
    let stats = PyDict::new(py);
    for (name, value) in [
        ("input_copy_ms", input_copy_ms),
        ("build_ms", p.build_ms),
        ("features_ms", p.features_ms),
        ("seed_ms", p.seed_ms),
        ("collapse_ms", p.collapse_ms),
        ("output_ms", p.output_ms),
        ("refine_ms", p.refine_ms),
    ] {
        stats.set_item(name, value)?;
    }
    for (name, value) in [
        ("pushed", p.pushed),
        ("popped", p.popped),
        ("stale", p.stale),
        ("rejected", p.rejected),
        ("rejected_budget", p.rejected_budget),
        ("rejected_topology", p.rejected_topology),
        ("rejected_geometry", p.rejected_geometry),
        ("locked_vertices", p.locked_vertices),
        ("irregular_vertices", p.irregular_vertices),
        ("boundary_vertices", p.boundary_vertices),
        ("collapsed", p.collapsed),
        ("compacted", p.compacted),
        ("peak_queue", p.peak_queue),
    ] {
        stats.set_item(name, value)?;
    }
    Ok((mesh, stats))
}

type PyMesh = (PyBuffer<f32>, PyBuffer<i32>, PyBuffer<i32>);

#[pyfunction]
#[pyo3(signature = (source, quads, triangles, layers=None))]
fn fit_quad_positions(
    py: Python<'_>,
    source: PyMesh,
    quads: PyMesh,
    triangles: PyMesh,
    layers: Option<Vec<gnn::Layer>>,
) -> PyResult<(Vec<f32>, f64)> {
    let (p, c, o) = read_mesh(py, source)?;
    let (qp, qc, qo) = read_mesh(py, quads)?;
    let (tp, tc, to) = read_mesh(py, triangles)?;
    py.detach(move || {
        gnn::fit_quad_positions(
            (&p, &c, &o),
            (&qp, &qc, &qo),
            (&tp, &tc, &to),
            layers.as_deref(),
        )
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn guard_quad_fit(
    py: Python<'_>,
    quads: PyMesh,
    fitted: PyBuffer<f32>,
) -> PyResult<(Vec<f32>, f64)> {
    let (p, c, o) = read_mesh(py, quads)?;
    let fitted = copy_buffer(py, &fitted)?;
    py.detach(move || gnn::guard_quads((&p, &c, &o), &fitted))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn merge_quads(py: Python<'_>, source: PyMesh) -> PyResult<MeshBuffers> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || mixed::merge((&p, &c, &o)))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (source, lod, layers=None))]
fn fit_demo_lod(
    py: Python<'_>,
    source: PyMesh,
    lod: PyMesh,
    layers: Option<Vec<gnn::Layer>>,
) -> PyResult<MeshBuffers> {
    let (p, c, o) = read_mesh(py, source)?;
    let lod = read_mesh(py, lod)?;
    py.detach(move || gnn::fit((&p, &c, &o), lod, layers.as_deref()))
        .map_err(PyValueError::new_err)
}

/// Offline API: the policy proposes gains, Rust performs all mesh updates.
#[pyfunction]
fn fit_lod_steps(
    py: Python<'_>,
    source: PyMesh,
    lod: PyMesh,
    samples: usize,
    policy: Bound<'_, PyAny>,
) -> PyResult<MeshBuffers> {
    if samples > 1_000_000 {
        return Err(PyValueError::new_err("Too many fit probes requested"));
    }
    let (p, c, o) = read_mesh(py, source)?;
    mesh::validate_surface(&p, &c, &o).map_err(PyValueError::new_err)?;
    if o.windows(2).any(|p| p[1] - p[0] != 3) {
        return Err(PyValueError::new_err("Fit requires a triangular source"));
    }
    let mut lod = read_mesh(py, lod)?;
    let locks = simplify::fit_locks((&lod.0, &lod.1, &lod.2)).map_err(PyValueError::new_err)?;
    let mut error = None;
    let result = refine::refine_with(&p, &c, &mut lod, &locks, samples, &mut |rows, probes| {
        policy
            .call1((rows.to_vec(), probes.to_vec()))
            .and_then(|value| value.extract())
            .map_err(|exc| {
                error = Some(exc);
                "Gain policy failed"
            })
    });
    if let Some(exc) = error {
        return Err(exc);
    }
    result.map_err(PyValueError::new_err)?;
    Ok(lod)
}

#[pyfunction]
fn clean_triangles(py: Python<'_>, source: PyMesh) -> PyResult<MeshBuffers> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || simplify::clean_triangles((&p, &c, &o)))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn quality_predict(
    features: [f64; quality::INPUTS],
    mean: [f64; quality::INPUTS],
    scale: [f64; quality::INPUTS],
    layers: Vec<quality::Layer>,
) -> PyResult<[f64; quality::OUTPUTS]> {
    quality::predict(features, mean, scale, &layers).map_err(PyValueError::new_err)
}

#[pyfunction]
fn quality_lods(
    py: Python<'_>,
    source: PyMesh,
    budgets: Vec<usize>,
    method: &str,
) -> PyResult<Vec<MeshBuffers>> {
    use simplify::Strategy;
    let strategy = match method {
        "contour" => Strategy::Contour(0.5),
        "refined-area" => Strategy::Refined,
        "refined-contour" => Strategy::RefinedContour(0.5),
        "refined-contour-strong" => Strategy::RefinedContour(2.0),
        _ => return Err(PyValueError::new_err("Unknown quality pipeline")),
    };
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || simplify::simplify_chain((&p, &c, &o), &budgets, true, Some(45.0), strategy))
        .map(|(levels, _)| levels)
        .map_err(PyValueError::new_err)
}

type RankResult = (MeshBuffers, Vec<simplify::RankEvent>);

#[pyfunction]
fn rank_probe(
    py: Python<'_>,
    source: PyMesh,
    budget: usize,
    checkpoint: usize,
    choice: usize,
) -> PyResult<RankResult> {
    if choice >= 4 {
        return Err(PyValueError::new_err("Candidate index must be 0..3"));
    }
    run_ranked(
        py,
        source,
        budget,
        simplify::Ranking::Probe { checkpoint, choice },
    )
}

#[pyfunction]
fn rank_lod(
    py: Python<'_>,
    source: PyMesh,
    budget: usize,
    coefficients: simplify::RankFeatures,
    min_gain: f64,
    interval: usize,
) -> PyResult<RankResult> {
    if interval == 0
        || !min_gain.is_finite()
        || min_gain < 0.0
        || coefficients.iter().any(|w| !w.is_finite() || w.abs() > 1e6)
    {
        return Err(PyValueError::new_err("Invalid ranking policy"));
    }
    run_ranked(
        py,
        source,
        budget,
        simplify::Ranking::Policy {
            coefficients,
            min_gain,
            interval,
        },
    )
}

fn run_ranked(
    py: Python<'_>,
    source: PyMesh,
    budget: usize,
    ranking: simplify::Ranking,
) -> PyResult<RankResult> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || simplify::ranked_lod((&p, &c, &o), budget, ranking))
        .map_err(PyValueError::new_err)
}

type PlanResult = (MeshBuffers, bool, usize);

#[pyclass]
struct LodPlanner(planner::Planner);

#[pymethods]
impl LodPlanner {
    #[new]
    fn new(py: Python<'_>, source: PyMesh) -> PyResult<Self> {
        let (p, c, o) = read_mesh(py, source)?;
        py.detach(move || planner::Planner::new((&p, &c, &o)))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn features(&self) -> Vec<[f64; 4]> {
        self.0.features()
    }

    fn solve(&self, py: Python<'_>, budget: usize, actions: Vec<u8>) -> PyResult<PlanResult> {
        py.detach(|| self.0.solve(budget, &actions))
            .map_err(PyValueError::new_err)
    }
}

type RegionalRun = (MeshBuffers, simplify::RegionReport);

#[pyfunction]
#[pyo3(signature = (source, budget, policy, *, flexible=false))]
fn simplify_regional_lod(
    py: Python<'_>,
    source: PyMesh,
    budget: usize,
    policy: &str,
    flexible: bool,
) -> PyResult<RegionalRun> {
    use regional::{Allocation, Mode};
    let mode = match policy {
        "uniform" => Mode::Quotas {
            policy: Allocation::Uniform,
            flexible,
        },
        "detail" => Mode::Quotas {
            policy: Allocation::Detail,
            flexible,
        },
        "seams" if !flexible => Mode::SeamsOnly,
        "soft" if !flexible => Mode::Soft { strength: 1.0 },
        "soft-strong" if !flexible => Mode::Soft { strength: 2.0 },
        _ => {
            return Err(PyValueError::new_err(
                "Допустимые политики: uniform, detail, seams, soft, soft-strong; flexible доступен только для квот.",
            ));
        }
    };
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || simplify::regional_lod((&p, &c, &o), budget, mode))
        .map_err(PyValueError::new_err)
}

type PatchRun = (Vec<MeshBuffers>, usize, [f64; 3]);

#[pyfunction]
fn patch_features(
    py: Python<'_>,
    source: PyMesh,
    bounds: Vec<[f64; 6]>,
) -> PyResult<simplify::PatchFeatures> {
    if bounds.len() > 27 {
        return Err(PyValueError::new_err("Поддерживается до 27 областей."));
    }
    let patches = bounds
        .into_iter()
        .map(adaptive::Patch::from_bounds)
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyValueError::new_err)?;
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || simplify::patch_features((&p, &c, &o), &patches))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn simplify_regions(
    py: Python<'_>,
    source: PyMesh,
    budget: usize,
    regions: Vec<([f64; 6], f64)>,
) -> PyResult<MeshBuffers> {
    if regions.len() > 27 {
        return Err(PyValueError::new_err("Поддерживается до 27 областей."));
    }
    let mut patches: Vec<(adaptive::Patch, f64)> = Vec::new();
    for (bounds, weight) in regions {
        if !matches!(weight, 0.5 | 2.0 | 4.0) {
            return Err(PyValueError::new_err(
                "Вес должен быть одним из 0,5 / 2 / 4.",
            ));
        }
        let patch = adaptive::Patch::from_bounds(bounds).map_err(PyValueError::new_err)?;
        if patches.iter().any(|(other, _)| {
            (0..3).all(|i| patch.min[i] < other.max[i] && other.min[i] < patch.max[i])
        }) {
            return Err(PyValueError::new_err("Области не должны пересекаться."));
        }
        patches.push((patch, weight));
    }
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || {
        simplify::simplify(
            &p,
            &c,
            &o,
            budget,
            true,
            Some(45.0),
            simplify::Strategy::Regions(&patches),
        )
    })
    .map(|(mesh, _)| mesh)
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (source, target, *, preserve_boundary=false))]
fn cluster_mesh(
    py: Python<'_>,
    source: PyMesh,
    target: usize,
    preserve_boundary: bool,
) -> PyResult<MeshBuffers> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || cluster::simplify((&p, &c, &o), target, preserve_boundary))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn topology_counts(py: Python<'_>, source: PyMesh) -> PyResult<(usize, usize, usize)> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || {
        mesh::validate_surface(&p, &c, &o)?;
        if o.windows(2).any(|p| p[1] - p[0] != 3) {
            return Err("Ожидается треугольная сетка.");
        }
        Ok(topology::edge_counts(c.as_chunks::<3>().0))
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn weld_positions(py: Python<'_>, source: PyMesh) -> PyResult<MeshBuffers> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || mesh::weld_positions((&p, &c, &o)))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn select_patches(py: Python<'_>, source: PyMesh) -> PyResult<Vec<[f64; 6]>> {
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || metrics::select_patches((&p, &c, &o)))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn simplify_patch(
    py: Python<'_>,
    source: PyMesh,
    budgets: Vec<usize>,
    bounds: [f64; 6],
    weight: f64,
) -> PyResult<PatchRun> {
    if !(0.5..=4.0).contains(&weight) {
        return Err(PyValueError::new_err("Вес должен быть от 0,5 до 4,0."));
    }
    let patch = adaptive::Patch::from_bounds(bounds).map_err(PyValueError::new_err)?;
    let (p, c, o) = read_mesh(py, source)?;
    py.detach(move || {
        let (levels, profile) = simplify::simplify_chain(
            (&p, &c, &o),
            &budgets,
            true,
            Some(45.0),
            simplify::Strategy::Patch(patch, weight),
        )?;
        if profile.patch_edges == 0 {
            return Err("В области нет контурных рёбер для эксперимента.");
        }
        Ok((
            levels,
            profile.patch_edges,
            profile
                .patch_feature_sum
                .map(|v| v / profile.patch_edges as f64),
        ))
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn compare_patch(
    py: Python<'_>,
    source: PyMesh,
    result: PyMesh,
    bounds: [f64; 6],
    samples: usize,
    seed: u64,
) -> PyResult<[metrics::SampleStats; 3]> {
    let patch = adaptive::Patch::from_bounds(bounds).map_err(PyValueError::new_err)?;
    let (a, b) = (read_mesh(py, source)?, read_mesh(py, result)?);
    py.detach(move || {
        metrics::compare_patch((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), patch, samples, seed)
    })
    .map_err(PyValueError::new_err)
}

fn read_mesh(py: Python<'_>, (p, c, o): PyMesh) -> PyResult<MeshBuffers> {
    Ok((
        copy_buffer(py, &p)?,
        copy_buffer(py, &c)?,
        copy_buffer(py, &o)?,
    ))
}

#[pyfunction]
fn compare_surfaces(
    py: Python<'_>,
    source: PyMesh,
    result: PyMesh,
    samples: usize,
) -> PyResult<(f64, f64, f64)> {
    let (a, b) = (read_mesh(py, source)?, read_mesh(py, result)?);
    py.detach(move || metrics::compare((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), samples))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (source, result, resolution, regions, frame=None))]
fn compare_silhouettes(
    py: Python<'_>,
    source: PyMesh,
    result: PyMesh,
    resolution: usize,
    regions: Vec<metrics::Region>,
    frame: Option<[f64; 6]>,
) -> PyResult<metrics::Silhouette> {
    let (a, b) = (read_mesh(py, source)?, read_mesh(py, result)?);
    py.detach(move || {
        metrics::silhouette(
            (&a.0, &a.1, &a.2),
            (&b.0, &b.1, &b.2),
            resolution,
            &regions,
            frame,
        )
    })
    .map_err(PyValueError::new_err)
}

#[pymodule]
fn ai_retopo_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_quad_positions, m)?)?;
    m.add_function(wrap_pyfunction!(guard_quad_fit, m)?)?;
    m.add_function(wrap_pyfunction!(merge_quads, m)?)?;
    m.add_function(wrap_pyfunction!(fit_demo_lod, m)?)?;
    m.add_function(wrap_pyfunction!(fit_lod_steps, m)?)?;
    m.add_function(wrap_pyfunction!(clean_triangles, m)?)?;
    m.add_function(wrap_pyfunction!(quality_predict, m)?)?;
    m.add_function(wrap_pyfunction!(quality_lods, m)?)?;
    m.add_function(wrap_pyfunction!(rank_probe, m)?)?;
    m.add_function(wrap_pyfunction!(rank_lod, m)?)?;
    m.add_class::<LodPlanner>()?;
    m.add("MESH_API_VERSION", MESH_API_VERSION)?;
    m.add_function(wrap_pyfunction!(inspect_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_lod_chain, m)?)?;
    m.add_function(wrap_pyfunction!(profile_simplify_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(compare_surfaces, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_patch, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_regions, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_regional_lod, m)?)?;
    m.add_function(wrap_pyfunction!(patch_features, m)?)?;
    m.add_function(wrap_pyfunction!(select_patches, m)?)?;
    m.add_function(wrap_pyfunction!(weld_positions, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(topology_counts, m)?)?;
    m.add_function(wrap_pyfunction!(compare_patch, m)?)?;
    m.add_function(wrap_pyfunction!(compare_silhouettes, m)?)?;
    Ok(())
}
