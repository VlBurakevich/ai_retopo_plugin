use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MESH_API_VERSION: u32 = 3;

fn copy_buffer<T: Element>(py: Python<'_>, buffer: &PyBuffer<T>) -> PyResult<Vec<T>> {
    if buffer.dimensions() != 1 || !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "Ожидается непрерывный одномерный буфер.",
        ));
    }

    buffer.to_vec(py)
}

fn validate_surface(
    positions: &[f32],
    corner_vertices: &[i32],
    face_offsets: &[i32],
) -> Result<(), &'static str> {
    if positions.is_empty() || positions.len() % 3 != 0 {
        return Err("Ожидается непустой массив координат XYZ.");
    }
    if positions.iter().any(|coord| !coord.is_finite()) {
        return Err("Координаты содержат NaN или бесконечность.");
    }

    let vertex_count = positions.len() / 3;
    let corner_count = corner_vertices.len();

    if face_offsets.len() < 2 {
        return Err("В сетке нет граней.");
    }
    if face_offsets.first() != Some(&0)
        || face_offsets.last().and_then(|&n| usize::try_from(n).ok()) != Some(corner_count)
    {
        return Err("Смещения граней не соответствуют массиву углов.");
    }
    if face_offsets
        .windows(2)
        .any(|pair| i64::from(pair[1]) - i64::from(pair[0]) < 3)
    {
        return Err("В каждой грани должно быть минимум три угла.");
    }
    if corner_vertices
        .iter()
        .any(|&index| index < 0 || index as usize >= vertex_count)
    {
        return Err("Грань ссылается на несуществующую вершину.");
    }

    Ok(())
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
            if options.preserve_boundary { "да" } else { "нет" },
            if options.preserve_sharp { "да" } else { "нет" },
            options.sharp_angle_degrees,
        ))
    })
    .map_err(PyValueError::new_err)
}

type MeshBuffers = (Vec<f32>, Vec<i32>, Vec<i32>);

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

#[pymodule]
fn ai_retopo_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MESH_API_VERSION", MESH_API_VERSION)?;
    m.add_function(wrap_pyfunction!(inspect_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_mesh, m)?)?;
    Ok(())
}