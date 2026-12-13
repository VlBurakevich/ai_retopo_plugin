pub(crate) type MeshBuffers = (Vec<f32>, Vec<i32>, Vec<i32>);

/// Join exact position duplicates for geometry-only experiments on UV-split assets.
pub(crate) fn weld_positions(
    (positions, corners, offsets): (&[f32], &[i32], &[i32]),
) -> Result<MeshBuffers, &'static str> {
    validate_surface(positions, corners, offsets)?;
    let mut keys = std::collections::HashMap::new();
    let mut output = Vec::new();
    let mut remap = vec![-1; positions.len() / 3];
    let mut indices = Vec::with_capacity(corners.len());
    for &corner in corners {
        let index = corner as usize;
        if remap[index] < 0 {
            let p = positions.as_chunks::<3>().0[index];
            let key = p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
            remap[index] = *keys.entry(key).or_insert_with(|| {
                let id = (output.len() / 3) as i32;
                output.extend(p);
                id
            });
        }
        indices.push(remap[index]);
    }
    Ok((output, indices, offsets.to_vec()))
}

pub(crate) fn validate_surface(
    positions: &[f32],
    corner_vertices: &[i32],
    face_offsets: &[i32],
) -> Result<(), &'static str> {
    if positions.is_empty() || !positions.len().is_multiple_of(3) {
        return Err("Ожидается непустой массив координат XYZ.");
    }
    if positions.iter().any(|coord| !coord.is_finite()) {
        return Err("Координаты содержат NaN или бесконечность.");
    }
    if face_offsets.len() < 2 {
        return Err("В сетке нет граней.");
    }
    if face_offsets.first() != Some(&0)
        || face_offsets.last().and_then(|&n| usize::try_from(n).ok()) != Some(corner_vertices.len())
    {
        return Err("Смещения граней не соответствуют массиву углов.");
    }
    if face_offsets
        .windows(2)
        .any(|p| i64::from(p[1]) - i64::from(p[0]) < 3)
    {
        return Err("В каждой грани должно быть минимум три угла.");
    }
    if corner_vertices
        .iter()
        .any(|&i| i < 0 || i as usize >= positions.len() / 3)
    {
        return Err("Грань ссылается на несуществующую вершину.");
    }
    Ok(())
}
