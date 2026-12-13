/// Dimensionless features measured on the original mesh, before any collapse.
pub(crate) struct EdgeFeatures {
    /// Sine of half the angle between the two unit face normals.
    pub bend: f64,
    /// Mean dispersion of incident normals at the two endpoints.
    pub roughness: f64,
    /// Mean incident triangle area divided by the mesh-wide mean area.
    pub relative_area: f64,
}

impl EdgeFeatures {
    /// A bounded heuristic baseline for a future learned weighting policy.
    pub fn contour_weight(&self) -> f64 {
        let shape = (2.0 * self.bend + 4.0 * self.roughness).clamp(0.0, 1.0);
        let detail = (1.0 - self.relative_area).clamp(0.0, 1.0);
        0.5 + 3.5 * (0.8 * shape + 0.2 * detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn favors_bent_and_densely_sampled_areas() {
        let weight = |bend, roughness, relative_area| {
            EdgeFeatures {
                bend,
                roughness,
                relative_area,
            }
            .contour_weight()
        };
        assert!(weight(0.3, 0.03, 1.0) > weight(0.0, 0.0, 1.0));
        assert!(weight(0.3, 0.03, 0.25) > weight(0.3, 0.03, 1.0));
        assert!((0.5..=4.0).contains(&weight(1.0, 1.0, 0.0)));
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Patch {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Patch {
    pub fn from_bounds([x0, y0, z0, x1, y1, z1]: [f64; 6]) -> Result<Self, &'static str> {
        let min = [x0, y0, z0];
        let max = [x1, y1, z1];
        if min
            .into_iter()
            .zip(max)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a >= b)
        {
            return Err(
                "Границы области должны быть конечными и строго возрастающими по каждой оси.",
            );
        }
        Ok(Self { min, max })
    }

    pub fn contains(&self, p: [f64; 3]) -> bool {
        (0..3).all(|i| self.min[i] <= p[i] && p[i] < self.max[i])
    }
}
