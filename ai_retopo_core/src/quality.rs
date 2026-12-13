//! Portable inference for the quality-policy MLP (ReLU hidden layers).

pub(crate) const INPUTS: usize = 6;
pub(crate) const OUTPUTS: usize = 8;
pub(crate) type Layer = (Vec<Vec<f64>>, Vec<f64>);

pub(crate) fn predict(
    features: [f64; INPUTS],
    mean: [f64; INPUTS],
    scale: [f64; INPUTS],
    layers: &[Layer],
) -> Result<[f64; OUTPUTS], &'static str> {
    if features.iter().chain(&mean).any(|x| !x.is_finite())
        || scale.iter().any(|s| !s.is_finite() || *s <= 0.0)
        || layers.is_empty()
        || layers.len() > 8
    {
        return Err("Invalid quality model inputs");
    }
    let mut x: Vec<_> = (0..INPUTS)
        .map(|i| (features[i] - mean[i]) / scale[i])
        .collect();
    for (i, (weights, bias)) in layers.iter().enumerate() {
        if bias.is_empty()
            || bias.len() > 128
            || weights.len() != x.len()
            || weights.iter().any(|row| row.len() != bias.len())
        {
            return Err("Invalid quality model dimensions");
        }
        let mut next = bias.clone();
        for (&value, row) in x.iter().zip(weights) {
            for (dst, weight) in next.iter_mut().zip(row) {
                *dst += value * weight;
            }
        }
        if next.iter().any(|x| !x.is_finite()) {
            return Err("Non-finite quality prediction");
        }
        if i + 1 < layers.len() {
            next.iter_mut().for_each(|v| *v = v.max(0.0));
        }
        x = next;
    }
    x.try_into()
        .map_err(|_| "Invalid quality model output size")
}
