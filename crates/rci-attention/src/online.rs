//! Tiled causal online softmax with bounded score storage and f64 accumulation.
use crate::{AttentionError, CausalConfig, finite};
use rci_tensor::{TensorShape, TensorView, TensorViewMut};

pub const KEY_TILE: usize = 32;

/// One value accumulator and at most one key tile per query/head, reused across
/// the request. No full score row or matrix. Empty queries require no scratch.
pub fn workspace_elements(
    config: CausalConfig,
    q: &TensorShape,
    k: &TensorShape,
    v: &TensorShape,
    out: &TensorShape,
) -> Result<usize, AttentionError> {
    config.workspace_elements(q, k, v, out)?;
    if q.dimensions()[0] == 0 {
        return Ok(0);
    }
    v.dimensions()[2]
        .checked_add(k.dimensions()[0].min(KEY_TILE))
        .ok_or(AttentionError::WorkspaceOverflow)
}

/// Validate all shapes, absolute positions, scratch and finite inputs, including
/// masked future keys, before writes. Supports validated strided/broadcast views.
pub fn validate(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace_len: usize,
    output_shape: &TensorShape,
) -> Result<usize, AttentionError> {
    let required = workspace_elements(
        config,
        q.metadata().shape(),
        k.metadata().shape(),
        v.metadata().shape(),
        output_shape,
    )?;
    if workspace_len < required {
        return Err(AttentionError::WorkspaceTooSmall {
            required,
            actual: workspace_len,
        });
    }
    finite(q, "q")?;
    finite(k, "k")?;
    finite(v, "v")?;
    Ok(required)
}

/// Output causal MHA/GQA using tile-local maxima and online rescaling of the
/// running denominator/value sum. Dot products and all reductions use f64;
/// rounding order differs from `causal`. Only final outputs round to FP32.
/// No allocation or threading; scratch beyond the required prefix is untouched.
pub fn causal(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), AttentionError> {
    let required = validate(q, k, v, config, workspace.len(), out.metadata().shape())?;
    let qd = q.metadata().shape().dimensions();
    if qd[0] == 0 {
        return Ok(());
    }
    let kd = k.metadata().shape().dimensions();
    let vd = v.metadata().shape().dimensions();
    let (accumulator, scores) = workspace[..required].split_at_mut(vd[2]);
    let group = qd[1] / kd[1];
    // Contiguous views avoid per-element metadata/index checks after validation.
    let qc = q.as_contiguous_slice();
    let kc = k.as_contiguous_slice();
    let vc = v.as_contiguous_slice();
    for t in 0..qd[0] {
        let position = u64::from(config.query_start()) + t as u64;
        let visible = usize::try_from(position - u64::from(config.key_start()) + 1)
            .unwrap_or(usize::MAX)
            .min(kd[0]);
        for h in 0..qd[1] {
            let kv = h / group;
            let mut maximum = f64::NEG_INFINITY;
            let mut denominator = 0.;
            accumulator.fill(0.);
            for start in (0..visible).step_by(KEY_TILE) {
                let count = (visible - start).min(KEY_TILE);
                let mut tile_maximum = f64::NEG_INFINITY;
                for (offset, score) in scores[..count].iter_mut().enumerate() {
                    let s = start + offset;
                    let mut dot = 0.;
                    for c in 0..qd[2] {
                        let a = qc.map_or_else(
                            || *q.get(&[t, h, c]).unwrap(),
                            |x| x[(t * qd[1] + h) * qd[2] + c],
                        );
                        let b = kc.map_or_else(
                            || *k.get(&[s, kv, c]).unwrap(),
                            |x| x[(s * kd[1] + kv) * kd[2] + c],
                        );
                        dot += f64::from(a) * f64::from(b);
                    }
                    *score = dot * f64::from(config.scale());
                    tile_maximum = tile_maximum.max(*score);
                }
                let next_maximum = maximum.max(tile_maximum);
                let rescale = (maximum - next_maximum).exp();
                denominator *= rescale;
                for sum in accumulator.iter_mut() {
                    *sum *= rescale;
                }
                for (offset, score) in scores[..count].iter().enumerate() {
                    let s = start + offset;
                    let weight = (*score - next_maximum).exp();
                    denominator += weight;
                    for (c, sum) in accumulator.iter_mut().enumerate() {
                        let value = vc.map_or_else(
                            || *v.get(&[s, kv, c]).unwrap(),
                            |x| x[(s * vd[1] + kv) * vd[2] + c],
                        );
                        *sum += weight * f64::from(value);
                    }
                }
                maximum = next_maximum;
            }
            for (c, &sum) in accumulator.iter().enumerate() {
                *out.get_mut(&[t, h, c]).unwrap() = (sum / denominator) as f32;
            }
        }
    }
    Ok(())
}
