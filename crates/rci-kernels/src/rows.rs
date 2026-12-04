//! Rank-two decoder helpers. Vector operators retain their rank-one contracts.
use crate::{KernelError, validation};
use rci_tensor::{TensorView, TensorViewMut};

/// Equal-shape matrix addition without broadcasting.
pub fn add(
    a: &TensorView<'_, f32>,
    b: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (rows, width) = validation::matrices(
        "add_rows",
        &[
            (a.metadata(), "a"),
            (b.metadata(), "b"),
            (out.metadata(), "out"),
        ],
    )?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    for i in 0..rows {
        for j in 0..width {
            *out.get_mut(&[i, j]).unwrap() = *a.get(&[i, j]).unwrap() + *b.get(&[i, j]).unwrap();
        }
    }
    Ok(())
}
/// Rowwise weighted RMSNorm, sharing one rank-one weight vector across rows.
/// Reduction uses increasing-channel f32 sums; extreme squares may overflow.
pub fn rms_norm(
    input: &TensorView<'_, f32>,
    weight: &TensorView<'_, f32>,
    epsilon: f32,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (rows, width) =
        validation::rms_rows(input.metadata(), weight.metadata(), epsilon, out.metadata())?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    for i in 0..rows {
        let mut sum = 0f32;
        for j in 0..width {
            let x = *input.get(&[i, j]).unwrap();
            sum += x * x;
        }
        let inverse = 1. / (sum / width as f32 + epsilon).sqrt();
        for j in 0..width {
            *out.get_mut(&[i, j]).unwrap() =
                (*input.get(&[i, j]).unwrap() * inverse) * *weight.get(&[j]).unwrap();
        }
    }
    Ok(())
}
/// Equal-shape matrix silu(gate)*up, with the vector SiLU infinity limits.
pub fn swiglu(
    gate: &TensorView<'_, f32>,
    up: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (rows, width) = validation::matrices(
        "swiglu_rows",
        &[
            (gate.metadata(), "gate"),
            (up.metadata(), "up"),
            (out.metadata(), "out"),
        ],
    )?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    for i in 0..rows {
        for j in 0..width {
            *out.get_mut(&[i, j]).unwrap() =
                crate::scalar::silu_value(*gate.get(&[i, j]).unwrap()) * *up.get(&[i, j]).unwrap();
        }
    }
    Ok(())
}
/// Copy between contiguous equal-element-count shapes, in logical storage order.
/// This owns a distinct output allocation; it is not a view or in-place reshape.
pub fn reshape(
    input: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    validation::reshape(input.metadata(), out.metadata())?;
    out.as_contiguous_slice_mut()
        .expect("validated contiguous output")
        .copy_from_slice(
            input
                .as_contiguous_slice()
                .expect("validated contiguous input"),
        );
    Ok(())
}
