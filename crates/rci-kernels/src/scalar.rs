//! FP32 scalar references. Accumulation follows increasing reduction index in
//! f32, without explicit fused multiply-add. NaN and infinity follow IEEE
//! arithmetic; these routines do not reject nonfinite tensor values.

use crate::KernelError;
use crate::validation;
use rci_tensor::{TensorView, TensorViewMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Multiply,
}

/// Rank-one elementwise addition or multiplication, without implicit broadcasting.
pub fn elementwise(
    operation: BinaryOp,
    a: &TensorView<'_, f32>,
    b: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "elementwise",
        &[
            (a.metadata(), "a"),
            (b.metadata(), "b"),
            (out.metadata(), "out"),
        ],
    )?;
    for i in 0..n {
        let a = *a.get(&[i]).expect("validated vector index");
        let b = *b.get(&[i]).expect("validated vector index");
        *out.get_mut(&[i]).expect("validated output index") = match operation {
            BinaryOp::Add => a + b,
            BinaryOp::Multiply => a * b,
        };
    }
    Ok(())
}

/// Rank-one scaling. The scale may be any f32 value.
pub fn scale(
    input: &TensorView<'_, f32>,
    factor: f32,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "scale",
        &[(input.metadata(), "input"), (out.metadata(), "out")],
    )?;
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            *input.get(&[i]).expect("validated vector index") * factor;
    }
    Ok(())
}

/// Dot product of rank-one tensors. Empty vectors return positive zero.
pub fn dot(a: &TensorView<'_, f32>, b: &TensorView<'_, f32>) -> Result<f32, KernelError> {
    let n = validation::vectors("dot", &[(a.metadata(), "a"), (b.metadata(), "b")])?;
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += *a.get(&[i]).expect("validated vector index")
            * *b.get(&[i]).expect("validated vector index");
    }
    Ok(sum)
}

/// Overwrite `C[M,N] = A[M,K] * B[K,N]`. Supports transposed/padded views.
/// K=0 overwrites C with zero. M=0 or N=0 performs no writes.
pub fn gemm(
    a: &TensorView<'_, f32>,
    b: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (m, k, n) = validation::gemm(a.metadata(), b.metadata(), out.metadata())?;
    // Avoid iterating huge unused dimensions when an output axis is empty.
    if m == 0 || n == 0 {
        return Ok(());
    }
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += *a.get(&[i, p]).expect("validated matrix index")
                    * *b.get(&[p, j]).expect("validated matrix index");
            }
            *out.get_mut(&[i, j]).expect("validated output index") = sum;
        }
    }
    Ok(())
}

/// Overwrite `y[M] = A[M,K] * x[K]`. K=0 writes zero, M=0 writes nothing.
pub fn gemv(
    a: &TensorView<'_, f32>,
    x: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (m, k) = validation::gemv(a.metadata(), x.metadata(), out.metadata())?;
    for i in 0..m {
        let mut sum = 0.0f32;
        for p in 0..k {
            sum += *a.get(&[i, p]).expect("validated matrix index")
                * *x.get(&[p]).expect("validated vector index");
        }
        *out.get_mut(&[i]).expect("validated output index") = sum;
    }
    Ok(())
}

/// Rank-one weighted RMSNorm: `y[i] = (x[i] / sqrt(mean(x²)+epsilon)) * weight[i]`.
/// Epsilon must be finite and positive. Empty vectors are a no-op after validation.
/// Squaring/summing is f32; large inputs may overflow, as in the scalar oracle.
pub fn rms_norm(
    input: &TensorView<'_, f32>,
    weight: &TensorView<'_, f32>,
    epsilon: f32,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    validation::epsilon(epsilon)?;
    let n = validation::vectors(
        "rms_norm",
        &[
            (input.metadata(), "input"),
            (weight.metadata(), "weight"),
            (out.metadata(), "out"),
        ],
    )?;
    if n == 0 {
        return Ok(());
    }
    let mean_square = dot(input, input)? / n as f32;
    let inverse_rms = 1.0 / (mean_square + epsilon).sqrt();
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            (*input.get(&[i]).expect("validated vector index") * inverse_rms)
                * *weight.get(&[i]).expect("validated vector index");
    }
    Ok(())
}
