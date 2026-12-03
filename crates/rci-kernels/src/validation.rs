use crate::KernelError;
use rci_tensor::TensorMetadata;

fn dimensions<'a>(
    metadata: &'a TensorMetadata,
    rank: usize,
    operand: &'static str,
) -> Result<&'a [usize], KernelError> {
    let actual = metadata.shape().rank();
    if actual != rank {
        return Err(KernelError::InvalidRank {
            operand,
            expected: rank,
            actual,
        });
    }
    Ok(metadata.shape().dimensions())
}

pub(crate) fn vectors(
    operation: &'static str,
    operands: &[(&TensorMetadata, &'static str)],
) -> Result<usize, KernelError> {
    let n = dimensions(operands[0].0, 1, operands[0].1)?[0];
    for &(metadata, name) in &operands[1..] {
        if dimensions(metadata, 1, name)?[0] != n {
            return Err(KernelError::ShapeMismatch { operation });
        }
    }
    Ok(n)
}
pub(crate) fn gemm(
    a: &TensorMetadata,
    b: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<(usize, usize, usize), KernelError> {
    let a = dimensions(a, 2, "a")?;
    let (m, k) = (a[0], a[1]);
    let b = dimensions(b, 2, "b")?;
    let n = b[1];
    if b[0] != k || dimensions(out, 2, "out")? != [m, n] {
        return Err(KernelError::ShapeMismatch { operation: "gemm" });
    }
    Ok((m, k, n))
}
pub(crate) fn gemv(
    a: &TensorMetadata,
    x: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<(usize, usize), KernelError> {
    let a = dimensions(a, 2, "a")?;
    let (m, k) = (a[0], a[1]);
    if dimensions(x, 1, "x")?[0] != k || dimensions(out, 1, "out")?[0] != m {
        return Err(KernelError::ShapeMismatch { operation: "gemv" });
    }
    Ok((m, k))
}
pub(crate) fn epsilon(epsilon: f32) -> Result<(), KernelError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(KernelError::InvalidEpsilon);
    }
    Ok(())
}
