//! Safe checked entry point for contiguous FP32 AVX2/NEON implementations.
//! Vector reductions use lane-wise FP32 sums, so rounding differs from scalar
//! increasing-index sums. GEMM retains increasing K order, without FMA. No
//! approximate transcendental functions, payload allocations or threads are used.
#![allow(unsafe_code)]
use crate::{KernelError, registry::Request};
use rci_tensor::Layout;
#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "aarch64")]
use aarch64 as native;
#[cfg(target_arch = "x86_64")]
use x86_64 as native;

/// Checks process usability, including the operating system's AVX state.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}
/// Execute only supported contiguous requests, after full semantic validation.
/// This safe API independently checks features even when called without a
/// registry. An unavailable feature, unsupported operation or strided operand
/// returns an error without writing output. All lengths, including tails and
/// zero-sized shapes, are accepted for supported operations.
pub fn run(request: Request<'_, '_>) -> Result<Option<f32>, KernelError> {
    request.validate()?;
    if request
        .operands()
        .iter()
        .any(|(m, _)| m.layout() != Layout::Contiguous)
    {
        return Err(KernelError::InvalidLayout { operation: "simd" });
    }
    if !available() {
        return Err(KernelError::KernelUnavailable);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        // SAFETY: runtime CPU+OS usability is checked above; each request has
        // validated ranks/dimensions and contiguous, bounds-checked views.
        // Rust enforces exclusive output and shared inputs; unaligned accesses
        // require only f32 alignment. Private backends guard vector tails and
        // access no global mutable state, so concurrent independent calls are safe.
        unsafe {
            match request {
                Request::Add { a, b, out } | Request::AddRows { a, b, out } => {
                    native::binary(
                        a.as_contiguous_slice().unwrap(),
                        b.as_contiguous_slice().unwrap(),
                        out.as_contiguous_slice_mut().unwrap(),
                        false,
                    );
                }
                Request::Multiply { a, b, out } => {
                    native::binary(
                        a.as_contiguous_slice().unwrap(),
                        b.as_contiguous_slice().unwrap(),
                        out.as_contiguous_slice_mut().unwrap(),
                        true,
                    );
                }
                Request::Scale { input, factor, out } => {
                    native::scale(
                        input.as_contiguous_slice().unwrap(),
                        factor,
                        out.as_contiguous_slice_mut().unwrap(),
                    );
                }
                Request::Dot { a, b } => {
                    return Ok(Some(native::dot(
                        a.as_contiguous_slice().unwrap(),
                        b.as_contiguous_slice().unwrap(),
                    )));
                }
                Request::Gemm { a, b, out } => {
                    let ad = a.metadata().shape().dimensions();
                    let n = b.metadata().shape().dimensions()[1];
                    native::gemm(
                        a.as_contiguous_slice().unwrap(),
                        b.as_contiguous_slice().unwrap(),
                        out.as_contiguous_slice_mut().unwrap(),
                        ad[0],
                        ad[1],
                        n,
                    );
                }
                Request::Gemv { a, x, out } => {
                    let dims = a.metadata().shape().dimensions();
                    let matrix = a.as_contiguous_slice().unwrap();
                    let x = x.as_contiguous_slice().unwrap();
                    let y = out.as_contiguous_slice_mut().unwrap();
                    for (row, value) in y.iter_mut().enumerate() {
                        *value = native::dot(&matrix[row * dims[1]..(row + 1) * dims[1]], x);
                    }
                }
                _ => return Err(KernelError::KernelUnavailable),
            }
        }
        Ok(None)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Err(KernelError::KernelUnavailable)
    }
}
