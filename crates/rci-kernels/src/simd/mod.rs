//! Safe checked entry point for contiguous FP32 AVX2/NEON implementations.
//! Vector reductions use lane-wise FP32 sums, so rounding differs from scalar
//! increasing-index sums. GEMM retains increasing K order, without FMA. No
//! approximate transcendental functions, heap payload allocations or threads
//! are used. Packed GEMM uses explicitly reported fixed stack buffers.
#![allow(unsafe_code)]
use crate::{KernelError, registry::Request};
use rci_tensor::Layout;
const MR: usize = 4;
const KR: usize = 64;
#[cfg(target_arch = "x86_64")]
const NR: usize = 16;
#[cfg(not(target_arch = "x86_64"))]
const NR: usize = 8;
/// Explicit stack FP32 buffers only; excludes compiler frame/spill overhead.
pub const PACKED_STACK_BYTES: usize = (KR * NR + MR * NR) * 4;
#[derive(Clone, Copy)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct PackedTile {
    row: usize,
    k: usize,
    start: usize,
    rows: usize,
    depth: usize,
}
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
/// Checked blocked GEMM with per-call B packing and four-row reuse. Increasing
/// K order and separate multiply/add preserve the baseline GEMM arithmetic.
/// No heap allocation, retained packing, caller scratch or nested threads.
pub fn run_packed(request: Request<'_, '_>) -> Result<Option<f32>, KernelError> {
    run_packed_impl::<false>(request, &mut PackedGemmProfile::default())
}
/// Instrumented diagnostic only. Phase clocks perturb execution; these values
/// are not used in automatic dispatch or normal kernel latency measurements.
#[derive(Debug, Default)]
pub struct PackedGemmProfile {
    pub packing_ns: u128,
    /// Includes sum-tile staging, native compute and result copies.
    pub compute_ns: u128,
    pub panels: usize,
}
pub fn profile_packed(request: Request<'_, '_>) -> Result<PackedGemmProfile, KernelError> {
    let mut profile = PackedGemmProfile::default();
    run_packed_impl::<true>(request, &mut profile)?;
    Ok(profile)
}
fn run_packed_impl<const PROFILE: bool>(
    request: Request<'_, '_>,
    profile: &mut PackedGemmProfile,
) -> Result<Option<f32>, KernelError> {
    request.validate()?;
    if request
        .operands()
        .iter()
        .any(|(m, _)| m.layout() != Layout::Contiguous)
    {
        return Err(KernelError::InvalidLayout {
            operation: "packed_gemm",
        });
    }
    if !available() {
        return Err(KernelError::KernelUnavailable);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let Request::Gemm { a, b, out } = request else {
            return Err(KernelError::KernelUnavailable);
        };
        let dims = a.metadata().shape().dimensions();
        let (m, k, n) = (dims[0], dims[1], b.metadata().shape().dimensions()[1]);
        let a = a.as_contiguous_slice().unwrap();
        let b = b.as_contiguous_slice().unwrap();
        let out = out.as_contiguous_slice_mut().unwrap();
        out.fill(0.);
        if m == 0 || n == 0 || k == 0 {
            return Ok(None);
        }
        let mut packed = [0f32; KR * NR];
        let mut sums = [0f32; MR * NR];
        for col in (0..n).step_by(NR) {
            let columns = (n - col).min(NR);
            for start in (0..k).step_by(KR) {
                let depth = (k - start).min(KR);
                let packing_start = PROFILE.then(std::time::Instant::now);
                for p in 0..depth {
                    packed[p * NR..p * NR + columns].copy_from_slice(
                        &b[(start + p) * n + col..(start + p) * n + col + columns],
                    );
                    packed[p * NR + columns..(p + 1) * NR].fill(0.);
                }
                if let Some(start) = packing_start {
                    profile.packing_ns += start.elapsed().as_nanos();
                    profile.panels += 1;
                }
                let compute_start = PROFILE.then(std::time::Instant::now);
                for row in (0..m).step_by(MR) {
                    let rows = (m - row).min(MR);
                    for r in 0..rows {
                        sums[r * NR..r * NR + columns].copy_from_slice(
                            &out[(row + r) * n + col..(row + r) * n + col + columns],
                        );
                        sums[r * NR + columns..(r + 1) * NR].fill(0.);
                    }
                    // SAFETY: features and all matrix products/slices validate
                    // above. rows is 1..=4, depth 1..=64, row+rows<=m,
                    // start+depth<=k. Packed B has 64*NR elements and the
                    // exclusive sum tile has 4*NR. Native loads/stores are
                    // unaligned and bounded by these exact tile dimensions.
                    // Shared inputs cannot alias mutable sums; no pointers escape.
                    unsafe {
                        native::gemm_packed_tile(
                            a,
                            &packed,
                            &mut sums,
                            PackedTile {
                                row,
                                k,
                                start,
                                rows,
                                depth,
                            },
                        );
                    }
                    for r in 0..rows {
                        out[(row + r) * n + col..(row + r) * n + col + columns]
                            .copy_from_slice(&sums[r * NR..r * NR + columns]);
                    }
                }
                if let Some(start) = compute_start {
                    profile.compute_ns += start.elapsed().as_nanos();
                }
            }
        }
        Ok(None)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Err(KernelError::KernelUnavailable)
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
