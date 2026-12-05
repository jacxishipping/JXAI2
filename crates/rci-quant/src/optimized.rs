//! Opt-in fused Q4_0/Q8_0 SIMD computation with runtime-checked fallback.
//! Existing scalar methods are unchanged. Products use eight FP32 lane accumulators, so reduction rounding differs
//! from scalar. Scale/product operations stay separate; no FMA is required.
//! At most 32 FP32 products are staged on the stack. No heap or threads.
#![allow(unsafe_code)]
use crate::{QuantError, QuantFormat, QuantMatrix, exact};
#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantBackend {
    Scalar,
    Avx2,
    Neon,
}
/// Built-in executor. Callers cannot inject synthetic capabilities.
#[derive(Debug, Clone)]
pub struct QuantExecutor {
    backend: QuantBackend,
}
impl Default for QuantExecutor {
    fn default() -> Self {
        Self::new()
    }
}
impl QuantExecutor {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self {
                backend: QuantBackend::Avx2,
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self {
                backend: QuantBackend::Neon,
            };
        }
        Self::scalar()
    }
    pub fn scalar() -> Self {
        Self {
            backend: QuantBackend::Scalar,
        }
    }
    /// Preferred backend for this matrix; BF16 uses scalar. Exceptional or
    /// overflow-risk activations fall back to scalar at execution time.
    pub fn backend(&self, matrix: &QuantMatrix<'_>) -> QuantBackend {
        if matrix.format() == QuantFormat::BF16 {
            QuantBackend::Scalar
        } else {
            self.backend
        }
    }
    pub fn dot_row(
        &self,
        matrix: &QuantMatrix<'_>,
        row: usize,
        input: &[f32],
    ) -> Result<f32, QuantError> {
        if row >= matrix.rows() {
            return Err(QuantError::Index);
        }
        exact(input.len(), matrix.columns())?;
        Ok(if Self::bounded_activations(matrix, input) {
            self.dot_valid(matrix, row, input)
        } else {
            matrix.dot_valid(row, input)
        })
    }
    // Maximum finite FP16 block scale times the largest signed Q8 code is
    // below 2^23. This conservative absolute-sum bound avoids SIMD reassociation
    // changing overflow/nonfinite behavior; exceptional inputs use scalar.
    fn bounded_activations(matrix: &QuantMatrix<'_>, input: &[f32]) -> bool {
        let limit = f64::from(f32::MAX) / (16777216.0 * matrix.columns().max(1) as f64);
        input
            .iter()
            .all(|v| v.is_finite() && f64::from(v.abs()) <= limit)
    }
    fn dot_valid(&self, matrix: &QuantMatrix<'_>, row: usize, input: &[f32]) -> f32 {
        if self.backend(matrix) == QuantBackend::Scalar {
            return matrix.dot_valid(row, input);
        }
        let data = &matrix.bytes()[row * matrix.row_bytes..(row + 1) * matrix.row_bytes];
        let mut sums = [0f32; 8];
        for (block, activation) in data
            .chunks_exact(matrix.format().block_bytes())
            .zip(input.chunks_exact(32))
        {
            let mut products = [0f32; 32];
            // SAFETY: only new() can select native backends after process feature
            // detection. QuantMatrix validates complete Q4/Q8 blocks; activation
            // and product slices have exactly 32 elements. No pointers escape.
            unsafe {
                match self.backend {
                    #[cfg(target_arch = "x86_64")]
                    QuantBackend::Avx2 => {
                        x86_64::products(matrix.format(), block, activation, &mut products)
                    }
                    #[cfg(target_arch = "aarch64")]
                    QuantBackend::Neon => {
                        aarch64::products(matrix.format(), block, activation, &mut products)
                    }
                    _ => unreachable!("native backend is constructed only on its host"),
                }
            }
            for chunk in products.chunks_exact(8) {
                for lane in 0..8 {
                    sums[lane] += chunk[lane];
                }
            }
        }
        sums.into_iter().sum()
    }
    /// Validate all lengths before writing any output, including empty shapes.
    pub fn gemv(
        &self,
        matrix: &QuantMatrix<'_>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), QuantError> {
        self.gemm(matrix, 1, input, output)
    }
    /// Output is token-major `[tokens,rows]`; input is `[tokens,columns]`.
    pub fn gemm(
        &self,
        matrix: &QuantMatrix<'_>,
        tokens: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), QuantError> {
        exact(
            input.len(),
            tokens
                .checked_mul(matrix.columns())
                .ok_or(QuantError::Overflow)?,
        )?;
        exact(
            output.len(),
            tokens
                .checked_mul(matrix.rows())
                .ok_or(QuantError::Overflow)?,
        )?;
        if tokens == 0 || matrix.rows() == 0 {
            return Ok(());
        }
        for t in 0..tokens {
            let activation = &input[t * matrix.columns()..(t + 1) * matrix.columns()];
            let bounded = Self::bounded_activations(matrix, activation);
            for row in 0..matrix.rows() {
                output[t * matrix.rows() + row] = if bounded {
                    self.dot_valid(matrix, row, activation)
                } else {
                    matrix.dot_valid(row, activation)
                };
            }
        }
        Ok(())
    }
    /// Experimental four-token GEMM, reusing each decoded weight block across
    /// four inputs. Explicit opt-in pending native shape/performance acceptance.
    /// Scratch includes 32 decoded weights, 32 products and 4x8 accumulators.
    pub fn gemm_tiled(
        &self,
        matrix: &QuantMatrix<'_>,
        tokens: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), QuantError> {
        exact(
            input.len(),
            tokens
                .checked_mul(matrix.columns())
                .ok_or(QuantError::Overflow)?,
        )?;
        exact(
            output.len(),
            tokens
                .checked_mul(matrix.rows())
                .ok_or(QuantError::Overflow)?,
        )?;
        if self.backend(matrix) == QuantBackend::Scalar || tokens < 4 || matrix.rows() == 0 {
            return self.gemm(matrix, tokens, input, output);
        }
        let tiled = tokens / 4 * 4;
        for t in (0..tiled).step_by(4) {
            let tile_input = &input[t * matrix.columns()..(t + 4) * matrix.columns()];
            if !Self::bounded_activations(matrix, tile_input) {
                self.gemm(
                    matrix,
                    4,
                    tile_input,
                    &mut output[t * matrix.rows()..(t + 4) * matrix.rows()],
                )?;
                continue;
            }
            for row in 0..matrix.rows() {
                let mut sums = [[0f32; 8]; 4];
                let data = &matrix.bytes()[row * matrix.row_bytes..(row + 1) * matrix.row_bytes];
                for (b, block) in data.chunks_exact(matrix.format().block_bytes()).enumerate() {
                    let mut weights = [0f32; 32];
                    crate::decode(matrix.format(), block, &mut weights);
                    // SAFETY: native backend is capability-checked, the tile
                    // contains four complete rows, and b indexes a complete
                    // 32-element block within each row. Sums are exclusive.
                    unsafe {
                        match self.backend {
                            #[cfg(target_arch = "x86_64")]
                            QuantBackend::Avx2 => x86_64::accumulate_tile(
                                &weights,
                                tile_input,
                                matrix.columns(),
                                b * 32,
                                &mut sums,
                            ),
                            #[cfg(target_arch = "aarch64")]
                            QuantBackend::Neon => aarch64::accumulate_tile(
                                &weights,
                                tile_input,
                                matrix.columns(),
                                b * 32,
                                &mut sums,
                            ),
                            _ => unreachable!("native backend only"),
                        }
                    }
                }
                for (token, lanes) in sums.into_iter().enumerate() {
                    output[(t + token) * matrix.rows() + row] = lanes.into_iter().sum();
                }
            }
        }
        self.gemm(
            matrix,
            tokens - tiled,
            &input[tiled * matrix.columns()..],
            &mut output[tiled * matrix.rows()..],
        )
    }
}
