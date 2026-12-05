use crate::{QuantFormat, scale};
use std::arch::x86_64::*;
#[target_feature(enable = "avx2")]
pub(super) unsafe fn products(
    format: QuantFormat,
    block: &[u8],
    input: &[f32],
    out: &mut [f32; 32],
) {
    // SAFETY: caller verifies AVX2 usability, complete compressed block, 32
    // activations and exclusive 32-element output. Eight-byte loads remain in
    // each block, including Q4 high nibbles; FP32 accesses are unaligned.
    unsafe {
        let d = _mm256_set1_ps(scale(block));
        for start in (0..32).step_by(8) {
            let bytes = if format == QuantFormat::Q8_0 {
                _mm_loadl_epi64(block.as_ptr().add(2 + start).cast())
            } else {
                let packed = _mm_loadl_epi64(block.as_ptr().add(2 + start % 16).cast());
                let shifted = if start >= 16 {
                    _mm_srli_epi16::<4>(packed)
                } else {
                    packed
                };
                _mm_and_si128(shifted, _mm_set1_epi8(15))
            };
            let ints = if format == QuantFormat::Q8_0 {
                _mm256_cvtepi8_epi32(bytes)
            } else {
                _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(8))
            };
            let weights = _mm256_mul_ps(_mm256_cvtepi32_ps(ints), d);
            let activations = _mm256_loadu_ps(input.as_ptr().add(start));
            _mm256_storeu_ps(
                out.as_mut_ptr().add(start),
                _mm256_mul_ps(weights, activations),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_tile(
    weights: &[f32; 32],
    input: &[f32],
    stride: usize,
    offset: usize,
    sums: &mut [[f32; 8]; 4],
) {
    // SAFETY: caller establishes AVX2, four complete activation rows and a
    // valid 32-element block offset. All unaligned accesses stay in bounds;
    // mutable accumulators cannot alias the shared inputs.
    unsafe {
        for (token, lanes) in sums.iter_mut().enumerate() {
            let mut acc = _mm256_loadu_ps(lanes.as_ptr());
            for i in (0..32).step_by(8) {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(
                        _mm256_loadu_ps(weights.as_ptr().add(i)),
                        _mm256_loadu_ps(input.as_ptr().add(token * stride + offset + i)),
                    ),
                );
            }
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        }
    }
}
