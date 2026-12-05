use crate::{QuantFormat, scale};
use std::arch::aarch64::*;
#[target_feature(enable = "neon")]
pub(super) unsafe fn products(
    format: QuantFormat,
    block: &[u8],
    input: &[f32],
    out: &mut [f32; 32],
) {
    // SAFETY: caller verifies NEON usability, complete compressed block, 32
    // readable activations and exclusive 32-element output. Eight-byte loads
    // remain in their blocks. NEON loads/stores accept element alignment.
    unsafe {
        let d = vdupq_n_f32(scale(block));
        for start in (0..32).step_by(8) {
            let ints = if format == QuantFormat::Q8_0 {
                vmovl_s8(vld1_s8(block.as_ptr().add(2 + start).cast()))
            } else {
                let packed = vld1_u8(block.as_ptr().add(2 + start % 16));
                let shifted = if start >= 16 {
                    vshr_n_u8::<4>(packed)
                } else {
                    packed
                };
                vsubq_s16(
                    vreinterpretq_s16_u16(vmovl_u8(vand_u8(shifted, vdup_n_u8(15)))),
                    vdupq_n_s16(8),
                )
            };
            let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(ints))), d);
            let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(ints))), d);
            vst1q_f32(
                out.as_mut_ptr().add(start),
                vmulq_f32(lo, vld1q_f32(input.as_ptr().add(start))),
            );
            vst1q_f32(
                out.as_mut_ptr().add(start + 4),
                vmulq_f32(hi, vld1q_f32(input.as_ptr().add(start + 4))),
            );
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn accumulate_tile(
    weights: &[f32; 32],
    input: &[f32],
    stride: usize,
    offset: usize,
    sums: &mut [[f32; 8]; 4],
) {
    // SAFETY: caller establishes NEON, four complete activation rows and a
    // valid 32-element block offset. Loads/stores stay in bounds and mutable
    // accumulators cannot alias shared weights or activations.
    unsafe {
        for (token, lanes) in sums.iter_mut().enumerate() {
            let mut lo = vld1q_f32(lanes.as_ptr());
            let mut hi = vld1q_f32(lanes.as_ptr().add(4));
            for i in (0..32).step_by(8) {
                lo = vaddq_f32(
                    lo,
                    vmulq_f32(
                        vld1q_f32(weights.as_ptr().add(i)),
                        vld1q_f32(input.as_ptr().add(token * stride + offset + i)),
                    ),
                );
                hi = vaddq_f32(
                    hi,
                    vmulq_f32(
                        vld1q_f32(weights.as_ptr().add(i + 4)),
                        vld1q_f32(input.as_ptr().add(token * stride + offset + i + 4)),
                    ),
                );
            }
            vst1q_f32(lanes.as_mut_ptr(), lo);
            vst1q_f32(lanes.as_mut_ptr().add(4), hi);
        }
    }
}
