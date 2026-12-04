//! Private x86_64 intrinsics. All pointers come from validated disjoint slices.
use std::arch::x86_64::*;
const LANES: usize = 8;

// Callers establish CPU usability and exact slice lengths before entry. Loads
// and stores are unaligned; no references outlive this synchronous call.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn binary(a: &[f32], b: &[f32], out: &mut [f32], multiply: bool) {
    // SAFETY: caller supplies equally sized shared inputs and exclusive output;
    // each chunk guard proves LANES readable/writable elements. Unaligned
    // intrinsics accept f32 alignment. Feature detection precedes entry. Slices
    // cannot alias the mutable output in safe Rust and no global state is used.
    unsafe {
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let value = if multiply {
                _mm256_mul_ps(av, bv)
            } else {
                _mm256_add_ps(av, bv)
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), value);
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = if multiply { a[i] * b[i] } else { a[i] + b[i] };
        }
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scale(a: &[f32], factor: f32, out: &mut [f32]) {
    // SAFETY: validated equal lengths, exclusive output and runtime feature
    // check are caller preconditions. Chunk guards prove unaligned load/store
    // bounds; no pointers escape and there is no shared mutable state.
    unsafe {
        let end = a.len() / LANES * LANES;
        let factor_v = _mm256_set1_ps(factor);
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(av, factor_v));
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = a[i] * factor;
        }
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: caller validates equal slice lengths and CPU feature usability.
    // Guarded chunks stay in both allocations; stack lane storage has LANES
    // elements and accepts an unaligned store. Inputs are shared read-only,
    // pointers do not escape, and no global mutable state is accessed.
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
            i += LANES;
        }
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut sum = lanes.into_iter().sum::<f32>();
        for i in end..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemm(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    // SAFETY: caller checks contiguous [m,k], [k,n], [m,n] views and CPU
    // usability. Their tensor metadata checks all products and slice bounds.
    // Output is exclusively borrowed and disjoint from shared inputs. Column
    // guards prove each unaligned vector load/store lies inside its row; scalar
    // tails use checked indexing. No pointers escape or state is shared.
    unsafe {
        if m == 0 || n == 0 {
            return;
        }
        let end = n / LANES * LANES;
        for row in 0..m {
            let mut col = 0;
            while col < end {
                let mut acc = _mm256_setzero_ps();
                for p in 0..k {
                    let av = _mm256_set1_ps(a[row * k + p]);
                    let bv = _mm256_loadu_ps(b.as_ptr().add(p * n + col));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(row * n + col), acc);
                col += LANES;
            }
            for col in end..n {
                let mut sum = 0f32;
                for p in 0..k {
                    sum += a[row * k + p] * b[p * n + col];
                }
                out[row * n + col] = sum;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemm_packed_tile(
    a: &[f32],
    b: &[f32],
    sums: &mut [f32],
    tile: super::PackedTile,
) {
    // SAFETY: the checked wrapper supplies 1..=4 rows, 1..=64 depth,
    // row+rows<=M, start+depth<=K and a validated M*K input. B contains
    // 64*(2*LANES) floats; sums contains 4*(2*LANES) exclusive floats.
    // Each guarded row reads only valid A elements; vector offsets stay in
    // their packed/sum allocations. Unaligned loads/stores accept f32
    // alignment, CPU usability precedes entry, and no pointer escapes.
    unsafe {
        let mut c00 = _mm256_loadu_ps(sums.as_ptr());
        let mut c01 = _mm256_loadu_ps(sums.as_ptr().add(LANES));
        let mut c10 = _mm256_loadu_ps(sums.as_ptr().add(2 * LANES));
        let mut c11 = _mm256_loadu_ps(sums.as_ptr().add(3 * LANES));
        let mut c20 = _mm256_loadu_ps(sums.as_ptr().add(4 * LANES));
        let mut c21 = _mm256_loadu_ps(sums.as_ptr().add(5 * LANES));
        let mut c30 = _mm256_loadu_ps(sums.as_ptr().add(6 * LANES));
        let mut c31 = _mm256_loadu_ps(sums.as_ptr().add(7 * LANES));
        for p in 0..tile.depth {
            let b0 = _mm256_loadu_ps(b.as_ptr().add(p * 2 * LANES));
            let b1 = _mm256_loadu_ps(b.as_ptr().add((p * 2 + 1) * LANES));
            if tile.rows > 0 {
                let av = _mm256_set1_ps(a[tile.row * tile.k + tile.start + p]);
                c00 = _mm256_add_ps(c00, _mm256_mul_ps(av, b0));
                c01 = _mm256_add_ps(c01, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 1 {
                let av = _mm256_set1_ps(a[(tile.row + 1) * tile.k + tile.start + p]);
                c10 = _mm256_add_ps(c10, _mm256_mul_ps(av, b0));
                c11 = _mm256_add_ps(c11, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 2 {
                let av = _mm256_set1_ps(a[(tile.row + 2) * tile.k + tile.start + p]);
                c20 = _mm256_add_ps(c20, _mm256_mul_ps(av, b0));
                c21 = _mm256_add_ps(c21, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 3 {
                let av = _mm256_set1_ps(a[(tile.row + 3) * tile.k + tile.start + p]);
                c30 = _mm256_add_ps(c30, _mm256_mul_ps(av, b0));
                c31 = _mm256_add_ps(c31, _mm256_mul_ps(av, b1));
            }
        }
        _mm256_storeu_ps(sums.as_mut_ptr(), c00);
        _mm256_storeu_ps(sums.as_mut_ptr().add(LANES), c01);
        _mm256_storeu_ps(sums.as_mut_ptr().add(2 * LANES), c10);
        _mm256_storeu_ps(sums.as_mut_ptr().add(3 * LANES), c11);
        _mm256_storeu_ps(sums.as_mut_ptr().add(4 * LANES), c20);
        _mm256_storeu_ps(sums.as_mut_ptr().add(5 * LANES), c21);
        _mm256_storeu_ps(sums.as_mut_ptr().add(6 * LANES), c30);
        _mm256_storeu_ps(sums.as_mut_ptr().add(7 * LANES), c31);
    }
}
