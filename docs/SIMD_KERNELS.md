# Contiguous FP32 AVX2 and NEON kernels

`KernelRegistry::new()` registers eighteen scalar references plus eight native
architecture SIMD candidates on x86-64 or AArch64. The optimized operations are
Add, Multiply, Scale, Dot, GEMM, GEMV and AddRows. IDs are `avx2.f32.OP` or
`neon.f32.OP`; successful dispatch reports establish which implementation ran.
`KernelRegistry::scalar()` explicitly registers only references for numerical
oracles and scalar baseline measurements. Other architectures retain scalar
execution. Existing scalar source functions remain public and unchanged.

All SIMD operands must be contiguous, with ordinary FP32 alignment. Unaligned
vector loads/stores accept offsets that do not meet vector-width alignment.
Vector tails are handled explicitly, including every length from zero upward.
Matrices retain `[M,K] * [K,N]` and `[M,K] * [K]` conventions. GEMM vectorizes
across N, preserving increasing K accumulation order and separate multiply/add;
GEMV and Dot use independent FP32 lane accumulators followed by a lane sum.
GEMV and Dot reduction order differs from the scalar reference, so cancellation and
overflow results need not match bit-for-bit. Finite differential tests use an
absolute forward-error allowance proportional to K and sum of absolute products.
Elementwise operations and GEMM match scalar results exactly in the exercised
finite cases. IEEE NaN/infinity/signed-zero operations are not approximated.

Runtime selection checks detected process-usable AVX2 or NEON, architecture and
contiguous layouts. Missing, unknown or OS-disabled feature evidence rejects
SIMD candidates. Scalar fallback handles strided, padded, transposed and broadcast
views. Safe `rci_kernels::simd::run` also validates shapes/layouts and rechecks CPU
usability independently, so bypassing registry selection cannot bypass ISA
checks. Unsupported requests and invalid layouts fail before output writes.
No global target-cpu flags are required; optional instructions stay in private
`target_feature` functions. No FMA extension is required or used explicitly.

The private intrinsics modules are the only kernel modules allowing unsafe code.
Each unsafe block records feature, bounds, alignment, aliasing, pointer lifetime
and threading assumptions. Slices originate in checked tensor views; mutable
outputs cannot alias inputs in safe callers. Chunk guards prove every vector
load/store stays in an allocation. No pointers escape, no shared mutable state
is introduced, and functions allocate no heap payload. Packed GEMM uses bounded stack arrays. The outer safe entry point
checks all semantic preconditions. This is an author review, not an independent
unsafe audit. Miri/sanitizer execution and native non-AVX x86 hardware checks have
not run; test-only capability removal verifies the built-in fallback path.

Six differential/dispatch tests cover all vector lengths 0..65 plus larger
tails, eight input/output offsets, guard preservation, matrix dimensions with
zero/odd axes and every vector tail, IEEE special values, direct API rejection
and automatic/forced-scalar selection. A registry unit test removes usability
from actual compiled candidates and proves scalar fallback without execution.
Full transformer and incremental/reference tests exercise the automatic path.
The optional stories260K greedy regression passes on this AVX2 host. AArch64
all-target cross-compilation passes. Native NEON correctness tests pass in ARM64 CI
(including run `47269170371` for commit `f4c70d5`).

## Reproducible local measurements

```sh
cargo run --release -p rci-bench --example compare-backends --locked \
  > /tmp/simd-comparison.json
```

The example uses identical deterministic inputs, independent FP64 verification,
100 measured executions after 10 warmups, and the same checked registry/reporting
scope for scalar and automatic backends. The original Criterion scalar benchmark
continues to force scalar execution. Raw samples, selected kernels, source/build
metadata, host capabilities and environment are in
[simd-x86_64.json](qualification/simd-x86_64.json). Scalar runs precede automatic
runs; this is a local exploratory comparison without randomized ordering, CPU
pinning or controlled frequency/background load. It compares the project's
checked scalar baseline, not tuned BLAS or llama.cpp. No whole-model or NEON
speed claim follows from these microbenchmarks.

On the recorded AMD EPYC Linux x86-64 host, medians in nanoseconds were:

| Operation | M,K,N | Scalar | AVX2 | Ratio |
|---|---|---:|---:|---:|
| GEMM | 8,16,8 | 3,649 | 280 | 13.0× |
| GEMM | 32,64,32 | 166,540 | 5,130 | 32.5× |
| GEMM | 64,128,64 | 1,343,380 | 50,771 | 26.5× |
| GEMM | 31,65,33 | 173,500 | 8,270 | 21.0× |
| GEMV | 32,64,1 | 4,920 | 400 | 12.3× |
| GEMV | 128,256,1 | 73,890 | 2,520 | 29.3× |
| GEMV | 512,512,1 | 589,630 | 24,040 | 24.5× |
| GEMV | 31,65,1 | 4,860 | 410 | 11.9× |

The eighth candidate is packed GEMM with shape-aware selection; see
[PACKED_GEMM.md](PACKED_GEMM.md) for arithmetic, stack bounds and measurements.

Native packed-GEMM measurements now cover AVX2 and NEON in CI run
`47301080029`; raw reports and attribution limits are in PACKED_GEMM.md.
M3 acceptance remains open pending broader performance evidence and review. SIMD RMSNorm,
RoPE and nonlinear operator paths, optional AVX-512/SVE,
shape tuning and whole-model performance work are separate remaining slices.
