# Scalar FP32 kernels

`rci-kernels::scalar` implements single-threaded reference operations using
validated `TensorView<f32>` and `TensorViewMut<f32>` operands. See the crate's
runnable documentation example for GEMV setup. There is no workspace allocation,
thread pool, specialized SIMD backend or autotuning yet. A built-in scalar registry is now available; see KERNEL_REGISTRY.md.

| Function | Contract |
| --- | --- |
| elementwise | Rank-one Add or Multiply, equal lengths, no implicit broadcasting |
| scale | Rank-one output equals input times a scalar |
| dot | Equal-length rank-one vectors, returns f32 |
| gemm | Overwrite C[M,N] = A[M,K] times B[K,N] |
| gemv | Overwrite y[M] = A[M,K] times x[K] |
| rms_norm | Rank-one output = (input / sqrt(mean(input squared) + epsilon)) times weight |

All ranks and dimensions are validated before any output write. Invalid ranks,
shape mismatches and nonpositive or nonfinite RMSNorm epsilon return typed
KernelError values. Tensor view construction separately validates backing
storage, dtype, alignment and mutable nonoverlap. Inputs support nonnegative
strides, including explicit zero-stride broadcasts. Outputs support the mutable
layouts accepted by rci-tensor, including transposed and padded storage. Padding
and unused trailing output storage are preserved. Safe borrows prevent output
aliasing live input storage; separate in-place operations are not implemented.

Vector operations do not automatically flatten tensors. Apply them per vector
or row for now; higher-rank batching is future work. GEMM has no alpha/beta,
accumulation-into-output or explicit transpose flags: construct strided views
for transposition. Empty vectors have dot product zero. Empty elementwise and
RMSNorm outputs are no-ops after validation. GEMM/GEMV with a zero reduction
dimension overwrite nonempty output with zero. A zero output dimension causes
no writes, including shapes with huge unused dimensions.

Reductions accumulate in f32 in increasing reduction-index order, using ordinary
multiplication and addition without explicit mul_add. NaN/infinity propagate
according to floating-point arithmetic; data are not checked for finiteness.
Large input squares/sums may overflow; RMSNorm is a simple f32 oracle rather
than a numerically rescaled implementation. RMSNorm epsilon is required to be
finite and strictly positive, including for empty input.

Scalar describes the source implementation. The Rust compiler may autovectorize
loops; no claim is made about emitted instructions. Standalone HardwareInfo.compiled_kernels remains empty; KernelRegistry fills
its hardware report from its compiled implementations. Direct calls to scalar
functions bypass selection reports. Use KernelRegistry::run for execution
diagnostics.
No throughput or model-inference performance is claimed.

Validation uses exact small fixtures, a deterministic sweep of 150 M/K/N shape
combinations compared with independent f64 sums, and GEMV comparisons for every
matrix column. Numeric comparisons use absolute tolerance 2e-6 plus relative
tolerance 2e-5. Other tests cover RMSNorm, nonfinite values, vector operations,
strided/broadcast inputs, padded output, empty reductions and validation failures
that preserve output.

```sh
cargo test -p rci-kernels --locked
```
