# Kernel registry

`rci-kernels::registry::KernelRegistry` selects and executes built-in FP32 kernels.
Create a registry once to detect process capabilities, then pass typed Request
values to `run`. The registry module has a runnable dot-product example.

```sh
cargo run -p rci-kernels --example inspect-kernels --locked
```

The inspector prints detected hardware, compiled scalar and native SIMD descriptors,
and the selection report from an executed dot product whose result is 14.
Successful reports identify the actual selected implementation; throughput
requires separate measurement.

## Contract

Requests cover Add, Multiply, Scale, Dot, Gemm, Gemv, RmsNorm, Embedding, Silu,
SwiGlu, Softmax, Rope, CausalAttention, AddRows, RmsNormRows, SwiGluRows and Reshape. They hold
validated FP32 tensor views and exclusively borrow output where applicable.
The request's operation, shapes, layouts and actual starting alignments come
from those views, rather than caller-supplied workload summaries. Shared
validation helpers enforce the same scalar and dispatch contracts before any
selection or output write; RMSNorm epsilon, every embedding ID and softmax
logit/mask validity are checked too. Embedding carries a separate u32 ID slice;
its tensor operands and precision descriptors describe the FP32 table/output.
Embedding workload dimensions are vocabulary,tokens,width; vector workloads
report length. See SCALAR_KERNELS.md for numerical and mask contracts.

Every internal candidate couples a descriptor with an executable function.
Descriptors include operation, FP32 input/accumulation precision, backend,
architecture restriction, required process-usable features, supported layout,
starting alignment, reduction-size multiple, empty-shape support, scratch bytes,
threading ownership and priority. The registry is immutable after construction.
External callers can inspect descriptors but cannot insert arbitrary descriptors,
provide fake CPU capabilities or claim an implementation was compiled.

Selection checks only candidates compiled for the requested operation:

1. Validate input/output ranks, dimensions and operation parameters.
2. Check architecture and required feature usability, including OS enablement.
3. Check layouts, starting alignment, reduction size and empty-shape constraints.
4. Reject unsupported fixed candidate scratch; validate attention’s typed request scratch.
5. Choose the highest-priority eligible implementation, breaking ties by kernel ID.
6. Execute that exact candidate and return its selection report after success.

Unknown or absent process feature evidence fails eligibility. Raw CPUID flags
and global compile-time target features do not establish eligibility on their
own. Scalar candidates require no optional ISA, accept all validated tensor
layouts and valid empty shapes. Attention requires caller-supplied f64 scratch;
other scalar candidates need none. They always provide a
fallback for valid FP32 requests in the built-in registry. Malformed requests
return typed errors, rather than being made valid by fallback.

The default registry adds AVX2 candidates on x86-64 and NEON candidates on
AArch64 for seven contiguous FP32 operations. These implementations have actual
compiled entry points, separate checked wrappers and differential tests.
`KernelRegistry::scalar()` forces the scalar references for oracles/baselines.
See [SIMD_KERNELS.md](SIMD_KERNELS.md) for exact operations, numerical reduction
contracts, unsafe review and available measurement/native hardware evidence.

## Diagnostics and limits

`select(&request)` previews selection without executing or writing output. A
preview does not prove a kernel ran. `run(request)` returns DispatchResult with
an optional dot-product scalar value and the successful execution's report.
Reports serialize to JSON and include the workload, selected descriptor and
eligibility/rejection reasons for every compiled candidate for that operation.
Uncompiled backends are absent, not presented as available.

`registry.hardware_info()` fills compiled_kernels from the actual registry.
`HardwareInfo::detect()` and the standalone hardware inspector still leave
that field empty because hardware discovery does not depend on the kernel
crate. This avoids implying that hardware capability creates executable code.

Capabilities are sampled at construction, not pinned to a CPU or continuously
refreshed. The existing heterogeneous-CPU and compiler target-feature caveats
in HARDWARE_DISCOVERY.md apply. There is no autotuning, affinity, parallel
execution, quantized dispatch, external registration or arbitrary forced-ISA option.
Only attention has a typed scratch handoff; generic fixed candidate scratch remains unsupported. Source scalar loops may be autovectorized by the compiler.
Reports and metadata are allocated during dispatch; overhead has not been tuned.

The initial ten dispatch tests check the original seven executable paths, preview serialization, invalid
requests without writes, strided/empty requests, missing/unknown/unusable
features, architecture/layout/alignment/shape/scratch rejection, deterministic
priority and explicit no-candidate errors. Existing numerical kernel tests
continue to verify the shared validation refactor.

```sh
cargo test -p rci-kernels --locked
```

Eight decoder-operator tests additionally execute embedding, SiLU, SwiGLU and
softmax, check their selected IDs, and verify invalid embedding/softmax previews
fail without writing. The built-in registry now has seventeen scalar descriptors.

RoPE requests carry validated RopeConfig and explicit or contiguous integer
positions. Selection checks rank-three equal shapes, rotary width and the full
position range before any writes. Its workload dimensions are tokens,heads,width;
reduction size is one. The selected implementation is scalar.f32.rope.

Causal attention carries Q/K/V and mutable f64 scratch, and reports FP32 dtype
with F64 accumulation. The candidate workspace_bytes is its fixed minimum (zero);
SelectionReport.workspace_bytes records the actual request-dependent requirement,
validated against supplied scratch. Other reports carry zero. Attention workload
dimensions are query_tokens,key_tokens,query_heads,kv_heads,key_width,value_width.
Preview validates all finite inputs and scratch without writes. See CAUSAL_ATTENTION.md.

The row helper workloads report rows,width (normalization reduction width, other
row helpers one). Reshape reports element count and requires contiguous layouts;
it copies equal-element-count storage and never exposes aliasing views. Runtime
SplitHeads/MergeHeads share that implementation. See SYNTHETIC_TRANSFORMER.md.
