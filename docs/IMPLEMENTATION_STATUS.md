# Implementation status

## Sprint 01, Day 1

Created the thirteen crate boundaries proposed by IMPLEMENTATION_SPEC.md, with
minimal library targets and no external dependencies. Rust 1.85.0 is pinned to
exercise the proposed minimum compiler and edition 2024. Crate publishing is
disabled pending the open licensing decision. No inference API is exposed yet.

Linux CI covers formatting, Clippy, tests, documentation and release builds on
native x86-64 and AArch64 runners. CI results must be observed before claiming
both platforms pass. Empty crate test suites are infrastructure checks only.

## Day 1 local validation

On 2026-12-03, with Rust 1.85.0 on Linux x86-64, workspace check, formatting,
Clippy with warnings denied, test/doc-test harnesses, release build and docs
with warnings denied all passed. The scaffolds contain zero functional tests.
Native AArch64 validation remains pending CI execution.

Rust was absent from the environment; the validation toolchain was installed
under `/tmp/jxai2-cargo` and `/tmp/jxai2-rustup` without changing the user PATH.
To reuse it in this environment:

```sh
export RUSTUP_HOME=/tmp/jxai2-rustup
export CARGO_HOME=/tmp/jxai2-cargo
export PATH=/tmp/jxai2-cargo/bin:$PATH
```

## Sprint 01, Day 2

Implemented `rci-hardware` best-effort discovery and a JSON inspector. The report
includes CPU identity, feature evidence, compile-time feature settings, online
logical/physical cores, process parallelism, caches, host memory, kernel release
and NUMA nodes. Unknown values serialize as null. x86 uses safe raw-cpuid APIs
and Rust runtime detection; ARM uses Rust runtime detection for NEON/SVE/SVE2.
No project-owned unsafe code or optional SIMD kernels were added.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace check, formatting, strict
Clippy, all seven hardware tests, release build, documentation and the JSON
inspector passed. An all-targets workspace check for AArch64 also passed;
native AArch64 execution is still pending CI/hardware. The lockfile now pins
serde, serde_json, raw-cpuid and their transitive dependencies; they build with
the pinned minimum compiler. See HARDWARE_DISCOVERY.md for interpretation limits.

## Sprint 01, Day 3

Implemented `rci-tensor`: checked shapes and byte spans, scalar dtype metadata,
nonnegative element strides, contiguous/strided layouts, alignment validation,
and borrowed immutable/mutable views. Metadata invariants are private. Mutable
views require a conservative nonoverlap proof. Quantized formats are explicit
unsupported placeholders; F16/BF16 currently have metadata only. No unsafe code
or runtime dependencies were added. See TENSOR_CONTRACTS.md for semantics.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 20 hardware/tensor tests
and the tensor documentation example passed, including four property tests
for shape products, stride overflow, coordinate indexing and nonoverlap.
All-targets AArch64 cross-compilation passed; native ARM execution is pending.
Proptest 1.6.0 and its development-only dependencies are pinned in Cargo.lock.

## Sprint 01, Day 4

Implemented single-threaded FP32 reference addition, multiplication, scaling,
dot product, GEMM, GEMV and weighted RMSNorm in `rci-kernels::scalar`. Kernels
use validated tensor views and support explicit strided inputs and nonoverlapping
outputs. All rank/shape validation precedes writes; empty-reduction semantics
are defined. No unsafe code or external runtime dependency was added. See
SCALAR_KERNELS.md for numerical behavior and API limits.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 30 hardware/tensor/kernel
tests and both documentation examples passed. Kernel checks include exact
fixtures and a 150-shape GEMM sweep against f64 sums, with GEMV comparisons.
All-targets AArch64 cross-compilation passed; native ARM execution is pending.
No optimized kernel dispatch or performance benchmark has been implemented.

## Sprint 01, Day 5

Implemented bounded little-endian GGUF v2/v3 header, metadata and tensor-directory
inspection plus a JSON inspect-model example. All metadata tags, bounded nested
arrays and eight unpacked tensor types are handled. Invalid ranges, overlapping
tensors, duplicate keys/names, overflow and unsupported quantized types fail
explicitly. No architecture execution or tensor decoding is claimed. Parser
limits bound directory, strings, values, nesting and counts. No unsafe code was
added. See GGUF_INSPECTION.md for the supported subset and format provenance.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 43 tests and two existing
documentation examples passed. Thirteen GGUF tests cover malformed/truncated
fixtures, resource limits and two property tests. The JSON inspector matched an
independently encoded fixture and rejected its truncated form. All-targets
AArch64 cross-compilation passed; native ARM execution and sustained parser
fuzzing remain pending. No external model/checkpoint was loaded.

## Sprint 01, Day 6

Implemented `rci-memory` file mapping and safe owned reads, optional preload,
aligned zeroed byte workspaces, a bounded arena with disjoint live allocations,
checked memory estimates/admission and best-effort process RSS/page-fault metrics.
Mapping is an explicitly unsafe constructor requiring immutable backing files;
one documented unsafe block is isolated to the mapping module. The remaining
memory code is safe Rust. No model-loader integration or typed workspace views
are claimed. See MEMORY_FOUNDATIONS.md for contracts and limitations.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 57 tests and four documentation
tests passed, including the arena borrow compile-fail check. All-targets AArch64
cross-compilation passed. Miri is unavailable on the pinned toolchain; native
ARM, sanitizers and independent unsafe-code review remain pending. Dependencies
memmap2 and development-only tempfile are locked and build on Rust 1.85.

## Foundation commit and CI

Committed and pushed Days 1–6 to origin/main as
`640beb067cff1c806285c2f06fad9efa71ab2f2d`. Both native Linux x86-64 and AArch64
CI jobs passed check, formatting, Clippy, tests, release build and docs:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47176179393).
This supersedes earlier pending native ARM notes for that commit. Miri,
sanitizers and independent unsafe review remain unverified.

## Sprint 01, Day 7

Implemented an immutable built-in kernel registry, typed FP32 operation requests,
seven scalar descriptors with executable implementations, deterministic selection,
feature/layout/alignment/shape eligibility checks and JSON diagnostics. Shared
validation helpers keep direct scalar and dispatcher checks consistent. Only
compiled implementations can participate; no SIMD implementation is claimed.
The registry's hardware report now lists its compiled kernel IDs. See
KERNEL_REGISTRY.md and the inspect-kernels example for usage.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and warning-free documentation passed. All 67 tests and
five documentation tests passed, including ten new dispatch tests. All-targets
AArch64 cross-compilation passed. The JSON inspector confirmed seven scalar
kernels and executed dot product 14. These Day 7 changes were subsequently pushed in `71f9862`; native ARM CI
passed as recorded below.

## Sprint 01, Day 8

Implemented `rci-bench` with a JSON GEMM/GEMV command, deterministic hashed
inputs, pre/post f64 reference checks, raw timing samples and latency/GFLOP/s
statistics. Reports include actual dispatch, hardware, process metrics, affinity,
compiler/build configuration, Git state and a compiled-source SHA-256. Six
Criterion workloads measure direct scalar paths; the JSON runner includes
registry overhead. A Criterion correctness smoke command is now part of CI.
No model inference or llama.cpp comparison is implemented. See
BENCHMARK_HARNESS.md for commands, schema interpretation and provenance limits.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and docs passed. All 74 tests and six documentation tests
passed, with seven new harness tests. All-targets AArch64 cross-compilation,
six Criterion smoke cases, one timed Criterion case and release JSON GEMM/GEMV
measurements passed. Local reports are in target/benchmark-reports; timings are
diagnostic, without CPU isolation or a comparison engine. Native ARM execution
for Days 7–8 subsequently passed in remote CI as recorded below. Criterion 0.5.1 and SHA-256 dependencies
are locked and verified with Rust 1.85. These changes were committed and pushed as `71f9862`.

## Sprint 01, Day 9

Fixed aggregate nested-array reservation accounting and minimum encoded-payload
checks before GGUF allocations. Added regression tests, structured nested-array
properties with exact budgets, and a cross-crate owned GGUF → validated FP32 views
→ scalar GEMV integration test. Reviewed the production unsafe mapping boundary,
arena arithmetic and locked dependency tree. See [FOUNDATION_REVIEW.md](FOUNDATION_REVIEW.md)
for findings, commands and qualification gaps.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict Clippy,
workspace tests (78 tests and six doctests), release build, warning-free docs
and all-target AArch64 cross-compilation passed. Three parser properties each
passed 10,000 cases. Native x86-64 and AArch64 CI passed for pushed Days 7–8
commit `71f9862`: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47184109619).
Day 9 was committed and pushed as `18000ca`; its native Linux x86-64 and
AArch64 CI both passed: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47204680604). Miri,
sanitizers, sustained coverage-guided fuzzing and independent unsafe review
remain unverified.

## Sprint 01, Day 10

Completed public-interface and crate-boundary review and clean-checkout checks
at `18000ca`. A new source clone and target directory passed all documented
checks, 78 tests/six doctests, release build, warning-free docs, all-target
AArch64 cross-compilation and all six Criterion smoke/timed workloads. Inspector
examples passed, including independently encoded valid/truncated GGUF fixtures.
Retained clean-revision JSON GEMM/GEMV reports (50 samples each), raw Criterion
samples/estimates and checksums in docs/baselines/18000ca. See the
[Sprint 01 report](SPRINT_01_REPORT.md) for results and limitations.

The foundation milestone is a provisional source snapshot. Cargo publishing
remains disabled with repository licensing unresolved. No complete inference,
stable API, SIMD, quantized execution or competitive performance is claimed.

## M1 — Owning tensors and initial execution plans

Implemented `OwnedTensor<T>` for contiguous native scalar storage, with exact
length validation, checked retained-capacity budgets, initialized fallible
payload allocation and borrowed checked views. Implemented immutable sequential
FP32 execution plans with single-assignment IDs, shape inference, forward/self
reference rejection, metadata/payload limits, actual input-capacity preflight,
private owning intermediates and successful per-node registry reports. All seven
existing scalar operations are supported; Dot results are rank-zero tensors.

The synthetic projection/residual example produces `[8, 12]` and squared norm
`208`, using 52 payload bytes with four reported scalar kernels. Inputs stay
read-only, repeated executions have fresh storage and failed executions expose
no partial result. All intermediates stay live until execution drop; buffer
reuse and session lifecycle are not implemented. See [RUNTIME_CORE.md](RUNTIME_CORE.md)
for APIs, budgets and limitations.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace formatting, strict all-target
Clippy, 93 tests and nine doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Fifteen new tests and three new
doctests cover ownership, capacities, graph validation, all operations, repeated
execution, empty reductions and lifetimes. The runnable example matches its
expected values. No new unsafe code or external dependency was added. These M1
changes are local/uncommitted; native ARM execution awaits the next push/CI.
The pushed foundation tag's main/tag CI runs both passed at `ea1cbb0`.

## M1 — Lifetime analysis and intermediate buffer reuse

Added a deterministic exact-shape slot planner. Last-consumer analysis prevents
reuse while an operand is still read; selected outputs are pinned through the
end of execution. Plans expose read-only lifetime/slot diagnostics and logical
versus planned payload sizes. Execution borrows inputs and owns reusable slots,
checking actual capacities against the budget. No in-place operation, unsafe
code, dead-node elimination or reuse across executions was added.

A tested 100-node FP32 Scale chain needs 48 retained bytes (one input and two
alternating intermediate buffers), versus 1,616 logical bytes without reuse.
The 48-byte budget passes and 47 bytes fails. Six new tests cover chains,
output pinning, late/repeated consumers, exact-shape constraints, zero-byte
storage and 100 generated 40-node DAGs checked against an independent interpreter
without reuse. Each generated plan runs twice; shared-slot lifetimes must not
overlap. This is memory accounting evidence, not a performance speedup claim.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 99 tests and nine doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. M1 changes remain local/uncommitted;
native ARM execution awaits push/CI. See [RUNTIME_CORE.md](RUNTIME_CORE.md) for
budget semantics and the conservative planner's limits.

## M1 — Session lifecycle

Committed and pushed the owning tensor, execution-plan and buffer-reuse slices
as `f5ba009`. Native Linux x86-64 and AArch64 CI passed:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47218504836).
This supersedes the earlier pending native ARM notes for those slices.

Added synchronous sessions borrowing an immutable plan/registry and owning each
run's input tensors, buffer slots and successful reports. Run/reset/drop have
explicit state and ownership contracts. A failed run clears previous success,
drops supplied inputs and partial results, and exposes no stale output. Sessions
can recover directly after failure. Reset releases all per-run container capacity;
no scratch payload is retained across runs. Direct and session execution share
the same validated implementation. No unsafe code or new dependency was added.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 107 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Eight new session tests include
200 changing-input runs, failed-run recovery, shared-plan independence on native
threads, and slot reuse/output pinning. New executable/compile-fail doctests
verify API use and output/reset borrowing. Session changes remain local and
uncommitted; their native ARM execution awaits push/CI.

## M1 — Worker policy and larger synthetic graph

Added validated explicit `WorkerConfig` and configurable direct/session entry
points. One calling-thread worker is implemented; zero and multiple workers
fail explicitly. Default entry points retain the same policy and execution
reports expose it. No internal worker pool or parallel speedup is claimed.

Added a three-layer synthetic feed-forward example with weighted RMSNorm, two
shared GEMV projections, multiplicative gating, down projection and residual
addition per layer, plus final Dot. Its 19 nodes produce a squared norm near
0.14096543 and use 444 planned payload bytes versus 684 logical bytes before
reuse. It uses seven intermediate slots and releases run state on session reset.
This is not a complete transformer: attention/nonlinear activation are absent.

Two new tests check worker-policy rejection/default parity and 36 graph
shape/depth combinations against independent f64 mathematics. They also verify
kernel/threading evidence, actual capacity, direct/session parity and reset.
On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 109 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. No unsafe code or external dependency
was added. Session/worker/graph changes remain local/uncommitted; their native
ARM execution awaits push/CI. See [RUNTIME_CORE.md](RUNTIME_CORE.md).

## M1 — Bounded request worker pool

Committed and pushed session lifecycle, worker policy and larger synthetic graph
as `c911812`; native Linux x86-64 and AArch64 CI passed:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47220956519).
This supersedes pending ARM notes for those changes. Added a fixed-thread request pool with validated worker/queue limits,
nonblocking full-queue rejection, owning result handles and draining/joining
shutdown. Each request uses the same checked execution engine; its operators
remain serial. The existing direct/session worker policy remains single-threaded.
Queue access is released before execution. Invalid requests and unwinding panics
return structured errors without poisoning subsequent work. Results can outlive
pool/plan/registry; abandoned handles release unobserved completed results.

Eight tests cover one/two/four-worker parity, bounded saturation/concurrency,
shutdown draining, panic/failure recovery, result lifetimes and repeated teardown.
The pooled synthetic example returns four independent 19-node graph results
with 444 retained bytes each. No throughput or scaling speedup is claimed.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 117 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Pool changes remain local/uncommitted;
their native ARM execution awaits push/CI. No unsafe code or new dependency was
added. See [RUNTIME_CORE.md](RUNTIME_CORE.md) for shutdown and memory-budget scope.

## M1 — Aggregate pool payload admission and scaling diagnostic

Extended `PoolConfig` with an explicit aggregate payload budget. Admission
validates inputs before queueing and atomically reserves the full per-plan
payload allowance. Success shrinks that reservation to actual retained input/slot
capacity. Owning results hold their reservation until dropped, including after
pool shutdown. Queue rejection, failed requests, panic unwinding and abandoned
results release reservations. This is conservative accounting, not physical RAM
reservation or RSS accounting; metadata, allocator overhead, thread stacks and
external caller-owned allocations are excluded. Existing PoolConfig literals
must now supply max_payload_bytes; see the runtime guide for migration examples.

Five new tests cover result-held admission, shrink/drop, oversized input rejection,
zero budgets, queue rollback/abandonment, and 16-contender atomic admission with
panic cleanup (some concerns share one test). The suite has 122 tests and eleven
doctests. Rust 1.85.0 Linux x86-64 formatting, strict all-target Clippy, workspace
tests, release build, warning-free docs and all-target AArch64 cross-compilation
passed on 2026-12-03.

Added `rci-bench --example pool-scaling` with runtime as a development-only
dependency. A release example runs 16-request batches of a 32-wide, 64-hidden,
three-layer synthetic graph on one/two/four pool workers. It retains five measured
batch samples per worker count after two warmups, verifies every result against
direct execution, and records input hash, actual scalar kernel IDs, build/source,
hardware/environment and timing scope. Admission charges return to zero after
each batch. Local diagnostic medians were approximately 19.2k/38.0k/49.7k graph
requests/second; these short uncontrolled measurements do not establish model
throughput or stable regression thresholds. Full local JSON is retained in
`target/benchmark-reports/pool-scaling.json`, with dirty source SHA-256
`f899ea797e5569066e6ce45be6933db579b9c24d9c7273c756062adec81145c9`.
Pool/admission/scaling changes remain local/uncommitted and await native ARM CI.
No unsafe code or new external dependency was added.

## M1 — Abstract model metadata and tokenizer interfaces

Implemented token IDs, validated vocabulary/optional special IDs, explicit bounded
encode/decode contracts and a synthetic normalization-free UTF-8 byte tokenizer.
Implemented abstract decoder dimensions with positive/head-relationship/product
checks, derived head/KV widths and model vocabulary/context validation. The
built-in architecture registry remains empty and rejects all execution requests;
metadata validity cannot enable a model architecture. No GGUF/checkpoint tokenizer,
weight loader or inference session is claimed. Model depends only on tokenizer;
no unsafe code or new external dependency was added.

Ten new tests cover UTF-8/special/limit boundaries, invalid IDs, Unicode-plane
round trips, decoder dimensions, head relationships, overflow and token-context
validation. The example validates 12 synthetic IDs for `hello 🌍` with BOS/EOS,
then explicitly reports absent architecture execution support. On 2026-12-03,
Rust 1.85.0 Linux x86-64 formatting, strict all-target Clippy, 132 tests and twelve
doctests, release build, warning-free docs and all-target AArch64 cross-compilation
passed. These changes and the earlier pool work remain local/uncommitted and
await native ARM CI. See [MODEL_TOKEN_INTERFACES.md](MODEL_TOKEN_INTERFACES.md).

## M1 — Checked decoder kernels

Added scalar FP32 embedding lookup, SiLU, SwiGLU and max-subtracted softmax,
with eleven actual compiled registry entries in total. Embedding accepts a
separate u32 ID slice and validates all IDs before copying, including zero-width
tables. SiLU avoids exponential overflow and defines infinity limits. Softmax
accepts finite logits and negative-infinity masks, rejects NaN/positive infinity
and nonempty fully masked input before writes, and accepts empty input. All
operations support existing validated strided views and use no scratch storage.
No unsafe code or new external dependency was added.

Eight new tests cover independent f64 activation/softmax comparisons, extreme
values, masks, invalid late IDs, repeated rows, zero-width/empty cases,
nonfinite limits, broadcast/strided views, padding, actual selected kernel IDs
and output preservation on errors. The execution-plan runtime still exposes
its original seven operators; typed token and decoder-node integration is next.

The preceding pool/model/tokenizer commit c2901be was pushed and passed native
x86-64 and AArch64 CI: [run 47228728507](https://github.com/jacxishipping/JXAI2/actions/runs/47228728507).
This supersedes the local/uncommitted and ARM-pending notes in prior entries.
On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 140 tests and twelve doctests, release build, warning-free docs, six
Criterion smoke workloads and all-target AArch64 cross-compilation passed.
The decoder kernels in this entry remain local/uncommitted; their native ARM
execution awaits push/CI.

## M1 — Typed token inputs and decoder execution plans

Added bounded owning u32 token buffers in a namespace separate from FP32 tensor
IDs, fixed-length token declarations and embedding/SiLU/SwiGLU/softmax nodes.
Direct execution borrows tokens; sessions and pool results own them. Existing
FP32-only APIs delegate to the same implementation with no tokens. Shared
preflight validates token counts/lengths, capacities and every embedding ID
against each inferred table shape before intermediate allocation or pool
reservation/queueing. Logical/planned/retained payload and pool leases include
token capacity; reset, failure and result drop release it.

Added a separate six-node synthetic token-scoring example with embeddings,
projections, activations and softmax. It reports 180 retained payload bytes and
probabilities approximately [0.37075496,0.25849012,0.37075496]. Ten integration
tests add independent f64 comparisons across twelve width/token fixtures,
invalid namespace/arity/shape/count/length/ID checks, capacity/metadata limits,
shared/computed tables, empty/zero-width cases, session cleanup/recovery and pool
admission/failure/result ownership. This is token scoring, not a transformer or
checkpoint inference. Vector operators still require rank one. No unsafe code
or new external dependency was added.

The kernel commit f7aa898 was pushed and passed native x86-64 and AArch64 CI:
[run 47230137284](https://github.com/jacxishipping/JXAI2/actions/runs/47230137284).
This supersedes the preceding kernel slice's local/uncommitted and ARM-pending
note. On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 150 tests and twelve doctests, release build, warning-free docs, six
Criterion smoke workloads and all-target AArch64 cross-compilation passed.
The runtime/token integration in this entry remains local/uncommitted and
awaits its own push/native ARM CI.

## M1 — Explicit rotary positions

Added validated RoPE parameters with adjacent-pair and split-half layouts,
partial rotary widths, base, position divisor and context limit. The scalar
rank-three kernel accepts explicit integer positions or checked contiguous ranges,
copies unrotated tails, supports validated striding and requires no scratch.
Angles/trigonometry use f64 with f32 coefficients/products. Shape/position checks
precede writes and registry selection. Runtime nodes use fixed contiguous
positions, validate them at compilation and participate in buffer reuse and
session/pool execution. The registry now has twelve actual scalar entries.

Six kernel and two runtime tests add independent rotation mathematics, pairing,
norm preservation, partial tails, explicit/contiguous parity, extreme positions,
striding/padding, malformed configurations, position overflow, empty axes,
ten-rotation slot reuse and direct/session/pool parity. RoPE configuration is
explicit; no checkpoint scaling adapter, frequency cache or KV/attention state
was added. The new runtime/token and rotary work remains local/uncommitted;
native ARM execution awaits its push/CI. No unsafe code or dependency was added.
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 158 tests and twelve doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed.

## M1 — Direct causal MHA/GQA reference

Added a scalar rci-attention reference with explicit contiguous query/key
position ranges, validated MHA/GQA/MQA shapes and caller-owned f64 row scratch.
Q/K/V/output are FP32 views; scores, max-subtracted softmax and weighted-value
sums use f64 to provide an oracle for future optimized implementations. Shared
shape/position/scratch and all finite-value checks precede any output/scratch
writes, including masked future inputs. The implementation allocates nothing.

Nine tests cover 48 shape/head/position/width fixtures against independently
materialized f64 scores, known causal averages, GQA head mapping, future-key
isolation, prefill versus incremental-prefix parity, extreme finite data,
strided/broadcast views, padding, empty axes and validation failure preservation.
An executable GQA example returns [2,2,10,10,3,3,15,15,5,5,20,20] with 24 scratch
bytes. This is direct reference execution; registry/runtime dispatch, runtime
scratch accounting and cache ownership remain pending. No unsafe code or external
dependency was added; attention now depends on the existing tensor crate.

Token-input/RoPE work was committed and pushed as da6b6d3 and passed native
x86-64 and ARM CI: [run 47236435398](https://github.com/jacxishipping/JXAI2/actions/runs/47236435398).
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 167 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
The attention reference remains local/uncommitted and awaits native ARM CI after push.
See [CAUSAL_ATTENTION.md](CAUSAL_ATTENTION.md) for its numerical and resource scope.

## M1 — Attention dispatch and bounded runtime scratch

Integrated the causal reference as the thirteenth actual registry implementation,
scalar.f32.causal_attention. Requests carry typed f64 scratch; selection shares
nonmutating shape/position/value/workspace validation with execution. Reports
record FP32 storage, F64 accumulation and request-dependent scratch bytes,
separately from fixed candidate minima. Errors retain the typed attention source.

Added three-input attention plan nodes with inferred/validated output shapes.
Plans reserve one scratch buffer sized to their largest nonempty attention node.
Planned budgets include scratch; logical tensor totals exclude it. Execution
allocates through the fallible owning-tensor path, checks actual scratch capacity,
reuses it serially and retains/charges it through result lifetime. Session failure,
reset and pool lease/drop accounting release it with other request payloads.

Two dispatch tests and seven runtime tests cover preview/report correctness,
output/scratch preservation on errors, three-operand validation, exact budget
boundaries, capacity preflight, serial reuse, zero-byte empty queries, session/pool
cleanup/recovery/result charges and RoPE Q/K nodes feeding attention. A session
example prints known GQA averages with 24 scratch and 168 total retained bytes,
then resets to zero. No unsafe code or external dependency was added.

The direct-reference commit 7e5a7e2 passed native x86-64/ARM CI:
[run 47238146511](https://github.com/jacxishipping/JXAI2/actions/runs/47238146511).
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 176 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
Integration changes remain local/uncommitted; native ARM execution awaits push/CI.

## M1 — Complete synthetic transformer forward pass

Added explicit rank-two AddRows, RmsNormRows and SwiGluRows plus contiguous
copying reshape, with seventeen actual registry implementations. Runtime
SplitHeads/MergeHeads check positive head dimensions/products and copy between
matrix/head layouts into separately budgeted slots. Existing vector contracts
remain rank one. Four new kernel tests validate independent numerical sweeps,
striding/broadcast/padding, actual dispatch, shape/epsilon/layout rejection,
bit-preserving copies and huge unused empty axes.

Built a bounded deterministic synthetic decoder with per-layer weights,
embeddings, pre-norm Q/K/V projections, split-half RoPE, causal MHA/GQA/MQA,
attention output/residual, pre-norm SwiGLU feed-forward/residual, final RMSNorm
and untied logits. Five runtime tests compare 48 configurations against a
separate token-oriented f64 interpreter, plus causal future-token isolation,
exact prefix-only parity, session/pool ownership and failure/recovery, empty
sequences and invalid shape/arity/product rejection. The two-layer example
executes 41 nodes and produces [3,7] logits with 3,184 logical tensor/token bytes,
2,008 retained bytes including 24 scratch bytes, then resets to zero.

This completes the synthetic decoder forward-pass slice; it does not enable
trained/checkpoint inference, generation or persistent KV state. The earlier
raw-product benchmarks retain their original semantics. Attention integration
and this decoder work remain local/uncommitted; native ARM execution awaits
push/CI. No unsafe code or new external dependency was added.
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 185 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
See [SYNTHETIC_TRANSFORMER.md](SYNTHETIC_TRANSFORMER.md).

## M2 — Bounded one-layer KV ownership

Implemented preallocated FP32 K/V cache ownership with validated dimensions,
contiguous positions and combined retained-capacity budgets. Append validates
all shapes/positions/capacity/finite values before committing a chunk. Immutable
prefix views feed causal attention with caller scratch. Reset zeroes backing
payload and restores initial length/position while retaining allocation; drop
releases it. No eviction, reallocation or implicit RoPE is introduced.

Four tests cover twelve head/chunk configurations with exact cached-versus-full
prefill parity, nonzero offsets, late invalid inputs, atomic failure, capacity
and byte limits, striding, reset/reuse and failed attention preservation. This
is one-layer cache ownership, not a complete incremental model session. No
unsafe code or new dependency was added. See [KV_CACHE.md](KV_CACHE.md).
On 2026-12-04, pinned Rust 1.85.0 formatting, strict all-target Clippy,
189 tests and twelve doctests, release build, warning-free docs and all-target
AArch64 cross-compilation passed. Changes remain local/uncommitted; native ARM
execution awaits push/CI.

## M2 — Explicit multi-layer incremental decoder

Added validated FP32 weight ownership, per-layer fixed-capacity caches and
chunked projection/RoPE/attention/residual/FFN/logit execution. All new K/V remain
staged until finite final logits and every cache append validate. Errors preserve
committed state. The aggregate budget counts weights, caches and conservative
cumulative step allocations; returned outputs and metadata exclusions are explicit.
Five integration tests cover 64 parity configurations, validation, reset, output
ownership, overflow and successful retry after a failed step. A runnable example
checks full-sequence parity. See [INCREMENTAL_DECODER.md](INCREMENTAL_DECODER.md).
On 2026-12-04, pinned Rust 1.85.0 strict Clippy, 194 tests and twelve
doctests, release build, warning-free docs, benchmark smoke checks and all-target
AArch64 cross-compilation passed.
Changes remain local; native ARM execution awaits push/CI.

## M2 — Bounded greedy token-ID generation

Added deterministic finite-logit argmax and a generator borrowing incremental
state. Nonempty prompt prefill appends to existing state. Each selected token
(including the stop token) commits before it is returned. Token limit, configured
stop token and full context terminate generation without further decoder calls.
Errors preserve prior generation progress. Five integration tests cover selection
validation/ties, eight full-sequence greedy reference configurations, stop-reason
priority, zero/context limits, append behavior and failed-step state preservation.
The incremental example also prints generated synthetic IDs. This does not
establish trained checkpoint/tokenizer compatibility or stochastic sampling.
See [GENERATION.md](GENERATION.md).
On 2026-12-04, pinned Rust 1.85.0 formatting, strict all-target Clippy,
199 tests and twelve doctests, release build, warning-free docs and all-target
AArch64 cross-compilation passed. Changes remain local/uncommitted; native ARM
execution awaits push/CI.

## M2 — Strict FP32 Llama GGUF adapter

Added direct little-endian GGUF weight loading into the incremental decoder,
with validated Llama metadata, full tensor-name/shape/type mapping, projection
transposition and interleaved RoPE matching converted Q/K. Optional tied output
weights are copied/transposed and budgeted. Unknown execution metadata, extra
tensors, biases, scaled RoPE and non-FP32 types fail explicitly. Complete mapping
and logical weight admission precede all payload reads; actual allocations are
budgeted and checked for finite values. A local-GGUF token-ID generation example
runs without Python or C++ runtime dependencies. Six integration tests cover
mapping/rotary parity in twelve head/width configurations, tied output, defaults,
context limits, byte boundaries, injected I/O failure and preflight rejection.
See [LLAMA_GGUF.md](LLAMA_GGUF.md).

## M2 — First checkpoint/reference demonstration

Loaded pinned ggml-org stories260K FP32 GGUF (SHA-256 recorded) and compared
against clean llama.cpp revision 59b716523f1ba73be12a9f0f51eb4c072b7fa523.
Three token-ID prompts each produced sixteen identical greedy IDs. All 512
first-token probabilities agreed with maximum absolute error below 7e-7
(tolerance 2e-5), using FP32 K/V cache in both implementations. A reproducible
comparison script, optional real-checkpoint regression and machine-readable
report record the evidence. The report identifies the tested dirty worktree
and exact Rust binary hash. No model weights are committed. This completes the
narrow first FP32 checkpoint execution/reference slice; broad tokenizer/model
compatibility, performance qualification and native ARM execution remain open.
See [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md).
On 2026-12-04, pinned Rust 1.85.0 formatting, strict all-target Clippy,
205 workspace tests and twelve doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. The optional pinned-checkpoint
regression passed separately. New adapter/qualification work remains local;
native ARM execution awaits push/CI.

## M3 — Contiguous AVX2/NEON core and dispatch

Added private target-feature kernels and a checked safe wrapper for FP32 Add,
Multiply, Scale, Dot, GEMM, GEMV and AddRows. Default registry selection checks
CPU/OS usability, architecture and contiguous layout; explicit scalar-only
registries preserve reference tests and baseline measurements. Reductions use
lane-wise FP32 accumulation with documented forward-error bounds; GEMM preserves
increasing K order without FMA. Seven tests cover differential tails/offsets,
guards, empty/odd matrices, IEEE values, malformed requests and real-candidate
fallback with missing feature usability. Full synthetic transformers use default
dispatch, and the optional real-checkpoint greedy regression passes with AVX2.
A named-host eight-workload comparison records identical input hashes, verified
outputs, 100 raw samples each and actual selection reports. Local medians improve
11.9–32.5× over the checked scalar baseline; this is not llama.cpp or whole-model
performance qualification. Native ARM/NEON execution remains pending.
See [SIMD_KERNELS.md](SIMD_KERNELS.md).
On 2026-12-04, Rust 1.85.0 formatting, strict all-target Clippy, 212 tests and
12 doctests, release build, warning-free docs and all-target AArch64 checks passed.
The optional pinned stories260K checkpoint regression also passed with SIMD.
All new loader/SIMD changes remain local/uncommitted.

## M4 — Q4_0/Q8_0 reference decoding and compressed compute

Replaced the quantization scaffold with explicit little-endian block formats,
validated borrowed compressed matrices, row decode and FP32-activation dot,
GEMV and GEMM. All size/index/scale validation precedes output writes; compute
decodes only 32 FP32 values at a time without full-matrix expansion. No unsafe
code, dependency or payload allocation is introduced. Pinned ggml C dequantizers
produce checked-in binary fixtures with source/library/hash provenance. Six tests
cover bit-exact signed/subnormal scale decoding, packed/signed value order,
compressed-versus-expanded compute, empty dimensions and malformed/budgetless
slice errors. Quantized GGUF loading, model ownership, end-to-end quality and
optimized quantized dispatch remain open. See [QUANTIZED_KERNELS.md](QUANTIZED_KERNELS.md).
On 2026-12-04, strict all-target Clippy, 218 workspace tests and twelve doctests,
release build, warning-free documentation, formatting and all-target AArch64
cross-compilation passed. Original scalar Criterion smoke workloads also passed.
The optional real-checkpoint regression passed with automatic AVX2 selection.
New SIMD/quantization changes remain local/uncommitted.

## M4–M6 — Subsequent verified slices (2026-12-04)

The earlier per-slice entries above record the state at their original checks.
Subsequent pushed changes added owning Q4_0/Q8_0 GGUF decoding without full-model
FP32 expansion, pinned-checkpoint numerical and smoke-corpus perplexity
comparisons, bounded online attention, and resumable chunked prefill.
See [QUANTIZED_QUALIFICATION.md](QUANTIZED_QUALIFICATION.md),
[ONLINE_ATTENTION.md](ONLINE_ATTENTION.md) and
[CHUNKED_PREFILL.md](CHUNKED_PREFILL.md) for artifacts, reproduction and limits.
Pinned optimized llama.cpp comparisons now cover the tiny local model's
prefill workloads, with timing-scope differences reported explicitly.

Cooperative cancellation preserves all-layer decoder commits, generation pending
state and explicit chunked-prefill progress; cancelled graph/session/pool work
has checked cleanup and reservation semantics. Commit `d0b6ac9` passed CI on both
native x86-64 and ARM64 runners (run `47264744306`). Both optional FP32 and
quantized checkpoint regressions passed locally. This supplies native NEON
correctness evidence, but not ARM performance measurements or a full hardware
qualification matrix. See [CANCELLATION.md](CANCELLATION.md).

Bounded batch formation now groups caller-owned requests by compatibility and
power-of-two length bucket, anchors on the oldest live request, limits padded
tokens and queued payload estimates, and returns cancelled/rejected ownership
explicitly. Variable-length graphs execute through the existing bounded pool
and match direct results. This is batch scheduling, not fused multi-sequence
model execution. See [BATCHING.md](BATCHING.md). Local validation passed 262
workspace tests/doctests (two checkpoint tests intentionally ignored by default),
strict all-target Clippy, formatting, warning-free docs and all-target AArch64
cross-checks.

## M6 — Shared block KV pool

Added a bounded, eagerly allocated FP32 K/V slab with lazy per-sequence block
acquisition, exact ownership counts, exhaustion errors preserving partial tails,
zeroing/recycling on reset/drop, and direct scattered-block online attention.
The contiguous and block paths share one online-softmax compute core. Independent
sequences can safely share a pool across worker threads; a slab mutex currently
serializes operations, including attention. Seven tests cover 96 shape/block/head
combinations, strided/broadcast inputs, malformed requests and budget/position
limits, state-preserving exhaustion/retry, concurrent isolation, full-block
zeroing and poisoned-lock cleanup. A runnable doctest demonstrates ownership.
See [BLOCK_KV.md](BLOCK_KV.md) for admission scope and before/after raw samples.
Local validation passed 269 workspace tests/doctests with the two optional real
checkpoint regressions run separately and passing. The subsequently added module
doctest also passed. Strict all-target Clippy, AArch64 cross-checks, warning-free
documentation, formatting and diff checks passed. Five pinned alternating timing
pairs recorded online-path ratios of median run medians from 0.986 to 1.007;
the initial noisy unpinned observation is retained with all raw samples.

Batching commit `ef1a5ee` passed native x86-64/ARM64 CI (run `47265381248`).
The new block pool remains separate from the incremental decoder's contiguous
all-layer transaction; shared-weight session hosting and an atomic all-layer
block reservation/commit must precede that integration. No fused batch execution,
parallel block-attention throughput, affinity/NUMA or tail-latency claim follows
from these foundation tests.

## M5/M6 — All-layer block leases and decoder integration

Added synchronized multi-layer block reservations with exclusive cache borrowing,
drop/error rollback and validation of every staged layer before any commit.
Independent decoders can share a slab; admission rejects an entire step before
kernels if its layer group cannot fit. Reset returns blocks atomically. The
explicit block-backed decoder reads committed blocks plus staged new K/V without
full-prefix copies and supports FP32, compressed weights, chunked prefill,
generation and cancellation. The online core resolves contiguous K/V rows once
outside channel loops. New output reports distinguish direct block attention.
`IncrementalDecoder::reset()` now returns a result; this and the new error/report
fields extend the provisional pre-1.0 API. See [BLOCK_DECODER.md](BLOCK_DECODER.md).

Local validation passed 279 workspace tests/doctests, strict Clippy, AArch64
cross-checks, warning-free docs and formatting. Both optional pinned checkpoint
regressions passed with the block-backed mode included. Tests cover 72 decoder
configurations, shared-slab contention/retry, concurrent leases, late budget
failure and cancellation at every decoder checkpoint with exact K/V and pool
counts preserved. The previous block-foundation commit `5ab1eb3` passed native
x86-64/ARM64 CI (run `47266788021`).

Real-model reports retain all samples, source hashes and logits. Every final
case's probability distribution/next greedy ID passed pinned optimized llama.cpp
verification, with all prompt tokens evaluated on every reference timing sample.
Block decoding removes full-prefix temporary payloads. An initial slow block
lookup was moved outside channel loops; its report and exact reconstructable
source patch remain alongside the final report. At 128 tokens/chunk16, observed
block time fell from 27.593 to 15.100 ms with 1,981,760 payload bytes, compared to
14.943 ms/2,145,600 bytes for contiguous online in the final run. Scope, controls
and limitations are documented; no universal speedup or concurrent throughput
claim is made. Shared weights, worker hosting, fused batches and affinity/NUMA
still require implementation and qualification.

## M3/M5 — Packed SIMD GEMM and shape-aware dispatch

Added per-call B-panel packing and four-row AVX2/NEON microkernels, preserving
increasing-K separate multiply/add arithmetic. Automatic selection requires
contiguous FP32 inputs, usable CPU features and M>=8, K>=64, N>=16. Tiny shapes
retain the original SIMD candidate. Explicit packing arrays consume 4,352 bytes
on x86-64 or 2,176 bytes on AArch64; no heap packing payload or caller workspace
is required. Descriptor fields expose shape minima and stack payload. These new
public descriptor fields extend the provisional pre-1.0 API.

Five new tests include 693 offset/guard/tail shapes, IEEE values, validation before
writes, dispatch boundaries and exact scalar comparisons. Local validation passed
284 workspace tests/doctests (two optional checkpoint tests excluded by default),
strict all-target Clippy, AArch64 cross-checks and warning-free documentation.
The two optional checkpoint regressions passed separately. Microbenchmarks retain
original, packed and automatic scopes, all samples and separate packing-phase
diagnostics. Real-model reports verify all final logits against the previous
committed implementation and pinned optimized llama.cpp probability checks.
See [PACKED_GEMM.md](PACKED_GEMM.md) for reproducible reports and timing limits.
Native x86-64/ARM64 CI run `47301080029` passed for `ae34c5e`; raw
measurements show packed improvement on all nine selected benchmark shapes on
both runners. ARM processor-model attribution remains unavailable in that first
report; subsequent CI artifacts include lscpu. Broader per-CPU tuning and
acceptance remain open. The preceding block-decoder commit `f4c70d5` passed
native x86-64/ARM64 CI (run `47269170371`).

## M6 — Shared immutable decoder weights

Added Arc-backed ownership with four explicit shared-weight constructors for
reference/online contiguous caches and private/shared block slabs. Existing
owning signatures remain available. Sequence state, cancellation, reset and
cache ownership remain independent. Conservative per-decoder admission still
charges complete weights/slabs; aggregate physical allocation counts must
deduplicate shared owners. This does not introduce global session admission.
See [SHARED_WEIGHTS.md](SHARED_WEIGHTS.md) for API examples and accounting.

Three new tests exercise concurrent distinct prompts across all storage modes,
exact-budget rejection/cleanup, reset and ownership lifetimes. A fourth covers
Q4_0/Q8_0/mixed payload sharing. Local validation passed 288 workspace tests and
doctests plus both optional pinned checkpoint regressions, strict Clippy,
AArch64 cross-checks, warning-free docs and formatting. Real-model reports
compare groups of 1/2/4 independently loaded and shared weight owners with exact
logits. Four FP32 sessions retain 2,481,920 weight-plus-KV payload bytes rather
than 5,995,520; private KV capacities remain unchanged. This is retained payload,
not RSS or concurrency throughput. Worker hosting and shared global admission
remain open alongside thread-scaling/tail-latency and affinity/NUMA evidence.

## M6 — Bounded incremental worker hosting

The existing fixed worker pool now accepts owned incremental decoder chunks.
Synchronous rejection returns complete sequence/token ownership; accepted model
errors return the decoder under its existing all-layer rollback guarantee.
Completed results retain payload reservations until dropped or explicitly
transferred back to caller ownership. Cancellation, queue bounds and global
atomic admission are shared with graph requests. Admission conservatively counts
full shared weights/slabs per submitted decoder, rather than deduplicating them.
No resident sequence-ID scheduler or fused tensor batch is implied.

Six new tests cover request continuation and exact logits with 1/2/4 workers,
private contiguous/block storage, capacity-based admission, error/cancellation
retry, queue-full/disconnected ownership return, abandoned handles and shared
graph/decoder reservations. Local validation passed 294 workspace tests/doctests,
both optional pinned real checkpoint regressions, strict Clippy, warning-free
docs, AArch64 cross-checks and formatting. FP32/Q4_0/Q8_0 real-model experiments
retain all request samples and verify complete logits against direct serial
execution. See [DECODER_POOL.md](DECODER_POOL.md) for scaling/tail samples and
accounting/timing scope. These short shared-host experiments do not establish a
production latency guarantee or the full M6/M8 hardware matrix.

The preceding shared-weight commit `16eed35` passed both native x86-64/ARM64 CI
jobs in run `47302044097`. That run's matching lscpu and kernel artifacts identify
the ARM processor as Neoverse-N2 and retain attributed performance evidence.
Affinity/NUMA, deduplicated session admission and broader qualification remain.

## M6 — Verified CPU affinity and NUMA CPU selection

Added safe Linux current-thread affinity through pinned rustix APIs, plus
Inherit/Compact/Explicit/SpreadNuma/NumaNode worker CPU policies. Explicit
placement is restricted to caller-allowed CPUs and verified on each worker
before the pool returns. Startup failures/panics close the queue and join all
started workers. Default inherited placement and PoolConfig fields retain
existing behavior. No local unsafe code is added. The new PoolError::Placement
variant extends the provisional API. NUMA CPU selection does not place or
migrate weight/KV/activation memory.

Ten new tests cover masks, invalid requests, constrained/ambiguous NUMA topology,
native execution affinity, caller isolation and partial-startup cleanup. Local
validation passed 304 workspace tests/doctests, both optional pinned checkpoint
regressions, strict Clippy, AArch64 cross-checks, warning-free docs and formatting.
The model benchmark adds an explicit inherited-versus-Compact matrix and records
actual startup bindings. See [WORKER_PLACEMENT.md](WORKER_PLACEMENT.md) for raw
FP32/Q4_0/Q8_0 reports, timing limits and remaining NUMA memory work.
The previous hosted-decoder commit `5463889` passed native x86-64/ARM64 CI in run
`47303710161`; the new workflow also retains native placement snapshots.

## M6 — Optional task memory policy and first-touch probes

Added Inherit/Default/Bind/Preferred/Interleave NUMA task-memory policies with
bounded distinct node masks, allowed-memory-node validation and exact read-back.
WorkerOptions configures CPU and memory policy independently; startup failures
join all started workers. Existing pools inherit memory policy and record
optional observation failures rather than requiring NUMA support. Direct policy
changes affect only the calling thread and future child threads/page allocations;
existing model/KV/allocator pages are not migrated. Bounded fresh anonymous probes
write-fault each base page and query actual nodes before unmapping.

Ten new tests plus extended failure injection cover mask boundaries, rejected
nodes, policy isolation, probe limits, optional observations and hosted-worker
first touch. Local validation passed 314 workspace tests/doctests, both optional
pinned checkpoint regressions, strict Clippy, AArch64 checks, warning-free docs
and formatting. Local real probes verified five policy modes and 16 pages per
mode on allowed node 0 with unchanged parent policy. The preceding CPU-placement
commit `9a691fe` passed native x86-64/ARM64 CI (run `47308400373`); native memory
reports are retained by the new workflow. See [NUMA_MEMORY.md](NUMA_MEMORY.md)
for raw evidence, syscall safety author review and limitations. This adds four
scoped unsafe syscall blocks in rci-memory; no local unsafe code is added to
runtime/hardware. Independent M8 unsafe audit and multi-node qualification remain.
Commit `a1be0a2` subsequently passed native x86-64/ARM64 CI (run `47310740261`).
Both jobs positively verified all five memory-policy cases and 80 fresh page
locations on node 0, without unavailable/permission bypass. Paired CPU snapshots
identify Xeon 6975P-C and Neoverse-N2 respectively. Raw reports are retained;
this strengthens ABI evidence but does not substitute for multi-node testing.

## M7 — Retained BF16 Llama matrices

Added BF16 matrix storage and fused scalar embedding/dot/GEMV/GEMM with FP32
activations and accumulation. GGUF type 30 matrices support arbitrary row widths,
mixed formats and tied output; norms remain F32 and strict F32 loading still
rejects BF16. No full FP32 matrix expansion is used by the runtime. The historical
Quantized/QuantFormat/report names include this retained floating-point format.

Seven new default tests exhaust all 65,536 BF16 encodings against pinned C output,
reject all nonfinite matrix encodings, validate compute/budget/guard behavior and
exercise mixed/tied odd-width GGUF loading. Existing decoder tests now also cover
BF16 contiguous/block caches, chunking, rollback, reset and shared weights.
An optional real checkpoint regression covers three prompts across nine
chunk/cache combinations. Local qualification matches all 48 greedy tokens in
both reference modes and retains 587,008 weight bytes versus 1,171,200 for F32.
The largest probability error against F32-expanded reference is 6.301e-7;
native BF16 arithmetic differs, as documented. See
[BF16_QUALIFICATION.md](BF16_QUALIFICATION.md) for raw evidence, reproduction and
toy-corpus limitations. This does not complete M7 architecture/tokenizer scope.
Local validation passed 321 default workspace tests/doctests, all three optional
pinned checkpoint regressions, strict Clippy, warning-free docs, formatting and
all-target AArch64 cross-checks. The preceding NUMA documentation commit
`2cb2d5f` passed both native CI jobs in run `47311817170`.

## M7 — Original Llama SentencePiece BPE text input

Added an immutable, bounded score-based BPE tokenizer with complete UTF-8 byte
fallback, explicit special insertion/rendering and byte-preserving decode.
GGUF metadata loading validates scores/types/IDs/options without reading weight
payloads and rejects alternate normalization, unknown tokenizer metadata and
unsupported token types. No production external dependency or unsafe code was
added; runtime now depends on the local tokenizer crate and serde_json is a
new dev dependency only. New enum errors and public types extend the provisional
API. Existing generic EncodeOptions/DecodeOptions defaults retain their behavior.

The pinned public C API supplies 884 encode and 1,029 decode reference cases,
including all 512 vocabulary IDs, NUL, Unicode, metaspace and controls. Seven new
tokenizer tests and three GGUF tests also cover malformed data, capacity/input/
output bounds, iterative deep merges and shared concurrent callers. Real-GGUF
qualification passes 30 tokenizer comparisons and three text-generation cases
for each of F32/Q4_0/Q8_0/BF16 (120 tokenizer cases, 192 greedy output IDs/bytes).
An optional checkpoint regression extends this across chunk/cache combinations.
See [SPM_TOKENIZER.md](SPM_TOKENIZER.md) for scope, whitespace behavior, exact
resource accounting, provenance, examples and reproduction. Other model families,
SentencePiece modes, GPT-style tokenizers and chat templates remain open.
Local validation passed 331 default workspace tests/doctests, all four optional
pinned checkpoint regressions, strict Clippy, warning-free docs, formatting and
all-target AArch64 cross-checks. The preceding BF16 commit `1ec219e` passed native
x86-64/ARM64 CI in run `47313450742`.

## M7 — Dense Qwen2 token-ID checkpoint and projection biases

Added strict qwen2 GGUF loading through shared dense preflight/storage machinery,
with architecture-specific split-half rotary order and required Q/K/V F32 biases.
Missing rotary dimension metadata infers the full head only for Qwen; Llama
requirements and tensor ordering remain intact. Optional F32 output bias is
supported. All four retained matrix formats have synthetic biased graph tests;
the trained qualification is specifically the pinned official Qwen2.5-0.5B Q8_0
checkpoint. Unsupported model families, fused QKV, sliding windows and scaled
RoPE fail closed. New public biased ownership/report fields extend the
provisional API; dense error display text is architecture-neutral.

Seven new default tests cover independent broadcast-graph bias arithmetic,
retained formats, chunks/block caches, tied BF16 output, finite shape/capacity
validation, preflight rejection and post-output-bias overflow rollback. The
existing cancellation-at-every-boundary suite now also tests biased decoders.
The large trained checkpoint release regression passes all three eight-token
continuations across contiguous/block storage and 1/4-token chunks, sharing
669,763,072 retained weight bytes. Rust never expands those Q8 matrices.

All 24 greedy IDs match pinned llama.cpp with the same weights expanded to F32.
All 151,936 next-token probabilities per prompt compare within 2e-5; observed
maximum normalized error is 5.383e-6. The reference HTTP softmax's float32
cumulative mass is not exactly one for this vocabulary, so the full distributions
are normalized in double precision on both sides; original masses/errors remain
recorded. Native Q8 probabilities and the Hello continuation differ and are
reported descriptively, with no native-activation parity claim. See
[QWEN2_GGUF.md](QWEN2_GGUF.md) and its report for pins, profiles, method and
reproduction. Qwen tokenization/chat/extra stop IDs, other checkpoints, quality,
performance and native ARM large-model qualification remain open. The previous
SPM commit `320786d` passed x86-64/ARM64 CI in run `47317257773`. Local
validation passed 338 default workspace tests/doctests, the new trained Qwen
release regression, all four existing optional checkpoint regressions, strict
Clippy, formatting, warning-free docs and all-target AArch64 cross-checks.

## M7 — Bounded Qwen2 byte BPE and trained text input

Added immutable ranked byte BPE with the Qwen2 pretokenizer, complete reversible
byte alphabet, explicit special parsing/insertion and byte-preserving decoding.
Normal/control, unknown, user-defined and unused behavior is explicit. The
metadata-only GGUF adapter rejects alternate profiles, unknown tokenizer keys,
invalid merges/IDs/types and unsupported normalization options. Chat templates
are returned as inert bounded strings. The pinned reference's normal/control
`</s>` overlay is recorded and handled without adding generation stop IDs.
No production dependency or unsafe code was added; new public tokenizer types
extend the provisional API.

The checked-in trained vocabulary contains 151,936 tokens and 151,387 ordered
merges, with 7,334 pinned public-C-API encode cases and 2,286 decode cases covering
every ID under both skip settings. Default tests additionally check malformed
vocabularies/metadata, ranks/ties/stale pairs, input/output/capacity limits, shared
callers, deep iterative merges and refusal to read tensor payloads. Generated
category/contraction data is checked exhaustively against compiled pinned
reference functions for all 1,112,064 Unicode scalars, independently of host
Unicode releases.

Fresh real-GGUF qualification passes 45 tokenizer comparisons and three raw
text-generation cases: all 24 greedy IDs match the existing F32-expanded
reference, and all generated bytes match its tokenizer. The trained tokenizer
retains 9,872,574 vector/string capacity bytes on the measured host. The optional
trained Qwen regression now derives prompts from text, checks every model/vocab
mapping and passes 1/4-token chunks with contiguous/block caches. See
[QWEN2_TOKENIZER.md](QWEN2_TOKENIZER.md) and the retained report for exact scope,
resource accounting, provenance and reproduction. Chat templates, additional EOG
sets, other profiles/checkpoints and broader M7 requirements remain open.

Local validation passed 349 default workspace tests/doctests (five optional
checkpoint tests remain ignored by default), strict Clippy, formatting,
warning-free docs and all-target AArch64 cross-checks. The modified optional
trained Qwen release regression passed separately in 92.57 seconds. The previous
Qwen decoder commit `c81a011` passed native x86-64/ARM64 CI in run `47342387324`.

## M7 — Explicit dense Mistral sliding attention and trained checkpoint

Added positive explicit sliding-window configuration to shared immutable decoder
weights and causal attention. Full-row, tiled online, contiguous-cache and direct
block/staged-cache paths apply the same absolute-position visibility rule. Empty
eligible rows are rejected before output/scratch writes; all masked inputs remain
subject to finite validation. Default full causality, full cache capacity and
all-layer commit/rollback behavior are preserved. This is masking, not eviction
or a ring buffer. Existing constructors and convenience methods remain full causal.

The Mistral GGUF entry point reuses conventional legacy Llama tensor mappings but
requires a caller-declared authoritative window; conflicting metadata rejects.
The trained converted TinyMistral-248M Q8_0 checkpoint omits its window field,
while its pinned original configuration declares 32. Qualification uses that
explicit value without mutating the file or inferring a family from its name.
Runtime retains 263,600,768 tensor bytes with F32 activations and no model-wide
expansion. Other architectures, biases, hybrid/MoE/fused/scaled profiles fail
closed. New public methods/types extend the provisional API; no production
external dependency or unsafe code was added.

An independent pinned CPU PyTorch/Transformers Mistral implementation consumes
the same reference-only expanded weights with strict tensor mapping and inverse
Q/K storage permutation. All 40 greedy output IDs match for prompt lengths
4/31/32/33/65, and the maximum full-vocabulary probability error is 2.887e-6 under
the fixed 2e-5 bound. Full-causal controls are identical through position 32 and
differ substantially beyond it (0.002223/0.541912 probability differences for
33/65-token prompts). The pinned llama.cpp legacy mapping is explicitly treated
as a full-causal control, not a sliding-window oracle; its probabilities match
the unmasked Transformers execution. Reports preserve model/config/script/
source/binary/library hashes, exact optional reference dependencies and settings.
See [MISTRAL_GGUF.md](MISTRAL_GGUF.md) for mappings, limitations and reproduction.

Four new attention tests cover independent masks, offsets, windows/tiles,
NoVisibleKey preflight, masked finite validation, staged/scattered blocks,
strided/broadcast/padded views, contiguous-cache masks, empty queries and maximum
u32 positions. Three loader/runtime tests compare all four retained formats,
windows 1/3/17/64, chunks 1/4/17 and all three decoder backends against a separate
full-sequence graph, plus guarded metadata rejection and tied output. Existing
cancellation-at-every-boundary tests additionally cover windows 1/2 across
biased/unbiased reference/online/block models. The optional trained release
regression passes all five continuations across single-token reference chunks,
nine-token online chunks and nine-token chunks in three-token KV blocks
(129.48 seconds locally), sharing/resetting model/cache ownership.

Local validation passed 356 default workspace tests/doctests, all six optional
trained checkpoint regressions, strict Clippy, formatting, warning-free docs and
all-target AArch64 cross-checks. The existing trained Qwen release regression
passed in 104.20 seconds after the shared attention change; original Llama,
Q4/Q8, BF16 and SPM regressions also passed. The preceding Qwen tokenizer commit
`b869e3b` passed both native CI jobs in run `47346017806`. Gemma, the executable
compatibility registry, broader tokenizer/checkpoint scope, representative
quality/performance and later milestone acceptance remain open.

## M7 — Gemma 3 text, rectangular attention and trained window boundary

Added `gemma3::load_gemma3` / `load_gemma3_f32`, an explicit retained-weight
Gemma 3 text decoder and a bounded local token-ID generation/probe example.
Embedding/residual width is independent of query-head width; the pinned converted
270M checkpoint is 640 vs 1024. Existing decoder configuration fields and
Llama/Qwen/Mistral constructor defaults remain intact. The new profile supplies
per-head Q/K RMS, scaled embeddings, split-half rotary, per-layer local/global
masking and rotary bases, post-attention/post-FFN RMS and tanh GeGLU. All norm
weights are already shifted GGUF multipliers. Immutable shared ownership,
capacity-based payload admission and staged all-layer cache commit remain in use.

Strict preflight rejects unknown execution metadata, malformed dimensions/types,
unsupported biases/softcaps/rotary variants and insufficient budgets before
payload reads. The known Gemma 3 27B scale variant rejects explicitly. The
qualified file retains 127 Q8_0 matrices and 109 F32 norm vectors; tied output
copies its embedding in retained storage and both copies are charged, for
463,276,544 bytes. No full-model FP32 expansion occurs in Rust. `Gemma3Config`,
`Gemma3LayerNorms`, `from_gemma3`, embedding-width/policy accessors and separate
Gemma scalar-operation reports document the provisional API additions.

An independent f64 full-sequence oracle covers rectangular projections,
nonidentity norms, distinct local/global bases, hybrid layers, all four retained
matrix formats, chunk partitions and all three cache backends. Removing masking,
layer alternation or the local base must change the oracle output. Constructor,
preflight-guard, payload-bound, reset and finite-value checks are included.
Cancellation-at-every-boundary and late budget rollback now also exercise Gemma,
checking prior caches/leases and exact successful retries.

The pinned trained GGUF is `ggml-org/gemma-3-270m-GGUF` at revision
`360e988e4c99209d62d171ca1a46aceb4b224791`, SHA256
`e00cf79514204dfe2f4d6943f277ffea7fd8a4c8e955b4b7a869cfc157694881`.
An optional CPU PyTorch 2.9.1+cpu / Transformers 4.57.3 reference runs unmodified
Gemma decoder math over the same F32-expanded weights, reversing only the norm
storage shift and using the converted GGUF/default policy. Original gated
weights/config were not downloaded. Five prefixes (2/6/511/512/513 IDs) compare
every one of 262144 probabilities; maximum observed error is 3.2071e-7 against
predeclared 2e-5 tolerance. All 24 generated IDs on three continuations and the
two intermediate prefix argmax checks match. The visibility-only control agrees
through prefix 512 and differs by 0.00031731 at prefix 513. Pinned llama.cpp also
matches all 24 generated IDs; its FP16 GELU lookup arithmetic is separately
labelled (maximum probability difference 0.00013228), not the FP32 oracle.

See `GEMMA3_GGUF.md`, `gemma3_reference.py`, `qualify_gemma3.py` and the committed
`qualification/gemma3-270m-q8.json` for exact mappings, pins, commands and
source/binary/reference hashes. The optional large-checkpoint regression checks
all three cache backends and the window boundary using shared prefix work.
The new `SUPPORT_MATRIX.md` separates executable profile, format, tokenizer,
checkpoint and hardware evidence without broadening historical reports.

Local validation passed 360 default workspace tests/doctests with seven optional
checkpoint regressions excluded by default, strict Clippy, formatting,
warning-denying docs and all-target AArch64 checks. All seven optional checkpoint
regressions passed separately on this source: the new all-cache-backend Gemma
regression took 460.75 seconds; existing Mistral and Qwen regressions took 134.17
and 109.82 seconds, and the Llama/Q4/Q8/BF16/SPM regressions also passed. Previous
Mistral commit `0bb1c03` passed both native CI jobs in run `47351978721`. This adds a trained
Gemma baseline; the executable compatibility registry, additional family/tokenizer
profiles, representative quality/performance and later release gates remain open.

## M7 — Executable compatibility registry and exact checkpoint corpus

Replaced the empty architecture availability registry with four explicit adapter
identities (Llama, Qwen2, legacy Mistral SWA and Gemma 3 text). The runtime now
routes them through the existing strict loaders; unlisted files get no implicit
checkpoint qualification. Mistral requires an explicit positive window, and
window options supplied to other profiles reject before input I/O. Abstract
metadata now supports an independent validated attention head dimension, without
changing the conventional constructor contract or making metadata a weight/model
validation substitute.

Added seven immutable exact GGUF entries: original stories260K F32, derived
Q4_0/Q8_0 with F32 down projections, BF16, Qwen2.5-0.5B Q8_0, TinyMistral-248M Q8_0
and Gemma 3 270M Q8_0. Entries pin file length/SHA-256, original repository revision,
derivation, dimensions, special IDs, retained matrix types, attention-policy
provenance, measured payload, smoke IDs and actual qualification-report pointers.
The machine-readable `docs/compatibility.json` is exported from the same Rust
catalogue and checked for equality. Corpus tests validate every model hash and
smoke expectation against actual committed reference reports, including their
nested format-specific evidence. Tokenizer profile labels link separate evidence;
registry loading does not implicitly encode text or execute chat templates.

`load_checkpoint` hashes the complete known-size immutable file with fixed 8 KiB
scratch before strict loading, then checks dimensions/context, BOS/EOS and
attention policy. This safely attaches TinyMistral's recorded window to the exact
old conversion that omitted it. Wrong IDs, lengths/digests, unsupported policy
and I/O/loader failures return structured errors. A static catalogue allocation
preserves canonical record identity across crates in release mode. The verified
wrapper is opaque, exposes read-only inspection and explicitly transfers ordinary
model ownership with `into_parts`. Filename hints never select compatibility.
RustCrypto sha2 0.10.9, already pinned for benchmark fingerprints, is now also a
runtime dependency; no local unsafe code was added. Its dependency audit remains
part of the later release/unsafe review.

`registered-generate` and `qualify_registry.py` reproduced exact identity, strict
routing and one committed expected greedy token for all seven local real
artifacts. `qualification/checkpoint-registry.json` records current source,
binary/catalogue/file-map/script hashes, environment and actual invocations.
The separate optional library regression also passed all seven files, canonical
handles and predictions in 7.72 seconds. This complements historical independent
full-vocabulary/long-generation math reports; it does not retroactively broaden
their hardware, task-quality or performance claims.

The default workspace suite passed 367 tests/doctests with eight optional
checkpoint regressions excluded. After the canonical-allocation correction,
167 affected model/runtime tests passed again. Final all-target strict Clippy,
formatting, AArch64 checks and warning-denying affected docs passed. The preceding
Gemma commit `91495ab` passed native x86-64/ARM64 CI in run `47358671623`.
See `COMPATIBILITY_REGISTRY.md`, the machine-readable catalogue and the updated
support matrix for demo, evidence and known limits. This closes the missing
registry/corpus implementation; formal milestone/release review, additional
qualified combinations and remaining roadmap quality/performance gates are
separate acceptance work.

## M8 native trained-checkpoint CI expansion

Registry commit `f0a14e4` passed both native default jobs in run `47366220038`.
The new separate trained-checkpoint jobs prepare all seven exact catalogue
artifacts and explicitly run all eight optional release regressions on native
x86-64 and ARM64. The conversion source is pinned and every downloaded or
derived artifact must match the catalogue's complete-file hash and length.
The jobs retain CPU/compiler/converter provenance, identity reports and test
logs on failure as well as success. Local integrity tests, real tiny-model
download, byte-identical derivative reproduction and all-seven CLI checks passed.
The workflow YAML and runner matrix parsed successfully. Native execution status
and limitations are tracked in [native checkpoint CI](NATIVE_CHECKPOINT_CI.md).
Run `47370121481` on commit `d572d02` passed all four jobs. The seven exact
identities and all eight optional trained regressions passed natively on both
Intel Xeon Platinum 8573C x86-64 and Neoverse N2 ARM64. The committed
`qualification/checkpoint-native-ci.json` index pins the run, job results,
per-host reports, complete compressed logs and artifact fingerprints. This
closes native trained-corpus regression coverage for the listed hosts; the
broader M8 qualification milestone remains open.

## M8 parser coverage-guided fuzz target

Added a separate locked libFuzzer test workspace and seeded parser harness. Each
input exercises production and tight resource limits; successful parses must
obey tensor range/shape/byte arithmetic invariants and reparse without any tensor
payload reads. A deterministic generator creates valid v2/v3 deep-path seeds and
malformed cases. The separate scheduled/change-triggered x86-64 workflow uses
pinned nightly/cargo-fuzz, AddressSanitizer, overflow/debug checks and bounded
time/input/RSS; it preserves logs, source/tool identity, corpus and failures.
See [parser fuzzing](PARSER_FUZZING.md) for commands, measured evidence and limits.
This extends the existing bounded property tests; it does not replace loader,
tokenizer, unsafe-boundary, race or native hardware qualification.
The final local campaign passed 6,801,312 inputs in 181 seconds with 283 MB peak
observed RSS. The native CI campaign in run `47372542107` on commit `bafbcf8`
passed 8,690,613 inputs in 181 seconds. JSON reports and compressed raw logs are
committed for both; no parser behavior or core runtime dependency changed.

## M8 dependency advisory baseline

Both complete lockfiles passed `cargo-audit 0.22.1` against clean RustSec revision
`8dd68b7c17215d78c6e099d5b13e1443128276df`: 1597 advisories, 96 inference-workspace
and 19 separate-fuzz dependencies, no known vulnerabilities or warnings. The
committed audit index pins both lockfiles, scanner executable, database and raw
JSON reports. A separate change-triggered/weekly CI workflow audits both against
one fresh snapshot, rejects vulnerabilities/warnings and preserves evidence.
See [dependency audit](DEPENDENCY_AUDIT.md) for commands and limits. This is
advisory matching; dependency source/unsafe review and license/release decisions
remain distinct open gates.

## M6 — Deduplicated aggregate shared payload admission

Hosted decoder requests now charge actual shared weight owners and fixed KV
slabs once per aggregate admission domain. Each private step allowance and token
capacity is still reserved independently; contiguous KV remains private. Equal
bytes in distinct allocations never deduplicate. Standalone decoder budgets are
unchanged. Graph reservations use the same atomic cap, including when several
worker pools join a cloned `PayloadAdmission` handle. Default pool construction
retains independent domains; mismatched explicit limits fail before startup.

Coherent private/shared/total observations and per-result logical/private/shared
getters make the distinction visible. Strong allocation owners stay pinned until
their last ledger registration is removed; queue failures, cancellation, model
errors, abandoned results and panic unwinding release leases. Domain handles and
held results can outlive every worker pool. The ledger never spans model
execution or slab locking. External caller owners, independent domains, metadata
and RSS remain outside this cap.

Six additional Rust tests cover all weight/slab identity combinations, equal-size
distinct allocations, exact caps and one-byte-short rejection, queue rollback,
concurrent decoder/graph accounting, overflow/unwind cleanup, cross-pool admission
and final-result lifecycle. The trained-checkpoint qualifier adds 80 executable
FP32/Q4_0/Q8_0/BF16 cases with direct-logit equality, held results, 1/2/4 sequences,
1/2 pools, shared-slab/contiguous KV and exact/one-byte-short caps. Both native
checkpoint CI hosts run it and preserve reports. See
[decoder hosting](DECODER_POOL.md) for reproduction and the current local report.
This supersedes the earlier per-request duplicate-charging admission limitation;
it does not establish resident scheduling, fused batches, NUMA storage locality
or steady-state tail-latency qualification.

Local validation passed 373 workspace tests/doctests (eight artifact-dependent
tests remain opt-in), all 80 trained admission cases, strict all-target Clippy,
AArch64 cross-compilation, warning-denying documentation, formatting and the
three corpus-preparation integrity tests. The committed local admission report
captures the final Rust source and executable hashes; its exact/short caps and
logit checks passed on all four tiny storage formats.

## M4 — Designated validation-shard quality measurement

The prior four-story smoke corpus now has a distinct, larger quality evaluation:
128 output-independent index-hash-selected stories from the checkpoint author's
designated weight-training validation shard, 32,439 next-token targets per format,
and paired document-bootstrap uncertainty. Complete archive and selected shard
identities are pinned and verified; the first sorted shard has 100,000 stories.
The author source/recipe revision and file hashes document the split. Tokenizer
vocabulary training includes this shard in that recipe, and historical training
inputs or inter-shard duplicates cannot be independently excluded.

All selected full tokenizations match the pinned native reference exactly.
Teacher-forced prefix/context-256 perplexity is 3.407366 for FP32, 3.748878 for
Q4_0 + FP32 down, 3.408540 for Q8_0 + FP32 down and 3.407104 for BF16. Q4_0's
paired perplexity ratio is 1.100227 (95% document-bootstrap interval
1.093177–1.107112); Q8_0's is 1.000344 (1.000060–1.000655). BF16's interval
includes one. Reports retain document indices/hashes, token counts, losses,
target accuracy, greedy agreement and complete tool/source provenance.

Seven new integrity/statistical-method tests plus three existing download tests
pass. The new scripts stream/verify the archive, retain only the selected shard,
reject corrupt cached data, use fixed sampling/scoring/bootstrap rules and reject
changed qualification inputs. Raw dataset stories remain outside the repository.
See [held-out quality](HELDOUT_QUALITY.md) for reproduction and limitations. These
measurements address quality degradation for the named tiny formats, not full
shard/document loss, the author's training-loss reproduction, arbitrary models or
downstream semantic task qualification.

## M8 — Native sanitizer and portable interpreter checks

Pinned-nightly AddressSanitizer passed all 73 native kernel/memory tests plus
four doctests locally. Matching Rust/rustdoc flags enable address/leak checking
with debug/overflow checks; prebuilt std remains outside instrumentation. Miri
passed 25 tensor, arena, workspace and concurrent KV-block tests/doctests with
host isolation and only explicit property-harness settings forwarded. Counts
include one compile-fail contract per tool; failed harness configurations and
their corrections are recorded separately from the passing test phases.

A focused author review inventoried all 17 explicit production unsafe blocks
and 11 unsafe functions in the five mapping/NUMA/SIMD files, checked their safe
entry contracts and partially traced called dependency boundaries. No critical
finding was identified within that scope; independent review and complete
dependency implementation audit remain open. New change-triggered/weekly CI
adds native x86-64/ARM64 ASan and portable x86-64 Miri, preserving reports/logs
with source/tool identities. Run `47407836417` at `ead0a15` subsequently passed
all three jobs: 77 ASan tests/doctests per native architecture and 25 isolated
Miri tests/doctests. The corrected recorder's complete reports, CPU artifacts
and compressed raw phase logs are committed with a native CI evidence index.
See [memory safety](MEMORY_SAFETY.md) and the committed raw evidence.

The preceding `65a1b91` commit passed all four native Rust CI jobs in run
`47402482653`. Both trained-checkpoint hosts also passed all 80 shared-admission
cases and eight trained regression harnesses; the current admission/CPU artifacts
are retained byte-for-byte with an evidence index.

## M8 API/provenance review — declared context

The review identified a misleading training-provenance label: GGUF context
metadata was exported as `trained_context`, although it does not establish
historical training length. The pinned stories260K author recipe specifies 512
tokens while that converted GGUF declares 2048. Catalogue schema 2 renames the
field to `declared_context`; loader/dimension documentation now describes the
actual configured/file-declared ceiling. No numeric ceiling, artifact hash,
mapping, policy or inference arithmetic changes. The canonical export regression
checks schema/value/key migration explicitly, and all four targeted model/runtime
registry tests pass. Existing historical qualification hashes retain their
original snapshot attribution; reports are not rewritten to imply a new run.
See [the catalogue migration](COMPATIBILITY_REGISTRY.md#catalogue-schema-2-context-provenance).
This finding/correction is part of the ongoing pre-stability API review, not a
claim that the full M8/M9 API/release gates have been completed.

## M8 — Same-host performance regression tracking

The latest source snapshot `f9d034a` passed all four native Rust jobs in run
`47410295377`: both default suites and both seven-artifact/eight-harness trained
checkpoint jobs. Its memory-safety run `47410295238` passed all three jobs.

New revision-to-revision tracking builds the baseline and candidate on each
native host, alternates four process rounds per revision and retains all raw
samples, source/binary identities and dispatch reports. The 15 FP32 GEMM shapes
have three measured scopes each. Repeatable >5% slowdowns require investigation;
excessive within/between-round dispersion or disagreeing rounds is inconclusive,
not passing performance evidence. Mismatched/corrupt or stale evidence fails.
The local identical-binary control completed all eight invocations: 43 of 45
measurements had no regression observed and two were noise-inconclusive, with
no investigation flags. Seven policy tests pass. New native workflow execution
passed in run `47413800063`: ARM64 had 45/45 no-regression observations; x86-64
had sixteen and 29 noise-inconclusive measurements. No investigation flag was
raised. The x86 result is still inconclusive, not release performance acceptance.
Both revisions have identical Rust source; this verifies orchestration rather
than an optimization. See [performance tracking](PERFORMANCE_TRACKING.md).

## Remaining milestone acceptance

The SDK integration guide is now compiled as a runtime doctest and included from
inside the crate, preserving future source-package builds. API policy records
Rust source compatibility rather than a stable ABI, version/MSRV rules,
exhaustive-enum/struct compatibility, error/ownership/numerical semantics and
separate catalogue schema migration. Source packaging verifies every tracked
Git blob/mode and fixed commit identity before producing deterministic-timestamp
tar/gzip plus checksums. Run `47419575123` at `3bdd6b3` passed duplicate archive comparison and a clean
source/API HTML rebuild outside Git. A separate local `0809501` extracted-source
check/release-build/runtime-doctest/warning-denying-doc rebuild passed; its report
and compressed logs are retained. Neither is a stable release approval.

Local ThreadSanitizer passed 37 pool/decoder-pool/block tests with instrumented
std, no failures/ignores/suppressions, and source/script/raw-log evidence. The
pinned nightly rejects the UBSan option; its diagnostic is recorded as an
unsupported check. Native run `47419574806` at `3bdd6b3` passed TSan's 37 checks,
both ASan jobs and Miri, with complete TSan reports/logs retained. See [memory safety](MEMORY_SAFETY.md).

The [criterion-level review](MILESTONE_ACCEPTANCE.md) maps every original roadmap
exit to demonstrations, tests, reports and limits. M0 has its foundation source
tag. M1, M2, M4, M5 and M7 technical exits have evidence for the explicitly stated
profiles; this does not invent intermediate version tags or stable releases.
M6's unconditional exits have evidence, while multi-node placement is conditional
and unverified because all retained hosts have one node. M3 has native AVX2/NEON
checks and measurements; a physically baseline-only native x86 run is still absent.

M8 and M9 remain open. A compile-checked SDK guide and explicit API/semver policy
now exist, but final API freeze/release-candidate acceptance, versioned published
docs/artifacts are unfinished; the repository license was subsequently approved
as recorded below. The review preserves additional
test-plan gaps instead of substituting narrower evidence for full acceptance.

## Next work

Complete the finite M8/M9 gates in the acceptance review: remaining test-plan
evidence/dispositions, final public API review, exact candidate qualification,
release packaging/reproduction and versioned support/docs. Broader model/tokenizer/kernel tuning, steady-state serving and
multi-node locality remain explicitly unqualified expansion areas; they must not
be silently claimed or substituted for the original release acceptance criteria.

## Repository licensing decision — 2026-12-04

The owner explicitly selected Apache-2.0 as proposed by the specification. The
root LICENSE contains the official unmodified Apache-2.0 text (SHA-256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`).
All thirteen workspace packages inherit `license = "Apache-2.0"`; ADR-012 records
the decision. This supersedes the historical unresolved-license notes above.
External model, dataset, dependency and reference licenses remain separate.
Publishing is still disabled until the final release gates pass.

## M8 — Selected trained-checkpoint intermediate tensors

A new test-only observation module captures the actual scaled embeddings and
first attention-normalized residuals in the loaded decoder. Production builds
have no tracing code/API or extra allocations. A separate clean pinned upstream
GGUF reader/dequantizer plus NumPy FP64 norm reference generates three-token
arrays for every exact registered artifact without full-model expansion.

All fourteen selected tensors, 16,896 values across seven artifacts, passed
locally under `3e-5 * (1 + abs(reference))`. The report retains complete model and
reference/module/tool identities, prompt/shape/count/error summaries and raw
passing Rust log. Two native CI stages now generate references and run this
additional ignored library test; their first execution remains to be observed.
The default library suite passes 28 tests with this large-file test ignored;
strict all-target runtime Clippy, formatting and all 22 Python integrity/policy
tests pass. See [selected intermediate protocol](CHECKPOINT_INTERMEDIATES.md).

## M3/M8 — Baseline x86 guest qualification harness

A new isolated Linux/initramfs check requires actual KVM acceleration (confirmed
through QMP), a no-AVX Westmere CPU profile, an independent CPUID/SIGILL child
probe, scalar automatic dispatch and every compiled default workspace test
executable, followed by the exact trained stories FP32 regression. It records
kernel/initrd/executable/source/driver hashes and complete guest evidence. There
is no TCG fallback or performance claim. The three local harness/format rejection
tests pass; the C probe statically compiles and correctly rejects this AVX-capable
host before child execution. All 25 Python tests pass. Actual KVM/guest execution
is still pending new native CI and is not inferred from those local checks.
See [baseline qualification](BASELINE_X86.md).

## M3/M8 — Observed baseline execution and API review

Baseline KVM run `47428508232` at `1bc68e8` passed 360 tests, zero failed and nine
large-file ignores across 75 test-executable invocations. KVM was enabled/present,
AVX actually trapped with SIGILL and automatic dispatch selected scalar. This
qualifies the recorded hardware-accelerated virtual CPU/OS profile; it is not a
bare-metal Westmere, CPU-errata or performance claim. Both ordinary default and
trained native jobs also passed at `1bc68e8` in Rust run `47428508166`.

Selected intermediate run `47422767036` passed all fourteen tensor comparisons,
16,896 values per host, on native x86-64 and AArch64. Retained reports/logs identify
each CPU and exact source/reference. A subsequent local test extension confirms
actual GGUF v3 headers, empty caches after reset and exact repeated full-vocabulary
logits for all seven artifacts; its new native execution remains pending.

The [API review](API_REVIEW.md) records ownership, lifetime, structured error,
exhaustive type, numerical, concurrency and semantic decisions. All thirteen
crates have pinned Rustdoc snapshots for both target triples (4,171 lines each,
currently identical). A new CI gate retains auto/derived traits and fails on any
unreviewed signature/inventory change. A separate identity ledger prevents silent
checkpoint-ID retargeting. All 27 Python policy/integrity tests and strict runtime
Clippy pass locally. This is candidate interface review, not the final stable
freeze/publication; M8/M9 still require exact release acceptance and artifacts.

## M9 — Versioned source SDK candidate

All thirteen workspace crates are prepared at 1.0.0. Only local SDK versions
change in the root/fuzz lockfiles; every external dependency record is unchanged.
The locked workspace check and all five runtime doctests pass locally. The
[version 1 support contract](SUPPORT_POLICY.md) defines the tested targets/MSRV,
source-only distribution, maintenance/compatibility policy and explicit known
limits. The SDK guide's external document links now select the intended `v1.0.0`
tag, which must be published and verified before claiming those URLs are live.

The stable API freeze takes effect only upon accepted publication of the exact
qualified tag. Neither a workspace version change nor the changelog is acceptance.
Registry publishing remains disabled intentionally: this deliverable is the
complete source workspace plus versioned API HTML and qualification artifacts,
not independently packaged crates.io crates. Exact candidate native/safety/fuzz/
advisory/performance/API/baseline/source-reproduction outcomes and publication
still need to be observed. The previous API-snapshot and baseline workflows at
`cbd00ad` passed, but do not stand in for the final versioned source checks.


## M0–M9 accepted — version 1 source SDK published

The accepted `v1.0.0` tag points to `bac79680ae7049f9cc230726d975fe25ef29f07e`.
All eight exact-source workflows passed: both native workspace/trained jobs; both
ASan jobs, Miri and TSan; baseline KVM; public API; advisory; parser fuzz;
performance screening; and source reproduction. Both native hosts passed the
all-seven-model GGUF-header/reset/repeat extension and 16,896 intermediate values.
The published release contains source/manifest, versioned API HTML, full retained
qualification evidence/review and checksums. All public asset bytes were downloaded
and verified. The original roadmap exits are accepted with the documented scope.

ARM performance has 45 no-regression-observed cases; x86 has 28 such cases plus
17 inconclusive noise cases, retained as inconclusive with source-review disposition.
The baseline is a no-AVX KVM CPU/OS profile, not historical bare metal. Multi-node
NUMA, optional AVX-512/SVE kernels, unsupported models/tokenizers, foreign ABI,
registry crate publishing, fused batching and serving SLAs are not claimed.
Earlier pending/candidate entries are historical; see current milestone acceptance
and `docs/qualification/v1.0.0-release.json` for final publication evidence.

## M10 — Retained F16 GGUF matrices (2026-12-05)

Added `QuantFormat::F16` (GGUF type 1) to `rci-quant`: direct little-endian
two-byte reads widened exactly with the existing FP16 conversion used for Q4_0
and Q8_0 block scales, exposed as `f16_to_f32`. F16 rows are unpacked storage,
so they accept any positive width; values are validated for finiteness like
BF16 and rejected nonfinite payloads never write outputs. The shared dense
loader (`load_llama`/`load_arch`) admits F16 two-dimensional matrices for all
four strict adapters, maps them to the retained matrix path, and keeps
`load_llama_f32` strictly FP32. Rank-one normalization vectors remain F32, as
for Q4_0/Q8_0/BF16. The preflight error text and unsupported-type message list
F16 explicitly.

Seven new `rci-quant` tests cover the format descriptor, exact widening of
hand-built bit patterns (including signed zero, subnormals, 65504 and infinities),
monotonicity of all 63,488 positive finite encodings, odd-width row decode and
fused compute, repeated embeddings, shifted row data, empty shapes, exact
length/overflow errors and element-indexed nonfinite rejection. Two new
`rci-runtime` loader tests build a synthetic GGUF whose every two-dimensional
tensor is F16 (odd FFN width 11, tied and mixed variants) and check exact
retained-payload accounting, bit-identical logits against the same weights
expanded to F32, budget boundaries, strict-F32 rejection, nonfinite values,
rank-one F16 rejection before payload reads and truncated payloads. Temporarily
removing the loader admission or the `from_gguf_type_id(1)` mapping makes the
new tests fail, confirming they exercise the new path.

No trained F16 checkpoint is measured; F16 does not become a qualified
checkpoint format. At that point K-quants were still open; they are implemented
below (synthetic evidence only). The other M10/M11/M12/M13/M14/M15 items remain
as listed in the milestone entries.

## M10 — K-quant GGUF formats Q2_K–Q6_K (2026-12-06)

`rci-quant` now retains and decodes the five standard 256-value K-quant
super-block layouts: `QuantFormat::{Q2K, Q3K, Q4K, Q5K, Q6K}` map to GGUF ids
10–14 with 84/110/144/176/210-byte super-blocks. Layouts, byte offsets and
packed-scale unpacking follow pinned ggml revision
`59b716523f1ba73be12a9f0f51eb4c072b7fa523` rather than a written description.
Decode reproduces ggml's arithmetic order (separate scale multiply and minimum
subtraction), and one shared 256-value stack buffer serves `decode_row`,
`embedding`, `dot_row`, `gemv` and `gemm`, so no format expands a matrix.

Construction now requires 256-element-aligned rows and checks every FP16 scale
and min field (`d` and, where present, `dmin`) for finiteness before any read;
`QuantFormat::scale_offsets` is the single source for that rule. `rci-gguf`
maps ids 10–14 to `TensorType::{Q2K..Q6K}` with the same alignment rule and keeps
IQ ids unsupported. The shared dense loader (`load_llama`/`load_arch`, used by
the Llama, Qwen2, explicit-Mistral and Gemma 3 adapters) admits them for
two-dimensional matrices, keeps the compressed payload and passes it to
`OwnedQuantMatrix`; rank-one norms stay F32 and `load_llama_f32` still rejects
them.

`scripts/generate_quant_fixtures.py` builds a reduced shared library from the
pinned revision (only `ggml-quants.c` plus a link-only FP16 table stub; the
dequantizers use ggml's own software FP16 conversion) and emits `q2_k`–`q6_k`
fixtures covering zero, positive, negative and subnormal scale/min pairs.
Regenerating the older Q4_0/Q8_0/BF16 fixtures from that library reproduces them
byte-for-byte, and the provenance file records the revision, library hash and
every fixture hash.

`crates/rci-quant/tests/k_quants.rs` (5 tests) pins id/byte/element descriptors,
bit-exact decode of all five fixtures as one 1024-wide row and as four 256-wide
rows, fused dot/GEMV/GEMM/embedding parity against the expanded reference,
non-finite `d`/`dmin` rejection at each offset, and unchanged caller output on
argument errors. `crates/rci-gguf/tests/parser.rs` gained a K-quant range test
(ids 10–14, byte lengths, alignment, unassigned ids still rejected).
`crates/rci-runtime/tests/llama_loader.rs` gained two tests: a synthetic 256-wide
model whose attention/FFN projections are stored in each K-quant format executes
identically to its expanded F32 twin over two incremental steps while retaining
fewer bytes, and malformed rows or non-finite super-block scales reject. Shifting
the `Q3K` packed-scale field one position fails the two fixture tests; removing
the K-quant ids from the loader preflight fails the execution test.

No trained K-quant checkpoint, real-artifact continuation parity, catalogue entry,
IQ variant or optimized kernel is claimed; those M10 exit criteria and the M11
work remain open.

## M12 — Generation stop conditions (2026-12-05)

`rci-runtime::stop` adds the two stop mechanisms a token-level generator can
support. `StopIds::new(ids, vocabulary)` validates several end-of-generation
token IDs before any decoder state changes and rejects out-of-vocabulary IDs,
duplicates and a zero vocabulary. `GreedyGenerator::with_stop_ids` and
`SamplingGenerator::with_stop_ids` attach the set and compose with every
constructor, including chunked and cancellable setup. A matching token is
committed like any other token (counted, cached, in sampler penalty history) and
then reports `StopReason::StopId(id)`; later calls return `None`, and the single
`GenerationConfig::stop_token` keeps priority with `StopReason::StopToken`.
`TextStopMatcher` handles literal stop strings over incrementally decoded text:
it rejects empty/duplicate strings, holds back only the longest suffix that is
still a prefix of a stop string, prefers the earliest then longest match, and
reports the matched sequence index with exactly the text to emit before it.

The new `crates/rci-runtime/tests/stop.rs` (11 tests) covers validation, every
first-occurrence stop ID in both generators with committed progress, stop-token
precedence, sampler state after a stop, chunk-split and same-chunk matching,
tie-breaking, pass-through and held-back text, and UTF-8 boundaries. Replacing
the `StopIds` check with an unconditional miss fails three of those tests, so
they exercise the new path. The public API snapshot gained 87 lines in
`rci-runtime` only (4,372 per target) and was regenerated, not hand-edited.

Chat-template execution landed in the M12 text layer (see
[CHAT_AND_SAMPLING.md](CHAT_AND_SAMPLING.md)); the remaining tokenizer-profile
work is tracked below. The stop-string matcher performs exact case-sensitive
matching with no Unicode normalization.

## M10 — Multi-part GGUF shards and catalogue schema 3 (2026-12-05)

`load_llama_shards`/`load_llama_f32_shards` (and the matching Qwen2, explicit
Mistral SWA and Gemma 3 entry points) load the parts of one model through the
same strict adapter. Every part is parsed first; a bad part fails as
`ShardDirectory { index, error }` before any payload read. The merged set
requires `split.count` equal to the supplied part count and unique contiguous
`split.no` values, rejects metadata keys that disagree across parts, rejects a
tensor name declared by two parts, and validates `split.tensors.count` against
the merged tensor directory when present. Each tensor is read from the part
that declares it. One `max_weight_bytes` budget covers the set: the preflight
sums all parts and retained allocations accumulate across them, so an aggregate
that exceeds the budget fails exactly where the equivalent single file fails.

The compatibility catalogue is schema 3. Each entry now carries
`sharding: { part_count, split_metadata_keys, aggregate_admission_budget }` and
`Checkpoint::shard_count()`; all seven registered artifacts remain single-file
entries and every schema-2 field is unchanged, so existing entries stay valid.
`rci_model::compatibility::SPLIT_METADATA_KEYS` records the three split keys.

`crates/rci-runtime/tests/sharded_gguf.rs` (9 tests) covers synthetic one-, two-
and three-part sets reproducing single-file logits exactly, a missing part, a
duplicate index, an out-of-range index, missing split metadata on a multi-part
set, conflicting and repeated-but-equal metadata, a tensor duplicated across
parts, declared tensor-count mismatch, a truncated part identifying its index,
and the aggregate budget boundary (exact budget loads, one byte less fails for
both the shard set and the single file). Disabling the split-count check, the
cross-part duplicate-tensor check, the metadata-conflict check or the budget
ceiling each fails exactly one of these tests.

Shard sets can also be verified against exact complete-file identities before
loading: `registry::ShardIdentity`, `ShardSetIdentity` and
`load_sharded_architecture` take caller-supplied per-part lengths and SHA-256
digests, require the identity count to match the supplied parts, and hash each
part with the same bounded rules as the single-file registry path, reporting
`ShardCountMismatch`, `ShardLengthMismatch { part, .. }` or
`ShardDigestMismatch { part, .. }` before the parser runs. No multi-part artifact
is registered in the catalogue, so this cannot label a file qualified. The three
new tests cover a verified load matching single-file logits, count/length/digest
rejection, and a single flipped payload byte caught after identity capture;
disabling the digest comparison or the part-count check fails that test, while
the pre-hash length check is additionally backed by a post-hash re-check.

K-quants remain untouched: they need pinned ggml dequantizer fixtures, which
this environment does not have, and inventing block layouts would not meet the
milestone's evidence rule. No sharded real checkpoint is measured; the shard
coverage is synthetic.

## M12 — Chat-template execution (2026-12-05)

`rci-runtime::chat` renders a GGUF `tokenizer.chat_template` string through a
bounded mini-Jinja subset: `{{ }}`/`{% %}`/`{# #}` delimiters with `-` whitespace
control, `if`/`elif`/`else`/`endif`, `for ... in ...`/`endfor` with
`loop.index0`/`index`/`first`/`last`, `set`, `==`/`!=`, string concatenation and
integer `+`, `and`/`or`/`not`, the `trim` filter, string/integer/boolean
literals, and `ident`, `ident.name`, `ident[expr]` paths over `messages`,
`add_generation_prompt`, `bos_token`, `eos_token`, loop variables and `set`
names. Integers and booleans are stringified on output; lists and maps are
rejected. Output is capped at 8 MiB. `render_chat_tokens` encodes the rendered
text with a caller tokenizer, so the path is exercised end to end rather than
stopping at a string.

Everything outside the subset fails with `ChatTemplateError` carrying a byte
offset: unsupported tags and filters, function calls, unknown variables and
properties, wrong or out-of-range indexes, mismatched types, unclosed or
mismatched blocks, `elif`/`else` misuse, malformed delimiters/expressions, `for`
over a non-list, container output, empty roles and the output cap. Registry
loading still never executes a template; the caller supplies the string.

`crates/rci-runtime/tests/chat.rs` (10 tests) pins exact Llama-3-style and
ChatML-style prompt bytes, determinism, comments and whitespace trimming,
`for`/`set` scoping, the output cap boundary, empty roles, a ByteTokenizer round
trip through `render_chat_tokens`, and each documented exclusion. Removing the
unsupported-tag error, the unknown-variable error, the unclosed-block error or
the filter allowlist each makes the exclusion test fail. No per-family pinned
conversation corpus and no tools/multi-modal rendering are measured or claimed.

## M12 — Byte-BPE tokenizer profiles and metadata registry (2026-12-05)

`rci-tokenizer` now exposes one byte-level ranked BPE engine, `ByteBpe`, with a
`Pretokenizer` selector. `Qwen2` keeps the pinned Qwen2 split rules (each number
is one pretoken); `Llama3` implements the GPT-style Llama 3 split rules (number
runs group up to three digits, contractions case-insensitive). Both profiles use
the GPT-2 byte alphabet, the same ranked-merge algorithm and the same Unicode
category tables, so the engine and its validation are shared.
`Qwen2Bpe` and the `rci_tokenizer::qwen` module path remain as aliases, so
existing imports still compile.

`rci_runtime::tokenizer_registry` selects the profile from exact GGUF metadata
only: `tokenizer.ggml.model=gpt2` with `pre=qwen2` or `pre=llama-bpe`. A missing
key, a non-string key, any other model (including SentencePiece's `llama`) and
any other `pre` value fail with a typed `TokenizerRegistryError`
(`Missing`/`NotAString`/`UnsupportedModel`/`UnsupportedPre`/`Load`); there is no
default, filename inference or nearest-profile fallback. `load_tokenizer` parses
the directory, selects the family and builds it through the same strict
validation as the fixed loaders (allowlisted `tokenizer.*` keys, budget checks,
byte alphabet, merge outputs, unique unknown token, control BOS/EOS, and the
Qwen2-only `</s>` overlay). `load_llama3_bpe` and `load_qwen2_bpe` are
fixed-profile entry points that reject each other's metadata. The
`qwen2-tokenize` example is a real runtime path through `load_tokenizer`, so no
shipped tokenizer-inspection example fixes a `pre` value; `qwen2-text` keeps the
fixed Qwen2 loader because its weights come from the Qwen2-only adapter.

`crates/rci-tokenizer/tests/byte_bpe.rs` (4 tests) pins the profile difference
(`"12"` merges under Llama3 but not Qwen2; `"1234"` splits `12|3|4` vs
`1|2|3|4`), case-insensitive contractions, UTF-8/whitespace round trips and the
retained Qwen2 builder. `crates/rci-runtime/tests/tokenizer_registry.rs` (5
tests) pins every selection row, loads both profiles end to end from a synthetic
metadata-only GGUF, checks fixed-loader cross-rejection and unknown-key failure,
and proves that the auto-selected path encodes the same IDs as the matching
fixed loader for both profiles; its final guard requires the two profiles to
disagree on digit grouping so the equality cannot pass vacuously. Forcing an unknown `pre` to fall back to Qwen2 fails two registry
tests; disabling the Llama 3 number rule fails the grouping test.

No real Llama 3 GGUF, trained vocabulary or pinned differential text corpus is
used, so this is synthetic-fixture evidence for the split rules and selection,
not a qualified per-family tokenizer. Other `pre` values, SentencePiece through
the registry, precompiled character maps and `rci-core` tokenizer configuration
remain open.
