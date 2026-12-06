# Rust CPU Inference Engine — Project Pack

**Project:** Independent native Rust CPU inference library  
**Platform:** Linux, x86-64 and AArch64  
**Model container:** GGUF first  
**Primary objective:** Maximize correct LLM prompt-processing (prefill) throughput  
**Secondary objective:** Competitive autoregressive generation performance  
**Distribution:** Rust library / SDK; CLI utilities for inspection and benchmarking  
**GPU:** Out of scope for the initial project

## Documents

- [PROJECT_PLAN.md](PROJECT_PLAN.md) — goals, scope, architecture, workstreams, dependencies, risks and delivery strategy.
- [ROADMAP.md](ROADMAP.md) — staged releases, milestones, exit criteria and sequencing.
- [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md) — crate layout, interfaces, data flow and technical decisions.
- [KERNEL_PLAN.md](KERNEL_PLAN.md) — kernel inventory, implementation order, dispatch and optimization strategy.
- [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) — reproducible comparison protocol against llama.cpp.
- [TEST_PLAN.md](TEST_PLAN.md) — correctness, compatibility, portability, safety and performance acceptance tests.
- [SPRINT_01.md](SPRINT_01.md) — first 10-working-day sprint with tasks and deliverables.
- [DECISIONS_AND_RISKS.md](DECISIONS_AND_RISKS.md) — decision register, assumptions, risks and mitigations.

## Project rules

1. Never claim a kernel, instruction set or acceleration path was used unless runtime dispatch confirms it.
2. Keep a correct scalar implementation as the reference for every optimized operation.
3. Do not silently reinterpret unsupported GGUF tensor types or model architectures.
4. Benchmark against an optimized, pinned llama.cpp build using equivalent inputs and settings.
5. Report prefill and generation separately.
6. Treat model files as untrusted input and validate all offsets, lengths and arithmetic.
7. Do not claim support for a model architecture until its complete execution path passes integration tests.
8. Keep the core inference library independent of HTTP servers, Python and mandatory C++ inference runtimes.

## Status

The workspace implements checked tensors/GGUF loading, scalar and AVX2/NEON
FP32 kernels, incremental decoding, chunked prefill, greedy generation and bounded
concurrent request hosting. Four strict architecture profiles cover seven exact
qualified GGUF artifacts; retained Q4_0/Q8_0/F16/BF16/Q2_K–Q6_K weights use FP32
activations
(F16 is widened exactly and has synthetic loader coverage only).
Text support is limited to the explicitly qualified Llama/Qwen2 tokenizer profiles;
a separate metadata-selected byte-BPE registry also covers the Llama 3 split
rules with synthetic-fixture evidence only.
The **1.0.0 source SDK is accepted and published** at tag `v1.0.0`, exact commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`. The release provides source/checksums,
versioned API HTML and the complete qualification bundle. See the
[publication evidence](docs/qualification/v1.0.0-release.json) and
[support policy](docs/SUPPORT_POLICY.md).
The repository is licensed under [Apache-2.0](LICENSE), approved by its
owner on 2026-12-04; external assets retain their own licenses.
See the [roadmap acceptance review](docs/MILESTONE_ACCEPTANCE.md)
for criterion-level evidence and remaining gates.

Start with the [SDK integration guide](docs/INTEGRATION_GUIDE.md),
[support matrix](docs/SUPPORT_MATRIX.md) and [API/versioning policy](docs/API_POLICY.md).

## Development

The Sprint 01 foundation is implemented. See the [sprint review](docs/SPRINT_01_REPORT.md)
for qualification evidence, API boundaries and known limitations. Install Rust
using rustup, then run:

```sh
cargo check --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

The toolchain is pinned in `rust-toolchain.toml`. See
[CONTRIBUTING.md](CONTRIBUTING.md) for all checks and the unsafe-code policy, and
[implementation status](docs/IMPLEMENTATION_STATUS.md) for completed scope and
next steps. See the [Llama GGUF adapter](docs/LLAMA_GGUF.md) for the strict token-ID inference path and checkpoint-specific limits.
The [native trained-checkpoint jobs](docs/NATIVE_CHECKPOINT_CI.md) prepare seven
exact public artifacts and run the optional model regressions on x86-64 and ARM64.
The [parser fuzz target](docs/PARSER_FUZZING.md) runs seeded coverage-guided
campaigns with AddressSanitizer in a separate pinned test-tool workspace.
The [same-host performance tracker](docs/PERFORMANCE_TRACKING.md) compares
revision pairs on each native platform, including explicit inconclusive results.
The [dependency advisory gate](docs/DEPENDENCY_AUDIT.md) checks both lockfiles
against a current RustSec snapshot and records the exact audit inputs.

Inspect this machine as JSON:

```sh
cargo run -p rci-hardware --example inspect-hardware --locked
```

See [hardware discovery](docs/HARDWARE_DISCOVERY.md) for field meanings and
platform limitations.

Tensor shapes, strides, alignment and borrowed views are available in
`rci-tensor`; see [tensor contracts](docs/TENSOR_CONTRACTS.md) for examples,
supported types and validation rules.

Scalar FP32 elementwise, dot, GEMM/GEMV and RMSNorm references are available in
`rci-kernels::scalar`; see [scalar kernels](docs/SCALAR_KERNELS.md) for their
numerical contracts and current limits.

Inspect a supported GGUF model directory as JSON:

```sh
cargo run -p rci-gguf --example inspect-model --locked -- /path/to/model.gguf
```

See [GGUF inspection](docs/GGUF_INSPECTION.md) for limits and supported tensor
types, including the implemented Q4_0/Q8_0 and Q2_K–Q6_K layouts. Unsupported
types reject
rather than guessing a block layout.

`rci-memory` provides file storage, aligned scratch bytes, arenas and advisory
memory admission; see [memory foundations](docs/MEMORY_FOUNDATIONS.md) for
mapping safety requirements and current limits.

The built-in kernel registry retains eighteen scalar FP32 references and
automatically selects AVX2/NEON for seven contiguous operations when usable.
See [SIMD kernels](docs/SIMD_KERNELS.md) for tests, measurements and limits. Inspect its compiled kernels
and an executed dot product:

```sh
cargo run -p rci-kernels --example inspect-kernels --locked
```

See [kernel registry](docs/KERNEL_REGISTRY.md) for selection and fallback rules.

Measure a synthetic FP32 kernel and emit JSON:

```sh
cargo run --release -p rci-bench --locked -- gemm --m 32 --k 64 --n 32
cargo bench -p rci-bench --bench scalar --locked
```

See [benchmark harness](docs/BENCHMARK_HARNESS.md) for report fields, timing
scope and limits. These commands measure kernels; model measurements use the
separate [prefill commands](docs/CHUNKED_PREFILL.md).

The first M1 runtime slice adds contiguous owning tensors and checked sequential
FP32 execution plans. Run a synthetic projection/residual graph:

```sh
cargo run -p rci-runtime --example synthetic-plan --locked
```

See [initial runtime core](docs/RUNTIME_CORE.md) for IDs, shape inference, payload
budgets, lifetime analysis, exact-shape buffer reuse and synchronous sessions
with explicit reset. Complete incremental decoder/model paths are described below.

A larger synthetic normalization/projection/gating/residual graph and explicit
single-worker configuration are also available:

```sh
cargo run -p rci-runtime --example synthetic-feed-forward --locked
```

The graph is checked against independent f64 mathematics. Direct/session execution uses one calling-thread worker. A bounded request pool
can run independent graphs on multiple workers:

```sh
cargo run -p rci-runtime --example pooled-requests --locked
```

The request pool enforces an aggregate payload reservation budget across queued
work, active requests and retained results. A diagnostic scaling command emits
JSON with verified outputs and build/environment provenance:

```sh
cargo run --release -p rci-bench --example pool-scaling --locked
```

See the [benchmark guide](docs/BENCHMARK_HARNESS.md) for its timing scope and limits.

Abstract decoder metadata, vocabulary/token-ID validation and tokenizer contracts
are available, with a synthetic UTF-8 byte tokenizer for fixtures:

```sh
cargo run -p rci-model --example token-boundary --locked
```

See [model/token interfaces](docs/MODEL_TOKEN_INTERFACES.md). The architecture
registry routes four explicit execution profiles; exact checkpoint/tokenizer
qualification is documented below.

Execution plans also accept separate bounded u32 token inputs for embedding,
SiLU/SwiGLU and masked softmax nodes. Run a synthetic token-scoring graph:

```sh
cargo run -p rci-runtime --example token-scores --locked
```

See [runtime contracts](docs/RUNTIME_CORE.md) for token namespaces, ownership and
payload accounting. Synthetic decoding and qualified checkpoint adapters are
documented below.

A direct scalar causal MHA/GQA/MQA reference is available with explicit position
ranges and caller-owned scratch; see [causal attention](docs/CAUSAL_ATTENTION.md).
Attention dispatch is available in runtime plans with bounded scratch accounting.
A complete synthetic decoder forward pass is available:


```sh
cargo run -p rci-runtime --example synthetic-transformer --locked
```

It connects embeddings, RoPE, causal MHA/GQA/MQA attention, SwiGLU blocks and
final logits, validated against independent f64 mathematics. See
[synthetic transformer](docs/SYNTHETIC_TRANSFORMER.md) for scope and limits.

Bounded KV ownership and explicit multi-layer incremental FP32 decoding are
available; see [KV cache contracts](docs/KV_CACHE.md) and
[incremental decoder](docs/INCREMENTAL_DECODER.md). [Bounded greedy generation](docs/GENERATION.md) supports token IDs;
the [Llama GGUF adapter](docs/LLAMA_GGUF.md) loads conventional dense
Llama weights. [stories260K FP32 reference qualification](docs/LLAMA_QUALIFICATION.md)
records exact greedy-token agreement with pinned llama.cpp.
[Original Llama SentencePiece BPE](docs/SPM_TOKENIZER.md) now supports text input
for that checkpoint. `llama-tokenize` inspects exact IDs/bytes; `llama-text` runs
bounded text-to-token-to-generation with the qualified retained weight formats.
Additional tokenizer modes and chat templates remain unsupported. A separate
[dense Qwen2 token-ID adapter](docs/QWEN2_GGUF.md) qualifies the pinned trained
Qwen2.5-0.5B Q8_0 checkpoint with F32 activations, attention biases and split-half
RoPE. [Qwen2 byte BPE](docs/QWEN2_TOKENIZER.md) adds bounded raw text input,
explicit special parsing and exact byte output for that trained checkpoint.
`qwen2-tokenize` and `qwen2-text` demonstrate these paths; `qwen2-tokenize`
selects the Qwen2 or Llama 3 byte-BPE profile from exact GGUF metadata through
`tokenizer_registry::load_tokenizer`
([tokenizer profiles](docs/TOKENIZER_PROFILES.md)); the Llama 3 profile has
synthetic-fixture evidence only.
An [explicit Mistral sliding-window adapter](docs/MISTRAL_GGUF.md) adds trained
TinyMistral-248M Q8_0 token-ID inference with boundary-crossing reference checks.
The old GGUF omits its window field, so this profile requires the caller to
supply the authoritative positive window; no filename-based inference is used.
The [provisional support matrix](docs/SUPPORT_MATRIX.md) separates implemented
profiles from exact checkpoint, tokenizer and hardware evidence.
The [executable compatibility registry](docs/COMPATIBILITY_REGISTRY.md) routes
four strict adapters and verifies seven pinned artifacts by complete-file SHA-256.
Its [machine-readable catalogue](docs/compatibility.json) records exact limits and
evidence; `registered-generate` demonstrates identity-checked local inference.
A [Gemma 3 text adapter](docs/GEMMA3_GGUF.md) adds independent embedding/query
widths, per-head and post-branch norms, tanh GeGLU and hybrid local/global
attention. Its pinned 270M Q8_0 token-ID checkpoint is compared to independent
FP32 Transformers and pinned llama.cpp, including the 512-position boundary.

Q4_0/Q8_0 block decoding and compressed scalar dot/GEMV/GEMM references are
joined by [K-quant storage and scalar compute](docs/K_QUANTS.md) for Q2_K–Q6_K,
which is synthetic-fixture evidence only and is not checkpoint-qualified;
[Q4_0/Q8_0 qualification](docs/QUANTIZED_QUALIFICATION.md) is unchanged, and
available in `rci-quant`. The GGUF loader and incremental decoder also execute
compressed Q4_0/Q8_0 matrices with FP32 activations. [Tiny-checkpoint numerical
and perplexity measurements](docs/QUANTIZED_QUALIFICATION.md) and a
[128-story validation-shard evaluation](docs/HELDOUT_QUALITY.md) are available;
broader model/task quality remains unqualified. See [quantized kernels](docs/QUANTIZED_KERNELS.md).
[Retained BF16 matrices](docs/BF16_QUALIFICATION.md) are also supported with F32
normalization vectors and FP32 activations. Exhaustive conversion fixtures and
a pinned tiny-checkpoint comparison are available. Broader checkpoint and
representative quality qualification remain pending.

[Tiled online causal attention](docs/ONLINE_ATTENTION.md) is available as an
explicit incremental-decoder option with bounded score scratch and local
reference comparisons. Broader prefill optimization and qualification remain open.

[Chunked prefill and local model measurements](docs/CHUNKED_PREFILL.md) cover
explicit partial-progress errors, payload bounds and pinned llama.cpp comparisons.

[Cooperative request cancellation](docs/CANCELLATION.md) supports graph jobs,
sessions, incremental decoding, chunked prefill and generation with explicit
state-preservation and payload-release semantics.

[Bounded batch formation](docs/BATCHING.md) groups compatible requests by length,
with oldest-first fairness, explicit admission limits and worker-pool integration
tests for variable-length workloads.

[Shared block KV storage](docs/BLOCK_KV.md) provides bounded per-sequence block
ownership, recycling and direct block-backed online attention.
[Block-backed decoding](docs/BLOCK_DECODER.md) adds all-layer leases, shared-pool
admission and staged attention without full-prefix copies.

[Packed SIMD GEMM](docs/PACKED_GEMM.md) adds four-row weight reuse, bounded
stack packing and shape-aware selection, with kernel and local-model measurements.

[Shared decoder weights](docs/SHARED_WEIGHTS.md) adds explicit Arc-backed model
ownership across independent sequences, with conservative admission and real
FP32/Q4_0/Q8_0 retained-payload reports.

[Incremental worker hosting](docs/DECODER_POOL.md) runs owned decoder chunks on
the bounded pool with ownership-preserving rejection, cancellation and shared
payload admission. Raw FP32/Q4/Q8 reports cover 1/2/4-worker request scaling.

[Verified worker placement](docs/WORKER_PLACEMENT.md) adds optional Linux CPU
affinity and NUMA-aware CPU selection, verified worker startup and explicit
placement/error reports. CPU binding does not migrate or bind model memory.

[NUMA memory policy](docs/NUMA_MEMORY.md) adds optional verified worker memory
policies and bounded first-touch page-location probes. Existing model buffers
are not migrated; single-node and unavailable observations are reported explicitly.
