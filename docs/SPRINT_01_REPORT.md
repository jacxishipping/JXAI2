# Sprint 01 — Foundation review

Date: 2026-12-03. Qualified implementation revision:
`18000ca0fb6e1e1c80684dd44445699850ff364a`.

The foundation provides Linux hardware discovery, validated borrowed tensor
views, scalar FP32 operations, bounded GGUF directory inspection, memory
primitives, deterministic kernel dispatch and reproducible microbenchmarks.
It does not execute language models. The next milestone is M1 runtime core.

## Deliverables and interface review

| Boundary | Delivered contract | Deliberate limitation |
| --- | --- | --- |
| `rci-hardware` | Best-effort JSON snapshot; advertised, usable and compiled features distinguished | Host RAM/topology are not container budgets; unknown observations stay null |
| `rci-tensor` | Private validated shape/stride/span invariants and typed borrowed views | No owning model tensor; F16/BF16 metadata only; quantization placeholders reject storage views |
| `rci-kernels` | Seven FP32 scalar operations, shared validation and immutable built-in registry | Single thread; no optimized implementation or external candidate registration |
| `rci-gguf` | Bounded v2/v3 little-endian metadata and nonoverlapping unpacked tensor ranges | No architecture compatibility validation, model loading or quantized tensors |
| `rci-memory` | Owned reads, unsafe immutable-file mapping, aligned byte workspace, disjoint arena, advisory admission and metrics | Mapping immutability is caller-enforced; admission does not reserve RAM |
| `rci-bench` | Verified deterministic GEMM/GEMV, JSON provenance/statistics and six Criterion workloads | Synthetic kernel timings; no tokens, models or llama.cpp comparison |
| Remaining seven crates | Workspace/API scaffolds | Core/runtime/model/attention/quant/tokenizer/scheduler have no execution implementation |

Production dependencies remain directed from benchmarks to kernels, tensor,
hardware and memory, and from kernels to tensor/hardware. The parser has only
serde as a production dependency. Its cross-crate execution fixture uses dev
dependencies, avoiding a production parser-to-runtime dependency. No HTTP,
Python or C++ inference runtime is mandatory.

Public APIs remain provisional before v1.0. Tensor metadata constructors enforce
invariants; mutable views reject overlapping layouts conservatively. GGUF report
fields are public inspection data, so future loaders must validate their inputs
rather than treating caller-constructed reports as trusted. GGUF dimensions are
fastest-first and tensor views are row-major; the integration fixture reverses
dimensions explicitly and decodes little-endian floats without pointer casts.
Registry previews do not execute or write, while run reports identify the actual
implementation that completed. Errors validate before kernel output writes;
nonfinite numerical inputs follow the documented scalar IEEE contracts.

No further interface change was required in this review. A future owning tensor
and execution-plan API should be designed in M1 rather than presenting borrowed
foundation interfaces as a stable inference SDK.

## Qualification evidence

A fresh local Git clone at the implementation revision used a new target
directory and the pinned Rust 1.85.0 toolchain. The dependency cache was reused;
this verifies a fresh source/build tree, not an offline dependency bootstrap.
These commands passed there:

```sh
cargo check --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --workspace --release --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --target aarch64-unknown-linux-gnu --locked
cargo bench -p rci-bench --bench scalar --locked -- --test
cargo bench -p rci-bench --bench scalar --locked
```

Workspace results: 78 tests and six doctests passed, including compile-fail
checks. The Day 9 parser campaign passed 10,000 cases for each of three
properties. Inspect-hardware and inspect-kernels examples emitted JSON. An
independently encoded GGUF fixture parsed with the expected dimensions/byte
range; its truncated payload failed. The fresh source tree remained clean.

Both native Linux x86-64 and AArch64 CI jobs passed check, formatting, strict
Clippy, tests, Criterion smoke, release build and docs for the implementation
revision: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47204680604).

## Retained scalar baselines

[Baseline artifacts](baselines/18000ca/) retain complete JSON reports, Criterion
console output, all six workloads' raw samples/estimates and SHA-256 checksums.
They were captured from the clean implementation revision on Linux x86-64,
AMD EPYC, Rust 1.85.0, with one executing kernel thread. JSON reports confirm
clean compiled and runtime revisions and include the source fingerprint,
hardware, affinity, metrics and verification results. Exact processor SKU,
thermal state, RAM speed and storage details are unavailable.

| JSON workload M×K×N | Median µs | Median GFLOP/s | Actual implementation |
| --- | --- | --- | --- |
| gemm 32×64×32 | 166.420 | 0.788 | `scalar.f32.gemm` |
| gemv 128×256×1 | 65.100 | 1.007 | `scalar.f32.gemv` |

Each JSON workload used ten warmups and 50 measured calls, plus the recorded
preflight call. The measurement includes view construction, dispatch, scalar
execution, report construction and output observation. Both passed independent
f64 verification. Criterion completed all six documented workloads and retains
outliers; its direct-call timing scope excludes dispatch. Its measurements and
the JSON measurements must not be treated as interchangeable.

Commands for the retained JSON measurements:

```sh
cargo run --release -p rci-bench --locked -- gemm --m 32 --k 64 --n 32 --warmup 10 --runs 50
cargo run --release -p rci-bench --locked -- gemv --m 128 --k 256 --warmup 10 --runs 50
```

Compilation and test workloads completed before timed measurement. CPU affinity
and the host environment were observed without isolation or governor changes.
These are diagnostic foundation baselines, not performance regression gates or
comparison claims. No llama.cpp engine, model or token workload was measured.

## Known limitations and next work

No tokenizer, execution graph, owning tensor lifecycle, model architecture,
attention, KV cache, prefill or generation is implemented. Quantization and SIMD
are future milestones. Synthetic FP32 measurements do not establish competitive
LLM throughput. Linux x86-64/AArch64 are the validated targets; other systems
are not qualified.

The Day 9 allocation-budget finding is fixed and regression-tested. The
[foundation review](FOUNDATION_REVIEW.md) records the author review of the single
production unsafe block and dependency tree. Miri on the pinned stable compiler,
sanitizers, sustained coverage-guided fuzzing and independent unsafe review
remain unverified. Parser bounds constrain work and requested storage, not exact
RSS. Dependency metadata review is not a vulnerability audit.

Repository licensing remains an owner decision and Cargo publishing is disabled.
A foundation Git milestone is a source snapshot, not a package publication or
stable API promise.

M1 should first add checked owning tensor storage and a small deterministic
execution plan over existing scalar operations. Add execution lifetime/buffer
validation and a synthetic graph fixture before sessions, parallel workers or
model adapters. A real model/checkpoint and test-asset license still need to be
chosen before M2 inference acceptance.
