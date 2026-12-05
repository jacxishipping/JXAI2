# Public Rust API review for the stable candidate

Review date: 2026-12-04. This is an author review of the implemented source API,
not an independent audit or release acceptance. The reviewed interface is
captured in [26 target/crate snapshots](api/manifest.json), generated with
`nightly-2025-03-01` Rustdoc JSON and `cargo-public-api 0.44.2`. Each target has
4,171 rendered lines. Both target interfaces are currently identical. The
manifest records raw JSON/snapshot hashes and the actual Rust source fingerprint;
it does not relabel earlier numerical or sanitizer reports as new runs.

## Review decisions

| Boundary | Decision and retained contract |
|---|---|
| Distribution | Release all thirteen crates together as the source SDK. `rci-runtime` is the application entry point; `rci-core` and `rci-scheduler` remain reserved empty boundaries. No claim of a published crates.io package or foreign ABI. |
| Paths and construction | Freeze existing public module paths, aliases, fields, constructors, trait bounds and exhaustive error/configuration variants. No cosmetic pre-release rename is necessary. New variants/fields on exhaustive externally constructible types require compatibility review and usually a major release. |
| Tensor ownership | `TensorElement` is sealed to supported primitive representations. Owned storage and checked metadata keep invariants private; mutable slices cannot change allocation length/shape. Views retain borrowing lifetimes and checked bounds/strides/alignment. The snapshot retains generic Send/Sync bounds. |
| Mapping and workspaces | `MappedFile::map` remains explicitly unsafe with a documented file-immutability safety obligation. Safe owned reads are available. Arena allocations are bounded, aligned disjoint slices; borrowed results cannot outlive their owners. This review does not make externally mutable mapped files safe. |
| Loading | Strict metadata, tensor-name/shape/format and budget checks remain mandatory. Exact checkpoint loading verifies complete bytes. A caller-supplied `Read + Seek` must represent the same immutable snapshot through verification/loading; the API does not authenticate a changing reader. The private `LoadedCheckpoint` pair prevents accidental mutation of the verified association. |
| Registry semantics | Freeze checkpoint ID → bytes, architecture, tensor formats, dimensions, tokenizer and adapter-policy identities. Different conversions/policies get new IDs. The [identity ledger](api/checkpoint-identities.json) checks existing IDs independently of report-link updates. Catalogue schema 2 is separate from crate semver; `declared_context` is not proof of training history. |
| Graph and decoder | Checked plans reject invalid lifetimes/shapes/bounds before execution. Incremental cache/session ownership is explicit. Single-step errors preserve the documented atomicity; chunked prefill can commit a prefix, and callers retry only the uncommitted suffix. Reset semantics, returned ownership and retained outputs are compatibility contracts. |
| Generation | Greedy selection checks the whole row for finite logits and breaks ties by lowest ID. The generated stop token is committed and returned. Context/token limits terminate explicitly. Token-ID generation does not imply chat templates, stochastic sampling or family-specific multi-EOG semantics. |
| Memory admission | Limits count documented logical/capacity payloads, not total RSS. Shared admission domains charge common retained owners once, retain identity pins, and release reservations across success/error/cancel/panic/drop. Independent domains are not a global process cap. Held execution results retain their charged memory. |
| Concurrency | Requests own their state. Pool shutdown/cancellation/error paths preserve documented ownership and reservations. Cancellation is cooperative at the documented boundaries. Worker count, closed-batch timings and batch formation do not promise fused batching, operation-level parallelism, fairness or a service SLA. |
| Placement | Affinity/NUMA observations describe verified startup state. A direct NUMA apply can leave changed policy if readback fails, as documented. Worker startup failure joins workers. Placement of future pages does not relocate already loaded weights; multi-node locality is not qualified. |
| Numeric kernels | Safe dispatch checks CPU and OS eligibility; SIMD internals remain isolated. Operation-specific error bounds, supported formats, fallback/rejection and finite-input rules govern compatibility. There is no universal bitwise cross-CPU guarantee or quantized activation equivalence to llama.cpp. |
| Tokenizers | Only the explicitly qualified original-Llama SPM and Qwen2 byte-BPE profiles are claimed. Bounded encoding/decoding and explicit special-token policy are preserved. Vocabulary data alone does not imply a compatible tokenizer; Mistral/Gemma paths are token IDs only. |
| Errors and serialization | Structured errors and documented failure conditions are APIs; diagnostic Display wording is not a protocol. Benchmark/qualification JSON has independent schemas and historical identities. Serde implementations present in public types are included in snapshots, but internal Rust layouts and benchmark JSON are not stable serving protocols. |

The interface review found no additional signature change needed before a stable
candidate. Earlier review corrected the misleading trained-context catalogue
field, and this review strengthens checkpoint-ID immutability. These are recorded
decisions, not evidence that every possible downstream application was tested.

The implementation and regression evidence behind these decisions is indexed in
[milestone acceptance](MILESTONE_ACCEPTANCE.md), [memory safety](MEMORY_SAFETY.md),
[shared admission](DECODER_POOL.md), [integration guide](INTEGRATION_GUIDE.md)
and the [support matrix](SUPPORT_MATRIX.md). Final stable freeze remains conditional
on exact release-candidate qualification and publication, as required by
[API policy](API_POLICY.md).

## Reproduce and review changes

```sh
rustup toolchain install nightly-2025-03-01 --profile minimal
rustup target add --toolchain nightly-2025-03-01 aarch64-unknown-linux-gnu
cargo +1.85.0 install cargo-public-api --version 0.44.2 --locked
python3 scripts/public_api_snapshot.py \
  --renderer "$HOME/.cargo/bin/cargo-public-api" \
  --output-directory target/new-api-review --check docs/api
```

Use a new output directory and unset sanitizer/custom Rust flags. Production
MSRV remains Rust 1.85; the nightly is only a pinned review-tool dependency.
The driver checks all workspace libraries with default features for both target
triples, retains build logs and JSON hashes, and compares the complete file set.
It omits only blanket implementations; **auto traits and derived implementations
remain**. Native execution is established by the separate hardware tests, not
these cross-target Rustdoc builds.

Any added/removed/changed API line fails the CI review gate; compatible additions
still need an intentional baseline update. Do not overwrite a baseline to hide a
breaking change. Archive the preceding release baseline, explain migration and
apply the version policy. Checkpoint IDs cannot be silently retargeted even if
the numerical tests pass. The tool does not prove semantic compatibility, inspect
function bodies/default values, evaluate every feature combination, guarantee
binary ABI, or replace review of documented side effects. Its output is tied to
the exact pinned compiler/renderer; tool upgrades require an isolated review.


## Stable freeze activation

Accepted `v1.0.0` publication at `bac79680ae7049f9cc230726d975fe25ef29f07e`
activates the reviewed Rust source API and semantic contracts. Exact-source CI
regenerated all 26 target/crate snapshots without a signature change, verified
the checkpoint identity ledger and published versioned API HTML. The release
qualification bundle and publication record retain the complete decisions and
limits. The initial snapshot manifest remains attributed to its original capture.

## Post-1.0 additive sampling and chat review

The next-minor candidate adds the `sampling` and `chat` modules. Existing API
lines are retained on both target triples; the version-1.0 baseline is archived
in `api-v1.0.0/`. No existing generation configuration, exhaustive enum, scalar
kernel, tokenizer defaults or checkpoint identity changed. This is an additive
source-interface review, not acceptance of the pending expansion milestones.

Sampling has explicit bounded vocabulary scratch, a fixed SplitMix64 stream,
temperature/top-k/top-p filtering, and transactional random-state advancement
with decoder commits. Floating-point transcendental rounding may differ across
hosts. Chat currently supplies explicit syntax profiles, checked role ordering,
byte/message/token limits and reserved-marker rejection; reference-tokenizer
qualification remains pending. Profiles make no instruction-tuning claim.

The next-minor quantized candidate adds `rci_quant::optimized`, with private
executor capability state, a non-exhaustive backend enum and typed existing
matrix references. Both target snapshots retain every previous API line.
Scalar methods and decoder defaults remain unchanged. SIMD reduction ordering
is explicitly opt-in; exceptional/overflow-risk activations retain scalar
behavior. Native model-quality qualification remains an acceptance requirement.

The explicit experimental `QuantExecutor::gemm_tiled` method is additive on both
targets. It does not replace `gemm` or change decoder defaults. Numerical order
matches untiled lane accumulation for bounded inputs; an exceptional tile may
fall back to scalar as a unit. Native tiled ARM acceptance remains pending.

The decoder adds a non-exhaustive `QuantizedExecution` enum and consuming
`with_quantized_execution` builder plus a configuration getter. New state is
private; no public fields or existing exhaustive variants change. Constructor
defaults remain scalar. The builder rejects nonempty prefixes, with normal
consuming-builder ownership semantics. Native fallback and changed SIMD
reduction rounding are documented. Both target snapshots retain all prior lines.
