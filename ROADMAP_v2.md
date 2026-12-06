# Product Roadmap v2 — Rust CPU Inference Engine

**Planning baseline:** v1.0.0 (tag `v1.0.0`, commit `bac79680ae7049f9cc230726d975fe25ef29f07e`)
**Status:** Proposed; not yet accepted
**Current progress (2026-12-05):** the M12 sampling layer is implemented in
`rci-runtime::sampling` with `SamplingGenerator`, tests and
[docs/SAMPLING.md](docs/SAMPLING.md), and M12 stop handling (several EOG/stop
IDs plus tokenizer-agnostic stop strings with stop-reason reporting) is
implemented in `rci-runtime::stop` and both generators, documented in
[docs/CHAT_AND_SAMPLING.md](docs/CHAT_AND_SAMPLING.md). F16 matrix storage and
loading is implemented in `rci-quant` and the shared dense loader. Multi-part
GGUF loading with cross-file validation and one aggregate admission budget is
implemented for all four dense adapters, and the compatibility catalogue is
bumped to schema 3 with an explicit sharding description; both are recorded in
[docs/LLAMA_GGUF.md](docs/LLAMA_GGUF.md) and
[docs/COMPATIBILITY_REGISTRY.md](docs/COMPATIBILITY_REGISTRY.md). K-quants remain
blocked on pinned ggml reference fixtures (this milestone's own named risk).
Shard sets can be verified against caller-supplied complete-file identities
(`registry::load_sharded_architecture`) before loading; no multi-part artifact is
registered in the catalogue, so the remaining M10 evidence item is a real split
checkpoint, which needs an external artifact. M12 chat-template execution is
implemented as a bounded mini-Jinja subset in `rci_runtime::chat`, with
`render_chat_tokens` encoding the rendered prompt through a real tokenizer and
typed rejection of every constructed outside the subset
([CHAT_AND_SAMPLING.md](docs/CHAT_AND_SAMPLING.md)). M12 tokenizer
generalization, a per-family pinned conversation corpus, and every other item
below remain open. Exit criteria that need external pinned fixtures, trained
checkpoints, ARM64/x86-64 native hosts or an independent auditor are blocked on
those resources rather than implemented.
**Scheduling model:** Milestone-based; estimates are indicative and depend on model/hardware availability
**Scope:** Post-1.0 capability, performance and distribution. The v1.x support contract in
[SUPPORT_POLICY.md](docs/SUPPORT_POLICY.md) remains in force until a v2 tag is accepted.

---

## Why v2 exists

v1.0 qualified four decoder profiles against seven exact tiny checkpoints, with
scalar Q4_0/Q8_0/BF16 arithmetic and FP32 activations. The documented limits in
[SUPPORT_MATRIX.md](docs/SUPPORT_MATRIX.md) and
[SUPPORT_POLICY.md](docs/SUPPORT_POLICY.md) identify three gaps that block
production use, in this order:

1. **Format coverage.** K-quants and F16 are rejected, so most published GGUF
   files cannot be loaded at all.
2. **Quantized throughput.** Compressed execute paths are scalar; prefill on
   quantized models is far behind llama.cpp, and there is no intra-operator
   parallelism.
3. **Text interface.** Only two tokenizers are qualified, chat templates are
   inert metadata, and greedy is the only sampling policy.

Distribution (C ABI, CLI, embeddings, serving) and second-order qualification
(multi-node NUMA, independent unsafe audit, broader per-CPU tuning) follow once
those three are closed.

## Roadmap overview

| Release | Focus | Exit result |
|---|---|---|
| v2.1.0 | Format breadth | K-quant, F16 and sharded GGUF load and execute with scalar references |
| v2.2.0 | Quantized SIMD and intra-op threading | AVX2/NEON quantized kernels with guarded dispatch and measured prefill gains |
| v2.3.0 | Text, chat and sampling | Qualified tokenizers per family, executable chat templates, full sampling policy set |
| v2.4.0 | Real models and serving | 7–8B checkpoints qualified; fused batching, KV recycling, prefix reuse |
| v2.5.0 | Distribution | C ABI, CLI binaries, embeddings path, packaging decision |
| v2.6.0 | Hardening and scale | Independent audit, multi-node NUMA, portable targets, autotuning |

Ordering is deliberate: each release removes a blocker that would otherwise make
the next one's measurements or qualification meaningless. SIMD quantized kernels
are worthless on formats that cannot load; a chat layer is not qualified without
models large enough to produce useful text.

---

## M10 — v2.1.0 Format breadth

**Indicative duration:** 6–10 weeks
**Depends on:** v1.0.0

### Work

- Define K-quant super-block descriptors (`Q2_K` through `Q6_K`) and F16
  element storage, including per-block scales/mins and sub-block layouts, in
  `rci-quant` (`QuantFormat`, `QuantMatrix`, `OwnedQuantMatrix`).
  **Storage and scalar decode are done**: `Q2K`–`Q6K` (GGUF ids 10–14) follow
  the pinned ggml layouts, bit-exact fixtures and loader execution are covered,
  and [K_QUANTS.md](docs/K_QUANTS.md) records them. A pinned real K-quant
  checkpoint per format family remains open.
- Extend the GGUF type table and validation in `rci-gguf` (`parser.rs`) without
  silently accepting unknown type IDs; keep fail-closed behavior for IQ variants
  and other unsupported encodings.
- Add scalar reference decode, dot, GEMV and GEMM for every new format in
  `rci-kernels::scalar`, validated against pinned ggml C dequantizers, following
  the existing Q4_0/Q8_0 fixture pattern.
  **Done for the retained weight path**: `QuantMatrix` decodes one super-block
  into a 256-value stack buffer and performs dot/GEMV/GEMM/embedding with FP32
  activations ([K_QUANTS.md](docs/K_QUANTS.md)).
- Wire the new formats through the four strict loaders in `rci-runtime`
  (`llama.rs`, `qwen2.rs`, `mistral.rs`, `gemma3.rs`) and the dense storage
  preflight, preserving the no-full-model-FP32-expansion rule.
- Support split/sharded GGUF files (multi-part `-00001-of-0000N`) with
  cross-file tensor validation and a single admission budget.
- Extend the compatibility catalogue schema in `rci-model` (`compatibility.rs`,
  `docs/compatibility.json`), including a schema-version bump and migration note
  in `docs/COMPATIBILITY_REGISTRY.md`.

### Exit criteria

- Every new format has bit-exact decoder fixtures from a pinned ggml build, and
  compressed-versus-expanded scalar compute parity tests.
- All four adapters execute synthetic K-quant/F16 graphs, and malformed/unsupported
  variants fail before any output write.
- Sharded files load with complete-file hash verification across parts.
- A pinned real checkpoint per format family reproduces greedy continuations
  against an expanded-weight FP32 reference within the established 2e-5
  probability bound; native arithmetic differences are labelled, not hidden.
- Native x86-64 and ARM64 CI pass; catalogue export equality test passes.
- New document `docs/K_QUANTS.md` records layouts, provenance, limits and budget
  accounting.

### Explicitly not done

No optimized compressed kernels in this milestone (that is M11). No quality
claim beyond the pinned checkpoints. No IQ-quant support.

---

## M11 — v2.2.0 Quantized SIMD and intra-op threading

**Indicative duration:** 8–12 weeks
**Depends on:** M10

### Work

- Add AVX2 and NEON quantized dot/GEMV and packed GEMM for the M10 formats in
  `rci-kernels::simd` (`x86_64.rs`, `aarch64.rs`, `mod.rs`), with the existing
  guarded runtime dispatch in `registry.rs`: feature/OS usability checks, scalar
  fallback, explicit selection reports.
- Evaluate optional AVX-512 and SVE variants behind the same eligibility rules;
  do not promise them until native evidence exists.
- Introduce a per-request **intra-op thread budget** shared with the request pool
  in `rci-scheduler` and `rci-runtime` (`pool.rs`, `config.rs`) so GEMM
  parallelism and request concurrency cannot oversubscribe the host.
- Add shape- and CPU-aware kernel selection thresholds, replacing the current
  shape-only packed-GEMM gate; cache decisions per CPU identity, feature set and
  kernel version.
- Extend `rci-bench` with quantized GEMM/GEMV workloads, prefill workloads and
  thread-scaling reports; record dispatch evidence in every report.
- Extend hardware discovery in `rci-hardware` where new feature bits are needed.

### Exit criteria

- Every optimized quantized kernel matches its scalar reference across offset,
  guard, tail and IEEE-value sweeps, including natively on ARM64 CI.
- Baseline-only execution still dispatches scalar and produces correct results
  (extend the existing no-AVX KVM check to quantized paths).
- A pinned 7–8B Q4_K_M prefill workload demonstrates a measured improvement over
  the v2.1.0 scalar path on named x86-64 and ARM64 hosts, reported separately
  from generation.
- Thread-budget tests show no oversubscription and deterministic results across
  1/2/4-thread and 1/2/4-request combinations.
- llama.cpp comparison follows [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)
  with pinned revisions, equal inputs and explicit timing-scope differences.
- New document `docs/QUANTIZED_SIMD.md` records per-kernel evidence and limits.

### Explicitly not done

No claim of parity with llama.cpp; results stay workload-specific. No GPU path.

---

## M12 — v2.3.0 Text, chat and sampling

**Indicative duration:** 8–12 weeks
**Depends on:** M10 (for model coverage); independent of M11

### Work

- Generalize tokenization behind the existing `Tokenizer` trait in
  `rci-tokenizer`: add Llama 3 / GPT-style byte BPE, additional SentencePiece
  modes (normalizer maps, byte fallback variants), and a tokenizer registry
  selected by strict GGUF metadata, never by filename.
  **Byte BPE is done**: `ByteBpe` with `Qwen2` and `Llama3` pretokenizer profiles,
  plus `rci_runtime::tokenizer_registry` selecting by exact
  `tokenizer.ggml.model`/`pre` values with typed rejection and no fallback
  ([TOKENIZER_PROFILES.md](docs/TOKENIZER_PROFILES.md)). Additional
  SentencePiece modes and a pinned per-family differential corpus remain open.
- Qualify per-family text profiles (Llama, Qwen2, Mistral, Gemma 3), including
  complete vocabulary fixtures, ID/byte differential corpora and trained
  text-generation comparisons.
- Implement bounded chat-template execution: parse the template stored in GGUF
  metadata (a documented mini-Jinja subset with explicit rejection of unsupported
  constructs), render messages/tools/system prompts, and return the exact token
  stream. Keep templates inert data, never executable code.
  **Done for messages/system prompts/`add_generation_prompt`** in
  `rci_runtime::chat`: `ChatTemplate::parse`/`render` plus `render_chat_tokens`
  through the caller's tokenizer, with every construct outside the subset
  rejected by a typed, byte-indexed error. Tools are not rendered and fail
  explicitly, as does any other unsupported construct; the subset is specified
  in [CHAT_AND_SAMPLING.md](docs/CHAT_AND_SAMPLING.md). Pinned per-family
  conversation corpora remain open.
- Add generation stop handling in `rci-runtime` (`generation.rs`): multiple
  EOG/stop IDs, string stops, and stop-reason reporting that preserves prior
  progress.
- Implement a full sampling policy set in `rci-runtime` beyond greedy argmax:
  temperature, top-k, top-p/min-p, typical sampling, repetition/frequency/presence
  penalties, logit bias and seeded reproducible RNG. Validate that
  `temperature = 0` is exactly greedy and that seeds reproduce bit-identically.
- Expose tokenizer/chat/sampling configuration through the public API in
  `rci-core` and the runtime session/config types, following
  [API_POLICY.md](docs/API_POLICY.md) minor-version rules.

### Exit criteria

- Every qualified family round-trips text with byte-exact decode and reproduces
  pinned reference tokenizations.
- Chat rendering matches pinned reference output for a corpus of conversations
  (system/user/assistant turns, multi-turn, tools where supported); unsupported
  template constructs fail with actionable errors.
- Sampling distributions match an independent reference implementation over
  fixed seeds, including extreme temperature and fully masked/filtered cases.
- Stop-ID and stop-string semantics are covered by prefix/partial-match tests.
- Existing token-ID and text paths remain source-compatible.
- New documents `docs/TOKENIZER_PROFILES.md` and `docs/CHAT_AND_SAMPLING.md`.

### Explicitly not done

No server-side conversation state or multi-user chat orchestration. No tokenizer
training. No claim that every GGUF template is supported.

---

## M13 — v2.4.0 Real models and serving

**Indicative duration:** 10–16 weeks
**Depends on:** M10, M11, M12

### Work

- Qualify representative 7–8B checkpoints (one per family where feasible) at
  Q4_K_M and Q8_0 on both architectures: full-vocabulary comparisons, memory
  ceilings and prefill/generation reports.
- Replace payload-only admission with an RSS-aware ceiling: keep the existing
  scoped payload accounting, add measured resident-set observation and a
  documented safety margin in `rci-memory` and `rci-runtime` (`memory_plan.rs`,
  `decoder/`).
- Implement fused multi-sequence execution for compatible batches in
  `rci-attention` and `rci-runtime` (`batching.rs`, decoder paths), building on
  the existing length-bucket scheduler.
- Add KV eviction/recycling policy and cross-request prefix caching on top of the
  existing shared block KV pool (`rci-attention`, `BLOCK_KV`/`BLOCK_DECODER`
  paths), with exact ownership and cancellation guarantees.
- Add a resident sequence scheduler that keeps long-lived decoders admitted
  across steps instead of per-request submission.
- Measure steady-state throughput, queueing delay and tail latency under
  concurrent load; retain raw samples and inconclusive results explicitly.

### Exit criteria

- Each qualified 7–8B artifact produces identical greedy continuations against a
  pinned reference on both native architectures.
- Peak resident memory stays under the declared ceiling on the smallest tested
  host, with controlled admission errors instead of OOM kills.
- Fused batching beats per-request serial execution on a named multi-request
  workload, with correctness parity for every sequence.
- Prefix reuse produces identical logits and measurably reduces prefill work on
  repeated prefixes.
- Cancellation, reset and failure paths preserve KV ownership in the new
  scheduler and eviction paths.
- Native CI, sanitizer, race and fuzz gates rerun over the changed paths.

### Explicitly not done

No distributed inference. No serving SLA. Multi-node NUMA stays conditional
until hardware is available (M15).

---

## M14 — v2.5.0 Distribution

**Indicative duration:** 6–10 weeks
**Depends on:** M13 (stable decode/serving API)

### Work

- Add a new workspace crate `rci-ffi`: C ABI (cdylib/staticlib), generated
  header, opaque engine/session handles, explicit ownership and error mapping,
  and an ABI-version handshake. No panics across the boundary.
- Add a new workspace crate `rci-cli` with real binaries: `inspect`, `tokenize`,
  `generate`, `bench` and `serve`, replacing reliance on `examples/`.
- Add an embeddings/pooling path (mean, last-token, normalized) to
  `rci-runtime`, reusing the existing decoder without generation.
- Evaluated optional minimal OpenAI-compatible HTTP server crate; only if it can
  be kept out of the core dependency graph and documented as a convenience layer.
- Decide and document crates.io publication (currently `publish = false`), with
  per-crate dependency/version policy and release automation.
- Extend the integration guide and API HTML publication for the new surfaces.

### Exit criteria

- C ABI passes a non-Rust host smoke suite (compile, load, generate, cancel,
  free) under ASan/valgrind, with no leaked handles.
- CLI binaries run the documented flows end-to-end against a qualified model.
- Embeddings match an independent reference implementation within the stated
  tolerance.
- Every new crate appears in the workspace, CI matrix, API snapshot and support
  matrix; no core crate gains a mandatory heavy dependency.
- Versioned docs and release artifacts list the new surfaces and their limits.

### Explicitly not done

No stable foreign ABI guarantee beyond the declared ABI version. No mandatory
HTTP server in the SDK.

---

## M15 — v2.6.0 Hardening and scale

**Indicative duration:** 6–10 weeks
**Depends on:** M10–M14

### Work

- Independent unsafe-code audit of all production `unsafe` blocks (the v1.0
  review was author-performed), including dependency implementation review.
- Multi-node NUMA qualification when multi-node hardware is available: storage
  locality, worker/memory policy interaction and first-touch behavior; otherwise
  record the gate as blocked, not passed.
- Optional AVX-512/SVE/AMX evaluation and bounded autotuning keyed by CPU
  identity, kernel version and workload shape, with cached decisions.
- Portable targets evaluation (Windows x86-64, macOS aarch64) if demand exists;
  document what actually builds and runs.
- Broaden quality and stress qualification: larger held-out corpora, long-context
  behavior, adversarial inputs and sustained-load soak tests.

### Exit criteria

- Independent audit finds no unresolved critical memory-safety defect; findings
  and dispositions are published.
- Multi-node evidence exists or the gate is explicitly recorded as unverified.
- Autotuning is bounded, optional, cached and never changes numerical results.
- Any new platform has native build/test/qualification evidence before it appears
  in the support matrix.

---

## Crate mapping

| Milestone | Primary crates | Modules/files touched |
|---|---|---|
| M10 K-quants/F16 | `rci-quant`, `rci-gguf`, `rci-kernels`, `rci-runtime`, `rci-model` | `quant/lib.rs`, `gguf/parser.rs`, `kernels/scalar.rs`, `runtime/{llama,qwen2,mistral,gemma3}.rs`, `model/compatibility.rs` |
| M11 quantized SIMD | `rci-kernels`, `rci-scheduler`, `rci-runtime`, `rci-bench`, `rci-hardware` | `kernels/simd/{x86_64,aarch64,mod}.rs`, `kernels/registry.rs`, `runtime/{pool,config}.rs`, `bench` workloads |
| M12 text/chat/sampling | `rci-tokenizer`, `rci-runtime`, `rci-model`, `rci-core` | `tokenizer/lib.rs` + new profile modules, `runtime/generation.rs` + new chat module, `model` adapter config, `core` config types |
| M13 real models/serving | `rci-runtime`, `rci-attention`, `rci-memory`, `rci-scheduler`, `rci-model` | `runtime/{batching,pool,memory_plan,decoder}`, `attention` KV paths, `memory` admission, catalogue |
| M14 distribution | new `rci-ffi`, new `rci-cli`, `rci-runtime`, `rci-core` | FFI boundary, CLI commands, embeddings path, docs/API snapshots |
| M15 hardening | all crates | unsafe boundaries, NUMA/memory policy, autotuning, platform targets |

## Dependency graph

```
M10 ──► M11 ──┐
  │           ├──► M13 ──► M14 ──► M15
  └──► M12 ───┘
```

M12 (text/chat/sampling) depends on M10 only for model coverage; it can run in
parallel with M11. M14 must not precede M13 because the C ABI and CLI should
freeze against a serving-stable API.

## Cross-cutting rules

These carry over unchanged from the v1 project rules and remain gates on every
milestone:

1. Never claim a format, kernel or instruction set was used unless runtime
   dispatch and reports confirm it.
2. Keep a scalar reference for every optimized operation; optimized paths are
   validated against it.
3. Reject unsupported GGUF types and architectures explicitly; never guess a
   block layout or infer a family from a filename.
4. Report prefill and generation separately, against pinned llama.cpp revisions.
5. Treat model files as untrusted input; validate offsets, lengths and arithmetic.
6. No milestone is accepted from merged code alone: it needs a demo, tests, a
   report and a known-limitations list.
7. Compatible API additions ship as minor versions; incompatible changes require
   a major version and a documented migration note.
8. External model, dataset and reference-tool licenses remain separate from SDK
   distribution.

## Non-goals for v2

- GPU or accelerator execution.
- Distributed or multi-host inference.
- Training, fine-tuning or tokenizer training.
- A guaranteed serving SLA or universal superiority over llama.cpp.
- Automatic model downloads.
- Every GGUF quantization type or every architecture family.

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| K-quant reference fixtures lack a stable upstream dequantizer | Correctness evidence weakens | Pin ggml revision and commit generated fixtures with provenance, as Q4_0/Q8_0 already do |
| 7–8B model qualification exceeds CI host memory | M13 gate slips | Use quantized artifacts, streamed verification and memory-bounded test profiles; record exact host limits |
| Chat-template subset diverges from expected family behavior | M12 usability claim overstated | Qualify per family with pinned conversation corpora; reject unsupported constructs explicitly |
| Intra-op threading and request pools interact badly | Oversubscription, tail latency | Single shared thread budget; deterministic thread-count test matrix before tuning |
| C ABI forces premature API freeze | Rework after v2.5 | Build the ABI on the M13-stable surface; version the handshake and keep the Rust API authoritative |
| Multi-node hardware unavailable | M15 NUMA gate blocked | Record the gate as unverified; never infer locality from single-node evidence |

## Release governance

Every milestone ends with: a native x86-64/ARM64 CI run on the exact commit, a
qualification report with pinned artifacts and raw samples, an updated
[SUPPORT_MATRIX.md](docs/SUPPORT_MATRIX.md) and support policy, and a migration
note for any public API addition or change. Performance claims require a named
host, a named workload and a before/after comparison; inconclusive results are
retained rather than discarded.
