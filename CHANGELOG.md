# Changelog

## Unreleased

- Retain and execute K-quant GGUF matrices. `rci_quant::QuantFormat` gains
  `Q2K`/`Q3K`/`Q4K`/`Q5K`/`Q6K` (GGUF types 10–14) with the pinned ggml
  super-block layouts, 256-value row alignment, finite `d`/`dmin` validation and
  one-super-block-at-a-time decode shared by decode/dot/GEMV/GEMM/embedding. The
  dense GGUF loaders accept them for two-dimensional matrices in all four
  adapters; `load_llama_f32` still rejects them. Fixtures are generated from
  pinned ggml `59b7165` and reproduce the existing Q4_0/Q8_0/BF16 fixtures
  byte-for-byte. Synthetic loader evidence only: no trained K-quant checkpoint
  is qualified. See [K_QUANTS.md](docs/K_QUANTS.md).
- **API compatibility (K-quant slice).** `rci_quant::QuantFormat` is an
  exhaustive public enum; five new variants mean downstream matches must add
  arms, so this requires a minor version and a migration note under
  [API policy](docs/API_POLICY.md). No function signature changed.
- Generalize byte-level tokenization. `rci_tokenizer::ByteBpe` now supports two
  pinned pretokenizer profiles through `Pretokenizer`: `Qwen2` (`\p{N}`) and
  `Llama3` (GPT-style `\p{N}{1,3}` number grouping). `Qwen2Bpe` and the
  `rci_tokenizer::qwen` module path are kept as aliases for source
  compatibility. `rci_runtime::tokenizer_registry` selects a profile from exact
  GGUF metadata (`tokenizer.ggml.model=gpt2` plus `pre=qwen2` or
  `pre=llama-bpe`) and rejects every other value, a missing key or a non-string
  key with a typed `TokenizerRegistryError`; `load_tokenizer` builds the
  selected profile without reading tensor payloads, and `load_llama3_bpe` is the
  fixed-profile Llama 3 entry point. The `qwen2-tokenize` example now loads
  through `load_tokenizer` instead of fixing a `pre` value, and a registry test
  pins that the auto-selected profile encodes the same IDs as the matching fixed
  loader. See [TOKENIZER_PROFILES.md](docs/TOKENIZER_PROFILES.md).
- Render chat templates. `rci_runtime::chat` parses and renders the GGUF
  `tokenizer.chat_template` string with a documented mini-Jinja subset (output
  and statement delimiters with whitespace control, `if`/`elif`/`else`/`endif`,
  `for`/`endfor` with `loop.index0`/`index`/`first`/`last`, `set`, `==`/`!=`,
  `+`, `and`/`or`/`not`, the `trim` filter, strings/ints/bools and map/list
  paths). Everything outside the subset is rejected with a typed, byte-indexed
  `ChatTemplateError` instead of a fallback, output is capped at 8 MiB, and
  `render_chat_tokens` encodes the rendered prompt through the caller's
  tokenizer. See [CHAT_AND_SAMPLING.md](docs/CHAT_AND_SAMPLING.md).
- **API compatibility (chat slice).** `rci-runtime` gains the public `chat`
  module (`ChatTemplate`, `ChatMessage`, `ChatRequest`, `ChatTemplateError`,
  `ChatPromptError`, `render_chat_tokens`, `MAX_RENDERED_BYTES`). This is additive
  surface; the new error enums are exhaustive public enums, so downstream
  exhaustive matches over them must account for every variant from the start.
- Verify complete-file identities across shard sets. `ShardIdentity`,
  `ShardSetIdentity` and `load_sharded_architecture` take caller-supplied exact
  part lengths and SHA-256 digests, reject a part-count mismatch, and verify each
  part in order before the strict loader reads anything, reporting the failing
  part index. No multi-part artifact is registered in the catalogue, so this path
  cannot label a file checkpoint-qualified. See
  [LLAMA_GGUF.md](docs/LLAMA_GGUF.md#complete-file-identity-verification).
- **API compatibility (shard identity slice).** New public types
  `ShardIdentity`/`ShardSetIdentity` and function `load_sharded_architecture` are
  additive. `RegistryError` is an exhaustive public enum, so its new variants
  (`InvalidShardIdentity`, `ShardCountMismatch`, `ShardLengthMismatch`,
  `ShardDigestMismatch`) break downstream exhaustive matches and need a minor
  version plus a migration note (add the arms).
- Load split GGUF models. `load_llama_shards`/`load_llama_f32_shards` and the
  matching Qwen2, explicit Mistral SWA and Gemma 3 entry points parse every part
  first, then validate the set as one model: `split.count` must equal the number
  of supplied parts, `split.no` must be a unique contiguous `0..count-1` set,
  metadata repeated across parts must agree, a tensor name may belong to only one
  part, `split.tensors.count` must match the merged tensor directory when
  present, and each tensor is read from the part that declares it. A corrupt
  part fails as `ShardDirectory { index, error }` before any payload read. One
  `max_weight_bytes` budget covers the aggregate, so an oversized multi-part
  model is rejected where the equivalent single file is rejected. No FP32
  expansion, no format or shape relaxation. Coverage is synthetic (no sharded
  real checkpoint is measured); see [LLAMA_GGUF.md](docs/LLAMA_GGUF.md).
- Bump the compatibility catalogue to schema 3 with an explicit `sharding` object
  per entry (`part_count`, `split_metadata_keys`, `aggregate_admission_budget`)
  and `Checkpoint::shard_count()`. All seven registered artifacts remain
  single-file entries and every schema-2 field is unchanged, so existing entries
  stay valid; `docs/compatibility.json` is regenerated from the exporter and its
  equality test now checks schema 3. See
  [COMPATIBILITY_REGISTRY.md](docs/COMPATIBILITY_REGISTRY.md).
- **API compatibility (shard slice).** New public functions
  `load_*_shards` on all four dense adapters, a new
  `rci_model::compatibility::SPLIT_METADATA_KEYS` constant and
  `Checkpoint::shard_count()` are additive. `LlamaLoadError` (also re-exported
  as the Qwen2/Mistral/Gemma 3 load errors) is an exhaustive public enum, so its
  two new variants `ShardDirectory { index, error }` and `Shard { index, reason }`
  break downstream exhaustive matches; per [API policy](docs/API_POLICY.md) this
  needs a minor version and a migration note (add the two arms). The catalogue
  schema change is a JSON schema, not a Rust semver change, and is additive.
  Pinned `docs/api` snapshots were regenerated with the repository tooling.
- Add explicit stop conditions to generation. `rci_runtime::stop::StopIds`
  validates several end-of-generation token IDs against the decoder vocabulary
  and attaches to either generator with `with_stop_ids`; a matching token is
  committed exactly like the existing single `stop_token` and reported as
  `StopReason::StopId(id)`. `rci_runtime::stop::TextStopMatcher` matches literal
  stop strings over incrementally decoded text, holds back only the longest
  suffix that could still begin a stop string, prefers the earliest then longest
  match, and reports the matched sequence index with the text to emit. Covered by
  11 integration tests; see [chat and sampling](docs/CHAT_AND_SAMPLING.md).
- **API compatibility (stop slice).** `StopReason` is an exhaustive public enum,
  so the new `StopId(u32)` variant is additive surface that breaks downstream
  exhaustive matches; `rci-runtime` also gains the public `stop` module
  (`StopIds`, `TextStopMatcher`, `StopEvent`, `StopError`). This is the same
  class of change as `QuantFormat::F16` and needs a minor version and a
  migration note (add the `StopId` arm and account for the new module path).
  The pinned `docs/api` snapshots were regenerated with the repository tooling
  after the change.
- Add retained F16 (GGUF type 1) matrix support to `rci-quant`, the shared dense
  loader and all four strict adapters. F16 is a direct two-byte half-precision
  read widened exactly to FP32; it uses FP32 activations and F32 normalization
  vectors, and `load_llama_f32` keeps rejecting it. Nonfinite F16 weights and
  truncated payloads fail before use. Coverage is synthetic end to end only: no
  trained F16 checkpoint has been measured. K-quants and sharded GGUF remain open.
- **API compatibility (F16 slice).** `QuantFormat` is an exhaustive public enum,
  so the new `F16` variant is additive surface that nevertheless breaks
  downstream exhaustive `match` expressions; `rci_quant::f16_to_f32` is a new
  public function. This is the same class of change as the earlier
  `QuantFormat::BF16` addition. Per [API policy](docs/API_POLICY.md) it is not a
  harmless addition: it needs a minor version and a migration note (add the
  variant arm where the enum is matched exhaustively). The pinned `docs/api`
  snapshots were regenerated with the repository's pinned review tooling
  (`nightly-2025-03-01` Rustdoc JSON and `cargo-public-api 0.44.2`), so the
  recorded `rci-quant` and `rci-runtime` interfaces match the current source.
  Nothing else in M10 changed.

## 1.0.0 — 2026-12-04

The first stable source SDK is accepted and published at tag `v1.0.0`, commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`. The original M0–M9 scope is accepted
with the documented support/measurement limits. See the immutable release
qualification bundle and [publication evidence](docs/qualification/v1.0.0-release.json).

- Checked tensor ownership/views, bounded GGUF parsing, memory planning and graph
  execution; scalar reference kernels and guarded x86 AVX2/ARM NEON FP32 dispatch.
- Strict Llama, Qwen2, explicit Mistral SWA and Gemma 3 text adapters, with retained
  F32/Q4_0/Q8_0/BF16 matrices and seven identity-pinned trained artifacts.
- Incremental KV caching, chunked prefill, online attention, deterministic greedy
  generation, qualified Llama SPM/Qwen2 byte-BPE and token-ID model interfaces.
- Concurrent request ownership/cancellation, bounded payload admission with shared
  owner accounting, block-backed KV, worker affinity and optional NUMA policy.
- Reproducible native correctness, numerical/quality, comparison, parser fuzz,
  sanitizer/Miri/race, advisory and same-host performance evidence and CI.
- Apache-2.0 source distribution, compiled SDK guide, public API review/snapshots,
  support/versioning policy and verified deterministic source packaging.

This is a Rust source API, with Rust 1.85.0 and the explicitly recorded Linux
targets/configurations. There is no C ABI or independently published crates.io
package. See [support and limitations](docs/SUPPORT_MATRIX.md) and the
[versioned support contract](docs/SUPPORT_POLICY.md).

### Migration from the provisional workspace

All thirteen crates advance together from provisional 0.1.0 to 1.0.0. The
candidate API review makes no last-minute signature changes; dependencies should
pin the complete source workspace/commit. Catalogue schema 2 renamed
`dimensions.trained_context` to `dimensions.declared_context` before this release:
the GGUF header's context declaration is not evidence of actual training history.
Consumers must check catalogue schema versions. Checkpoint IDs are immutable
identities; new conversions/policies require new IDs and qualification.

Historic slice notes and reports retain their measured versions/hashes. They do
not imply intermediate stable SDK releases or a repeat of every measurement at
the final commit. The final release acceptance bundle must state exact gates,
unchanged-path evidence reuse and every inconclusive/unsupported check.
