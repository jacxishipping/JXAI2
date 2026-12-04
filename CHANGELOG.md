# Changelog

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
