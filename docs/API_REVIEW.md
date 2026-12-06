# Public Rust API review for the stable candidate

Review date: 2026-12-04. This is an author review of the implemented source API,
not an independent audit or release acceptance. The reviewed interface is
captured in [26 target/crate snapshots](api/manifest.json), generated with
`nightly-2025-03-01` Rustdoc JSON and `cargo-public-api 0.44.2`. Each target had
4,171 rendered lines at this review; post-1.0 additions are recorded below. Both
target interfaces are currently identical. The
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

## Post-1.0 additive surfaces (2026-12-05)

Seven additions landed after the 1.0 freeze review: the seeded sampling API
(`rci_runtime::sampling`, `SamplingGenerator`), retained F16 matrices
(`QuantFormat::F16`, `rci_quant::f16_to_f32`), explicit stop conditions
(`rci_runtime::stop::{StopIds, TextStopMatcher, StopEvent, StopError}`,
`with_stop_ids` on both generators), multi-part GGUF loading (`load_*_shards` on
all four dense adapters), shard-set identity verification
(`registry::{ShardIdentity, ShardSetIdentity, load_sharded_architecture}`) and
bounded chat-template rendering (`rci_runtime::chat::{ChatTemplate, ChatMessage,
ChatRequest, render_chat_tokens, MAX_RENDERED_BYTES}`) and generalized byte-BPE
profiles with metadata selection (`rci_tokenizer::{ByteBpe, Pretokenizer}`,
`rci_runtime::tokenizer_registry::{TokenizerFamily, load_tokenizer,
select_family, TokenizerRegistryError}`). All are additive surface: the type
`rci_tokenizer::Qwen2Bpe`, the `rci_tokenizer::qwen` module path and every
previous item name still resolve to the same items. `ChatTemplateError` and `ChatPromptError` are new exhaustive enums, not
new variants of an existing one, so nothing that compiled before must change.
Four existing exhaustive public enums gained variants:
`QuantFormat::F16`, `StopReason::StopId(u32)`,
`LlamaLoadError::{Shard, ShardDirectory}` (also re-exported as the
Qwen2/Mistral/Gemma 3 load errors) and `RegistryError::{InvalidShardIdentity,
ShardCountMismatch, ShardLengthMismatch, ShardDigestMismatch}`. Those are **not**
harmless additions: per [API policy](API_POLICY.md) each requires a minor version
and a migration note (downstream exhaustive matches add the arm). They are the
same class of change as the earlier `QuantFormat::BF16` addition. The shard work
also adds `rci_model::compatibility::SPLIT_METADATA_KEYS` and
`Checkpoint::shard_count()`, and bumps the JSON catalogue to schema 3, which is a
separate external-asset schema, not a Rust semver change.

The pinned snapshots were regenerated with the same tooling on 2026-12-05:
`docs/api/{x86_64,aarch64}-unknown-linux-gnu/*.txt` rendered 4,832 lines per
target at that point. The chat slice took them from 4,457 to 4,589 (+132,
`rci-runtime` only); the tokenizer-profile slice took them to 4,832 (+243),
changing `rci-tokenizer.txt` (the `byte_bpe` module, `ByteBpe`,
`Pretokenizer` and the retained `qwen` compatibility path) and
`rci-runtime.txt` (`tokenizer_registry`, `load_llama3_bpe`, `build_byte_bpe`).
Checkpoint identities are unchanged.
`manifest.json` records the regenerated hashes and source fingerprint.

The K-quant slice took the pinned snapshots from 4,832 to 4,842 lines per target
(+10: five `rci-quant.txt` and five `rci-gguf.txt` variant lines);
`manifest.json` records the regenerated hashes and source fingerprint. It adds
five variants to the exhausted public enum
`rci_quant::QuantFormat` (`Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K`) and five new
`rci_gguf::TensorType` variants (`Q2K`–`Q6K`, also an exhaustive public enum).
Both are **not** harmless additions: per [API policy](API_POLICY.md) each needs a
minor version and a migration note because downstream exhaustive matches gain an
arm. No function signature, item name or module path changed. The
`qwen2-tokenize` example moving to `load_tokenizer` changes no library item:
examples are not part of the pinned public-API surface, and the snapshots and
checkpoint identities are byte-identical after that change.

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
