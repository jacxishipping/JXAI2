# Executable architecture and exact checkpoint registry

The registry connects `rci-model` adapter identities to the existing strict
`rci-runtime` loaders. It has two distinct entry points:

- `load_architecture(reader, ArchitectureId, &RegistryLoadOptions)` executes an
  explicitly requested adapter on a potentially unlisted GGUF. The strict loader
  still validates every supported metadata field, tensor name/shape/type and
  retained-weight budget. Recognizing an architecture does not qualify a file.
- `load_checkpoint(reader, checkpoint_id, &LlamaLoadOptions)` accepts only a
  built-in exact artifact ID, verifies complete-file length and SHA-256, dispatches
  its recorded policy, and checks loaded dimensions/context, BOS/EOS and attention
  policy against the catalogue. The returned `LoadedCheckpoint` contains the
  canonical immutable catalogue record and loaded model.
  Its fields are private: read-only `checkpoint()` / `model()` accessors preserve
  the verified pairing; `into_parts()` explicitly transfers ordinary caller-owned
  state out of the wrapper. Callers cannot construct or mutate a verified wrapper.

Neither path downloads/converts files or guesses compatibility from filenames.
The original per-architecture loader functions remain available. The catalogue
is not a stable release or general family support guarantee. See
[the support matrix](SUPPORT_MATRIX.md) for the difference between implemented
profiles, measured checkpoints, tokenizer evidence and hardware qualification.

## Adapter identities and explicit policies

`rci_model::compatibility::ArchitectureId` has these variants:

| ID | GGUF `general.architecture` | Strict runtime implementation |
|---|---|---|
| `llama` | `llama` | Conventional dense Llama, full causal |
| `qwen2` | `qwen2` | Dense Qwen2 with required Q/K/V biases |
| `mistral_swa` | `llama` | Explicit dense legacy Mistral SWA |
| `gemma3` | `gemma3` | Gemma 3 text with hybrid attention and extra norms |

`ArchitectureRegistry::resolve` accepts exact lowercase IDs. Unsupported names,
case variants and unimplemented families reject. The legacy Mistral profile is
intentionally separate from Llama despite sharing its GGUF namespace.

`RegistryLoadOptions` borrows no hidden defaults: its `dense` member contains the
existing parser/weight/context limits, and `mistral_sliding_window` must be a
positive explicit value for `mistral_swa`. Missing/zero windows and a Mistral
window supplied to any other profile reject before any reader operation. The
window is never guessed from a file name or parameter count. All other
architecture-specific validation continues in the original strict loaders.

`ArchitectureRegistry::require_execution_support(metadata)` now checks that an
adapter is registered and baseline head geometry is representable: full-head
rotary width must be even; conventional profiles require equal residual/query
widths; the known Gemma 3 27B attention-scale variant rejects. This is an
**availability/geometry check only**. Abstract metadata still owns no weights and
cannot validate tensor mappings, tokenizer behavior, quantization or complete
rotary/window policy. Runtime loading is required for actual execution.

`ModelMetadata::new` preserves conventional embedding/head divisibility.
`new_with_head_dimension` accepts an explicit independent head width, including
Gemma's 640-wide residual versus four 256-wide query heads. Private validated
state exposes `head_dimension`, `query_embedding_length` and
`kv_embedding_length`; query/KV products and a per-layer cache product are checked
for overflow. Metadata does not estimate complete model/cache/RSS usage.

## Exact built-in artifacts

| Catalogue ID | Matrix storage | File bytes | Recorded attention |
|---|---|---:|---|
| `stories260k-f32` | F32 | 1,185,376 | Full causal |
| `stories260k-q4_0-f32down` | Q4_0 + F32 FFN down | 370,720 | Full causal |
| `stories260k-q8_0-f32down` | Q8_0 + F32 FFN down | 489,248 | Full causal |
| `stories260k-bf16` | BF16 | 601,248 | Full causal |
| `qwen2.5-0.5b-instruct-q8_0` | Q8_0 | 675,710,816 | Full causal |
| `tinymistral-248m-q8_0` | Q8_0 | 265,261,344 | Window 32, every layer |
| `gemma3-270m-q8_0` | Q8_0 | 291,543,744 | Window 512, every sixth layer full |

The source-controlled [machine-readable catalogue](compatibility.json) includes
all SHA-256 values, repository revisions, derived-artifact descriptions, declared
dimensions, special IDs, storage types, policy provenance, measured retained
payload, smoke prompt/expected first ID and links/JSON pointers to the actual
qualification evidence. `Checkpoint` fields are private; entries are immutable
and returned from a canonical static table. External callers cannot construct a
different artifact and label it a built-in qualified checkpoint.

### Catalogue schema 2: context provenance

`dimensions.declared_context` is the GGUF metadata ceiling checked by loading,
not independent evidence of the checkpoint's actual training sequence length.
Schema 1 called this field `trained_context`, which overstated its provenance.
For example, stories260K declares 2048 in GGUF, while its author's pinned
training recipe specifies 512; the existing qualification runs use at most 256.
The [quality provenance record](qualification/heldout-corpus.json) pins that
recipe. The loader's numeric ceiling, artifact identities, tensor mappings,
attention policies and inference arithmetic have not changed.

Before API stability, catalogue consumers should require `schema_version >= 2`
and replace reads of `dimensions.trained_context` with
`dimensions.declared_context`. Do not reinterpret that value as training-history
proof. Historical reports retain the catalogue SHA/schema captured when they ran;
their input hashes must be checked against that recorded Git snapshot, not a
later edited catalogue. The export regression checks schema 2, the declared
value and absence of the old misleading key.

### Catalogue schema 3: sharding

Schema 3 adds a `sharding` object to every checkpoint entry:

```json
"sharding": {
  "part_count": 1,
  "split_metadata_keys": ["split.no", "split.count", "split.tensors.count"],
  "aggregate_admission_budget": true
}
```

`part_count` is the number of GGUF parts the identity covers;
`Checkpoint::shard_count()` exposes the same value in Rust and every registered
artifact is still a single complete file (`1`). The key list documents which
split metadata the multi-part loader understands, and
`aggregate_admission_budget` records that a multi-part load charges one
`max_weight_bytes` budget for the whole set. `rci_model::compatibility::
SPLIT_METADATA_KEYS` is the canonical Rust list. Exact full-file identity,
SHA-256 values, dimensions, policies and evidence pointers are unchanged from
schema 2; the new fields describe loading, not new artifacts.

Consumers that require `schema_version == 2` must accept `3`; entries remain
valid because schema 3 only adds fields. Do not infer that a listed identity is
sharded: `part_count` is the authority. A multi-part artifact would need its own
catalogue identity and complete per-part identity record before it could be
listed here, and none is registered yet.

The catalogue is unchanged by K-quant support: the loaders now accept Q2_K–Q6_K
matrices ([K_QUANTS.md](K_QUANTS.md)), but no registered artifact uses them and
no schema field changed.

The Q4_0/Q8_0 stories files retain F32 FFN-down matrices because their input width
172 is not a complete 32-element block width. BF16 is a separate retained format.
The original/derived model descriptions point to their actual reference reports;
these rows do not imply all quantizations of all seven files are supported.

TinyMistral's old converted GGUF omits its critical window. Exact identity lookup
selects the catalogue's explicit 32-position policy, sourced from the pinned
original model configuration in its report. This is a reviewed artifact-to-policy
mapping, not silent inference from a legacy `llama` namespace. For an unlisted
Mistral file, callers must still supply an authoritative window themselves.

Tokenizer labels in the catalogue identify separately qualified original Llama
SPM and Qwen2 BPE profiles, with separate tokenizer evidence reports. Registry
loading does not construct a tokenizer, execute chat templates or infer additional
EOG/stop IDs. Byte-BPE construction is available separately through
`rci_runtime::tokenizer_registry`, which selects the Qwen2 or Llama 3 profile
from exact `tokenizer.ggml.model`/`tokenizer.ggml.pre` values and rejects
everything else ([TOKENIZER_PROFILES.md](TOKENIZER_PROFILES.md)). Chat templates are never executed by the registry: the runtime's
`chat` module renders a template only when the caller supplies the template
string and messages, using the bounded subset documented in
[CHAT_AND_SAMPLING.md](CHAT_AND_SAMPLING.md), and rejects anything outside it. Mistral and Gemma rows currently expose raw token IDs only. Loading
weights successfully does not widen those text-interface claims.

## Identity, resource limits and ownership

Exact loading checks file length with `SeekFrom::End(0)` before reading content.
It hashes exactly the known file length with a fixed **8192-byte stack buffer**,
checks length again, compares the complete SHA-256 and rewinds to offset zero
before strict parsing. It does not hash an unbounded growing stream. Unknown IDs,
wrong lengths/digests and I/O errors return structured `RegistryError` values.
A same-length modification changes the digest when captured by the hash pass.
The caller must provide one immutable backing snapshot throughout verification
and loading; the generic `Read + Seek` interface does not lock a file between
passes or protect against concurrent mutation.

Multi-part artifacts are not registered. The shard path
(`registry::load_sharded_architecture`) instead takes a caller-supplied
`ShardSetIdentity` of per-part lengths and SHA-256 digests, verifies every part
in order with the same bounded hashing rules (length before and after the hash,
fixed 8 KiB buffer, rewind to zero) and reports the failing part index as
`ShardCountMismatch`/`ShardLengthMismatch`/`ShardDigestMismatch` before parsing.
Because the identity comes from the caller, this path makes no catalogue claim
and cannot promote a multi-part file to qualified status. A future registered
multi-part artifact would need its own catalogue identity covering every part.

Hash verification necessarily reads the complete artifact, including payload,
before the strict loader's directory/payload preflight. The general architecture
path preserves the loader's ordinary metadata-first preflight. Identity scratch,
parser metadata and catalogue descriptors are outside the dense retained-weight
budget. All owned tensors still charge actual allocation capacities through the
existing loader; decoder/cache/activation budgets remain separate. Recorded
retained payload is a measurement, not an allocator-independent capacity ceiling
or process-RAM guarantee. Registry loading does not by itself deduplicate payload
admission; use explicit [shared worker admission](DECODER_POOL.md) for that scope.

SHA-256 uses **RustCrypto `sha2` 0.10.9**, already pinned in this workspace for
benchmark source fingerprints and now also a runtime dependency. The new
registry modules add no local unsafe code; third-party dependencies remain part
of the later dependency/unsafe/release audit. The model crate's production
dependency remains only `rci-tokenizer`; serde_json is development-only for
catalogue export/tests. Runtime examples reuse their existing development-only
serde_json dependency.

## Use and reproduce

```sh
# Print all artifact metadata; this command does not read model files.
cargo run -p rci-model --example compatibility-json --locked

# List exact IDs, or verify one local file and generate explicit token IDs.
cargo run --release -p rci-runtime --example registered-generate -- --list
cargo run --release -p rci-runtime --example registered-generate -- \
  gemma3-270m-q8_0 /path/to/MODEL.gguf 2,9259 8 128 2048 16

# Regenerate the checked-in JSON after an intentional catalogue change.
cargo run -q -p rci-model --example compatibility-json --locked \
  > docs/compatibility.json
```

The JSON output of `registered-generate` includes verified identity, adapter,
actual retained weight payload, generated IDs and committed cache length. Its
first argument selects an exact artifact, not a filesystem name. A renamed file
with the same complete bytes still verifies; another conversion of the same
model must use the architecture path until independently qualified and registered.

Create a local JSON object mapping **every catalogue ID** to its local immutable
file path, then run the complete registry corpus:

```sh
cargo build --release -p rci-runtime --example registered-generate --locked
python3 scripts/qualify_registry.py \
  --files /path/to/local-file-map.json \
  --rust-example target/release/examples/registered-generate \
  --output registry-report.json

RCI_CHECKPOINT_FILES=/path/to/local-file-map.json \
  cargo test --release -p rci-runtime --test registry_checkpoints --locked \
  -- --ignored --nocapture
```

The qualification script verifies all seven complete identities through the
release CLI, performs an independent Python SHA capture, checks recorded output
identity/dimensions through the runtime boundary, and requires one committed
expected greedy token per artifact. Source/binary/catalogue/file-map/script hashes
and exact invocations are captured in
[checkpoint-registry.json](qualification/checkpoint-registry.json). This is
identity/routing regression evidence; independent full-vocabulary/longer-generation
math evidence remains in each checkpoint's existing report. It does not repeat
or extend those reports' hardware, quality or performance scope.

Default tests check catalogue uniqueness/ID/hash grammar, actual report pointers
and smoke IDs, exported JSON equality, independent metadata geometry/overflow,
all four runtime dispatch paths against direct loader execution, policy errors
before I/O, wrong-family/budget preflight and bounded hash verification across
empty/abc/million-byte vectors, partial/erroring reads and changing lengths.
The optional release test verifies all seven real files, canonical catalogue
handle identity and pinned first predictions. Native x86-64/ARM64 CI runs default
fixtures; large local checkpoint tests remain opt-in. Broader qualification and
stable release acceptance remain governed by the original roadmap.

Local validation passed the 367-test/doctest default workspace suite (eight
optional checkpoint tests excluded). After correcting cross-crate catalogue
identity to use a static allocation, 167 affected model/runtime tests passed
again. The final opaque-handle API passed strict all-target Clippy, AArch64
all-target checks and warning-denying affected docs. All seven exact artifacts
passed both release CLI qualification and the optional release regression; the
latter took 7.72 seconds. These identity/first-token checks complement, rather
than repeat, the longer independent mathematical reports. Previous Gemma commit
`91495ab` passed native x86-64/ARM64 CI in run `47358671623`.

The [native checkpoint CI](NATIVE_CHECKPOINT_CI.md) now prepares this exact corpus
and explicitly runs all eight optional trained-checkpoint regressions on both
native runner architectures. Default fixture tests remain independent of model
downloads; see that document for execution status and retained evidence.
