# Model metadata and token interfaces

These initial M1 interfaces validate abstract decoder dimensions and token-ID
boundaries. They do not load GGUF weights, implement model tokenizers or execute
an architecture. They add no external dependency or unsafe code. `rci-model`
depends on `rci-tokenizer`; neither depends on the runtime or GGUF parser.

## Token contract

`TokenId(u32)` preserves numeric IDs without interpreting them as bytes or text.
`Vocabulary::new(size, specials)` requires a nonempty vocabulary and validates
optional BOS, EOS and unknown IDs. IDs are zero-based and must be smaller than
size. Missing specials remain None; BOS/EOS may share an ID. A maximum vocabulary
size of u32::MAX is supported (ID u32::MAX is therefore out of range).

`vocabulary.validate(ids, max_tokens)` checks sequence length and every ID before
an embedding lookup. It accepts empty sequences; execution layers may add
nonempty-input rules. Token count limits include special IDs.

`Tokenizer: Send + Sync` declares vocabulary, encode and decode. Encode options
control explicit BOS/EOS insertion and output-token limit. Decode options control
special skipping, input-token limit and decoded-byte limit. Backends must document
normalization, special handling and provenance. This trait does not bound an
external backend's internal allocations or prove checkpoint compatibility.
`MissingSpecial` is available to adapters that cannot satisfy an insertion request.

`ByteTokenizer` is a synthetic normalization-free UTF-8 fixture. IDs 0..255 map
to bytes, BOS is 256, EOS is 257 and no unknown token is declared. Encoding
preserves every UTF-8 byte; characters may take multiple tokens. Special insertion
is opt-in. Decoding rejects out-of-vocabulary IDs even when special skipping is
requested. In-vocabulary specials require explicit skipping, and malformed UTF-8
is rejected without lossy replacement. Byte/token counts are checked before
fallible output-vector reservation. Budgets are logical output limits and do
not include enum/allocator overhead or the caller's existing input allocations.
This fixture has no GGUF, BPE, SentencePiece or checkpoint compatibility.

## Abstract decoder metadata

Construct `ModelMetadata::new(architecture, dimensions, vocabulary)` from explicit
caller configuration. The architecture identifier is 1..64 lowercase ASCII
letters/digits/underscores. It is a label, not a supported-model claim.
`DecoderDimensions` records context, embedding and feed-forward lengths, block
count, attention heads and KV heads. All must be positive. The conventional
head layout requires embedding length divisible by attention heads and KV heads
dividing attention heads. Derived head dimension and KV width are exposed from
private validated state.

Construction checks representability of embedding/projection element products
and a per-layer K+V context product. These checks do not estimate all model bytes,
all-layer cache size, dtype storage or process RAM. This abstraction does not
by itself select RoPE settings or tensor layouts. `new_with_head_dimension`
now accepts explicit independent attention width, checks derived products and
exposes `query_embedding_length`; runtime adapters still validate model policy.

`metadata.validate_tokens(ids)` checks IDs against the metadata vocabulary and
length against its context limit. This includes inserted specials. An arbitrary
external tokenizer with the same vocabulary size is not necessarily compatible:
matching ID-to-piece mappings, normalization, special IDs and model provenance
will be required by a future loader.

The built-in `ArchitectureRegistry` now lists executable adapter identities
for Llama, Qwen2, explicit Mistral SWA and Gemma 3 text.
`require_execution_support` checks availability and baseline head geometry only;
private metadata validity never establishes complete checkpoint compatibility.
The separate [runtime registry](COMPATIBILITY_REGISTRY.md) performs strict
adapter dispatch or complete-file identity verification plus strict loading.
The metadata crate still owns no weights, tokenizer model or inference session.

```sh
cargo run -p rci-model --example token-boundary --locked
```

The example encodes `hello 🌍` with synthetic BOS/EOS, validates 12 token IDs
against a 128-token context, reports head dimension eight and KV width 16, then
reports that no adapter is registered for its synthetic fixture label.

## Validation and next operators

Five tokenizer tests cover vocabulary/special bounds, normalization-free UTF-8,
embedded NULs, explicit special handling, token/byte budget edges, malformed UTF-8
and deterministic Unicode scalar coverage across planes. Five model tests cover
MHA/GQA dimensions, zero/invalid head configurations, overflow, model-context and
vocabulary validation. Additional tests now cover independent head dimensions,
registered adapter availability, exact catalogue evidence and JSON export. An executable
tokenizer doctest verifies Unicode round trips.

The current synthetic graph has RMSNorm, linear projections, a raw multiplicative
gate and residual additions. To approach the planned transformer fixture, add:

The complete synthetic decoder now includes matrix operations and final logits;
see SYNTHETIC_TRANSFORMER.md. Checkpoint mapping, tokenizer provenance, persistent
KV state and generation remain separate work.

Embedding, SiLU/SwiGLU and softmax now have scalar numerical/boundary tests
and built-in kernel dispatch entries; see SCALAR_KERNELS.md. Execution plans now
expose these operators with separate bounded u32 token inputs, including direct,
session and pool execution; see RUNTIME_CORE.md. The token-scoring example is
synthetic and does not establish checkpoint or tokenizer compatibility. RoPE now has explicit validated scalar/runtime settings; a causal MHA/GQA/MQA reference now participates in kernel and runtime dispatch
with bounded scratch accounting. See CAUSAL_ATTENTION.md. No metadata/checkpoint adapter selects those settings automatically. A complete synthetic decoder forward pass is validated independently; this does
not qualify any real checkpoint. A real
checkpoint, tokenizer provenance, supported dtype and reference comparison must
be chosen and validated separately before claiming model inference support.

## Qualified original Llama tokenizer extension

The original abstract interfaces above remain available. `SentencePieceBpe` now
implements original Llama score-based BPE, and the runtime owns a separate bounded
GGUF metadata adapter. The standalone tokenizer crate still has no production
external dependencies or GGUF/runtime dependency. See [SPM_TOKENIZER.md](SPM_TOKENIZER.md)
for the supported checkpoint, options, resource limits and exact reference tests.
Tokenizer qualification remains separate from executable adapter availability;
see the [compatibility registry](COMPATIBILITY_REGISTRY.md) for current entries.
