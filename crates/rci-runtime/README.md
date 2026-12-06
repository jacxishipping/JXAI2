# Integrating the Rust SDK

The version 1 source SDK is consumed from the accepted release archive or its
pinned repository commit, with Rust 1.85 and edition 2024 on Linux x86-64 or
AArch64. Before tag publication this is a release candidate. Individual crates
are not published to crates.io. The repository license is Apache-2.0, approved by
the owner on 2026-12-04; external models/reference assets retain their own licenses.
Keep the complete extracted workspace together and add `rci-runtime` as a local
path dependency from `crates/rci-runtime`, or use a Git dependency pinned to the
release commit. Verify the archive checksums first. The
[support contract](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/SUPPORT_POLICY.md)
defines maintenance and distribution. Consult the
[support matrix](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/SUPPORT_MATRIX.md) before selecting a file, architecture or
tokenizer; a recognized family name alone is insufficient.

## Load an exact checkpoint and generate token IDs

The following function is compiled as a `rci-runtime` documentation test. It does
not download files or run during the test: the caller supplies an immutable local
GGUF snapshot, an exact catalogue ID and already-tokenized prompt IDs.

```no_run
use std::{fs::File, io::BufReader, path::Path};
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    llama::LlamaLoadOptions,
    registry::load_checkpoint,
};

fn generate(
    model_path: &Path,
    checkpoint_id: &str,
    prompt: &[u32],
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    // Application-selected payload limits, not an RSS/process-memory ceiling.
    let weight_budget = 1024_u64 * 1024 * 1024;
    let decoder_budget = 2048_u64 * 1024 * 1024;
    let mut reader = BufReader::new(File::open(model_path)?);
    let loaded = load_checkpoint(&mut reader, checkpoint_id, &LlamaLoadOptions {
        max_weight_bytes: weight_budget,
        context_limit: Some(128),
        ..Default::default()
    })?;
    let (_, model) = loaded.into_parts();
    let stop_token = model.eos_token;
    let mut decoder = IncrementalDecoder::new(model.weights, decoder_budget)?;
    let mut generator = GreedyGenerator::new_chunked(
        &mut decoder,
        prompt,
        GenerationConfig { max_new_tokens: 8, stop_token },
        16,
    )?;
    let mut output = Vec::new();
    while let Some(id) = generator.next_token()? {
        output.push(id);
    }
    Ok(output)
}
```

`load_checkpoint` verifies complete file length and SHA-256 before strict loading.
It returns structured identity, policy, I/O and loader errors. Keep the backing
snapshot immutable throughout verification and loading; `Read + Seek` does not
lock a file against another writer. For an unlisted artifact, use
`registry::load_architecture` with an explicit adapter and policy instead. That
path validates supported metadata/tensors but does not qualify the file's identity.

The numeric limits above are example application choices, not universally
sufficient settings. The context cannot exceed the GGUF-declared ceiling and
does not prove historical training length. File size, retained-weight capacity,
decoder cache/activation payload and process RSS are different quantities. Include
allocator/parser/tokenizer/OS overhead when budgeting the process.

The already-built demonstration offers the same basic path:

```sh
cargo run --release -p rci-runtime --example registered-generate --locked -- --list
cargo run --release -p rci-runtime --example registered-generate --locked -- \
  stories260k-f32 /path/to/stories260K.gguf 1,403,407 8 128 64 16
```

The [catalogue](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/compatibility.json) identifies the exact bytes. Models remain
separately supplied assets with their own licenses; the SDK does not bundle them.

## State, errors and cancellation

A decoder owns one sequence's KV state. `step` appends token IDs and returns
per-position logits; it does not reset implicitly. A successful token is committed
before `GreedyGenerator::next_token` returns it, including a selected stop token.
Dropping the generator leaves committed state in the decoder. Call `reset()`
and handle its result before reusing that decoder for an independent prompt.

Chunked prefill validates prompt IDs, context and chunk size before mutation, but
later execution errors can leave earlier chunks committed. Inspect
`PrefillError::committed_tokens` and retry only the uncommitted suffix; replaying
the full prompt duplicates committed input. A single cancelled decoder step
preserves its prior committed state. Cancellation is cooperative at documented
boundaries, without interrupting an individual kernel or final all-layer commit.
See [prefill](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/CHUNKED_PREFILL.md), [generation](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/GENERATION.md) and
[cancellation](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/CANCELLATION.md) for exact retry/termination semantics.

Greedy output uses the lowest token ID for tied finite logits. Nonfinite rows
reject. The interface supports a token cap, configured context cap and a single
stop token. A stop token appears in the returned IDs. Multiple EOG sets, sampling,
chat templates and tool orchestration are not implemented.

## Text and concurrency

For qualified original-Llama text, use the `llama_tokenizer` adapter and
`llama-text` example. For qualified Qwen2 raw text, use `qwen2_tokenizer` and
`qwen2-text`; `qwen2-tokenize` selects the byte-BPE profile from GGUF metadata
through `tokenizer_registry::load_tokenizer`. Token pieces are vocabulary
metadata, not a generic detokenizer.
Mistral and Gemma profiles currently accept token IDs; do not infer their text
or chat behavior from successful weight loading. Decoded bytes may require an
application's incremental UTF-8 handling.

Share immutable `Arc<DecoderWeights>` and keep one decoder per sequence.
`WorkerPool` owns bounded requests, queueing and results; it does not automatically
parallelize one decoder's GEMM or fuse a batch. Share one explicit
`PayloadAdmission` to deduplicate weight/slab charging across pools. Independent
admission domains do not share a process-wide cap. Completed results retain
their reservation until released, even after a pool drops. Use the pool's charged
private/shared statistics rather than summing each decoder's conservative logical
payload. See [worker hosting](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/DECODER_POOL.md), [shared weights](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/SHARED_WEIGHTS.md)
and the `shared-admission` example.

The core has no required server, Python, C++ runtime or background network client.
The public Rust API and catalogue schema have different compatibility policies;
see [API policy](https://github.com/jacxishipping/JXAI2/blob/v1.0.0/docs/API_POLICY.md). Build API HTML with
`cargo doc --workspace --no-deps --locked`; the entry point is
`target/doc/rci_runtime/index.html`.
