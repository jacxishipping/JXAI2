# Chunked prefill and local model measurements

`IncrementalDecoder::prefill_chunked(prompt,chunk_tokens)` appends a nonempty
prompt in chunks, retaining only the final chunk's logits and reports. The last
logit row predicts the next token after the whole prompt. It works with FP32,
Q4_0 and Q8_0 weights and either attention backend. It does not reset existing
state or change the configured context capacity.

The full prompt's token IDs, remaining context and nonzero chunk size validate
before any state mutation. Each execution chunk then uses the existing atomic
`step` commit. A later execution failure preserves earlier successful chunks;
`PrefillError::committed_tokens` reports the number of tokens from this call
already committed. Retry `prompt[committed_tokens..]` against the same decoder,
possibly with smaller chunks. Retrying the whole prompt would duplicate the
prefix. Input validation errors report zero committed tokens. This API does not
promise whole-prompt rollback.

`PrefillOutput` reports the starting position, total processed tokens, chunk
count and maximum conservative per-step payload. Its `last` field is the final
`DecodeOutput`, whose shape is `[last_chunk_tokens,vocabulary]`, not the whole
prompt. Earlier chunk outputs drop before allocating the next step. Per-step
allocation accounting is inherited from the decoder; the maximum is not summed
across chunks. Metadata, allocator overhead, RSS and earlier caller-owned outputs
are excluded. Chunking lowers activation/logit temporary sizes but does not
reduce fixed-capacity caches or eliminate copies of old K/V prefixes in the
default contiguous backend. [Block-backed decoding](BLOCK_DECODER.md) removes
prefix copies with all-layer leases and staged online attention.

`GreedyGenerator::new_chunked(decoder,prompt,config,chunk_tokens)` uses the final
chunk logits for generation. Invalid stop IDs reject before prefill. Prefill
failures are exposed as `GenerationError::Prefill` with partial progress. The
existing `GreedyGenerator::new` remains a single-step prefill. The added error
variant and `DecoderError::InvalidChunkSize` extend the provisional pre-1.0 API;
exhaustive matches need updating.

```sh
cargo run --release -p rci-runtime --example llama-generate --locked -- \
  /path/to/supported.gguf 1,403,407 16 256 256 online 2
```

The last optional argument is the maximum chunk size; omitted means the prompt
length. This example still prefills twice to demonstrate logits and generation,
so use the benchmark example below for timing.

Four integration tests check chunk sizes including tile boundaries, oversized
chunks and `usize::MAX`, existing prefixes, full/chunked logits and generation,
reset, late invalid IDs, context rejection, zero chunks, empty prompts, invalid
stop IDs, controlled late budget failure, suffix retry and payload reductions.
Optional real checkpoint regressions test chunk sizes 1, 2 and 16 for FP32,
Q4_0 and Q8_0, with both attention backends. Those tests require local artifacts.

## Measurement method

[The Rust report](qualification/stories260k-prefill.json) measures the pinned
[stories260K FP32 checkpoint](LLAMA_QUALIFICATION.md) at prompt lengths 16, 64
and 128. Inputs are explicitly recorded synthetic token-ID workloads: BOS 1,
then repetitions of a fixed sixteen-token sequence. They are not a language
quality corpus. Each case has two warmups and ten measured runs on the reported
AMD EPYC host, single thread, context 256, automatic FP32 SIMD dispatch. Fixed
case order and no CPU affinity limit performance generalization.

Rust timings include input validation, temporary allocation, K/V prefix copying,
all kernels, cache commit and final output construction. Model loading, decoder
construction, cache reset, preflight/reference verification, checksum and output
drop are excluded. Full prefill computes all prompt logits; chunking computes
all chunk logits but retains only the final chunk's output. Final logits must
match the full reference within `3e-5 * (1 + abs(reference))` before timing.

[The pinned llama.cpp comparison](qualification/stories260k-prefill-reference.json)
uses the same model hash and prompt IDs, Release CPU AVX2/FMA, one thread/slot,
FP32 KV and flash attention off. It records server-reported prompt evaluation
for all input tokens, checking `prompt_n` on every run to reject cache reuse.
Two warmups precede ten samples. HTTP wall times are recorded separately and
are not used for prompt medians. Startup and the one generated token are excluded
from prompt timing. All 512 final probabilities must match each Rust case within
`2e-5`, and the next greedy token must match before reference timing begins.

These scopes differ. Rust materializes all prompt/chunk logits and includes
its allocation and commit work; llama.cpp normally retains only final-prompt
logits. The reference configuration is explicit, not a search for its fastest
possible setup. Ratios compare reported scopes, not identical end-to-end work.
No universal ranking, latency guarantee, long-context scaling or throughput
claim follows from this tiny model experiment.

## Recorded results

| Prompt tokens | Attention | Chunk tokens | Rust median ms | Max step payload bytes |
|---|---|---:|---:|---:|
| 16 | reference | 16 | 1.315 | 2,002,048 |
| 16 | online | 16 | 1.049 | 2,002,112 |
| 64 | reference | 64 | 9.056 | 3,511,552 |
| 64 | reference | 16 | 9.552 | 2,063,872 |
| 64 | online | 64 | 5.328 | 3,511,360 |
| 64 | online | 16 | 5.801 | 2,063,680 |
| 128 | reference | 128 | 28.697 | 5,524,224 |
| 128 | reference | 16 | 30.016 | 2,146,304 |
| 128 | online | 128 | 14.563 | 5,523,520 |
| 128 | online | 16 | 15.670 | 2,145,600 |

The reference prompt medians were 1.609 ms (16 tokens), 6.129 ms (64 tokens), 11.941 ms (128 tokens). The raw reports retain every sample; the scope differences above apply.

## Reproduction

Use the source/build/model pins in [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md).
The Python script starts and stops its own loopback reference server and checks
source/build/model pins and artifact hashes.

```sh
cargo run --release -p rci-bench --example prefill-model --locked -- \
  /tmp/jxai2-models/stories260K.gguf > /tmp/stories260k-prefill.json
PYTHONDONTWRITEBYTECODE=1 python3 scripts/compare_prefill.py \
  --rust-report /tmp/stories260k-prefill.json \
  --model /tmp/jxai2-models/stories260K.gguf \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --server /tmp/jxai2-llama-cpp-build/bin/llama-server \
  --work-dir /tmp/jxai2-prefill-reference \
  --output /tmp/stories260k-prefill-reference.json
cargo test -p rci-runtime --test prefill --locked
```

Blocked/packed GEMM, shape-aware automatic choices, reduced residual/activation
materialization, batch/variable-length scheduling and broader real-model
profiling remain open. M5 is not fully complete. These measurements establish
one reproducible real-model prefill workload and its tradeoffs.

`prefill_chunked_cancellable` additionally polls a shared request token inside
each chunk. Cancellation reports committed prompt progress using the same suffix
retry contract; see [CANCELLATION.md](CANCELLATION.md).
