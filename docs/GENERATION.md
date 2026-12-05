# Bounded greedy token-ID generation

`rci_runtime::generation::GreedyGenerator` runs deterministic greedy generation
on the explicit incremental FP32 decoder. It operates on token IDs and makes no
claim of trained-model text quality or checkpoint tokenizer compatibility.
The [incremental example](../crates/rci-runtime/examples/incremental-transformer.rs)
checks chunked/full-sequence parity and prints six generated synthetic IDs:

```sh
cargo run -p rci-runtime --example incremental-transformer --locked
```

`greedy_token(logits)` validates a nonempty finite row with u32 token indices,
then returns the largest logit's index. Ties choose the lowest ID, including
positive/negative zero. NaN and either infinity are rejected anywhere in the row.
No softmax, random number generator, temperature or probability sampling is used.

Create `GreedyGenerator::new(&mut decoder, prompt, GenerationConfig {
max_new_tokens, stop_token })` to append a nonempty prompt to current state.
It does not reset the decoder. A configured stop token must be in the vocabulary;
this check precedes prefill. Prompt IDs and context admission follow decoder
validation. Even a zero token limit performs prompt prefill, then immediately
reports `TokenLimit`. Stop tokens occurring in the prompt do not end generation.

Each `next_token()` selects from the last row's logits and executes that token
through every decoder layer before returning `Some(id)`. Returned IDs, including
the stop token, are therefore already committed in every cache. A full context
cannot accept another generated token, even though its last logits could select
one. The final token's logits are computed as part of this ownership convention.
The generator retains the previous output logits during the next step; those
caller-owned output capacities are outside the decoder's step payload budget,
as described in [INCREMENTAL_DECODER.md](INCREMENTAL_DECODER.md). It retains no
unbounded token history. Callers own any collected output IDs.

`generated_tokens`, `cached_tokens` and `stop_reason` expose progress.
`StopReason` is `StopToken`, `TokenLimit` or `ContextFull`. After a successful
token, a matching stop token takes precedence, then token limit, then context.
At construction, token limit takes precedence over full context. Once stopped,
further calls return `None` without changing state. An error from token selection
or decoder execution preserves the pending selection, generated count and all
previously committed caches. The caller may retry or drop the generator.
Dropping it preserves successfully committed prompt and generated tokens in the
decoder; use `decoder.reset()?` explicitly to start a fresh sequence. A whole
multi-token generation is not an atomic transaction.

Five integration tests cover finite-logit validation, ties, eight head/depth
configurations against a separate full-sequence greedy loop, stop-token commit,
stop-reason precedence, context limits, a zero generation limit, existing state,
invalid setup and repeated failed-step preservation. Real GGUF tensor/tokenizer
mapping and reference acceptance remain required for the inference milestone.

`GreedyGenerator::new_chunked` supports bounded prompt chunks. A late prefill
failure may commit earlier chunks; `GenerationError::Prefill` reports exact
progress. See [CHUNKED_PREFILL.md](CHUNKED_PREFILL.md) before retrying.

Cancellable setup and `next_token_cancellable` preserve pending selection on
cancelled execution. A fresh token can resume the same generation. See
[CANCELLATION.md](CANCELLATION.md) for checkpoints and race semantics.

The same generation and chunked/cancellable entry points support the explicit
[block-backed decoder](BLOCK_DECODER.md). A failed block reservation preserves
the pending selection and can be retried after another sequence releases blocks.

## Multiple stop IDs and stop strings

`GenerationConfig::stop_token` remains a single optional token. For models with
several end-of-generation IDs, validate them once with
`rci_runtime::stop::StopIds::new(ids, vocabulary)` and attach the set to either
generator:

```rust
let stops = StopIds::new([2, 128_001], vocabulary)?;
let mut generation = GreedyGenerator::new(&mut decoder, &prompt, config)?
    .with_stop_ids(stops);
```

`with_stop_ids` composes with every constructor (`new`, `new_chunked` and the
cancellable variants) and with `SamplingGenerator`. A matching token is committed
and counted exactly like the single `stop_token`; the generator then reports
`StopReason::StopId(id)` and returns `None` on later calls. If both are
configured, `GenerationConfig::stop_token` is checked first and reports
`StopReason::StopToken`. Limits still apply when no configured ID is generated.

Stop strings cannot be matched on token IDs alone, because a marker may span
tokens. Decode the accepted tokens and feed the new text to
`rci_runtime::stop::TextStopMatcher`, which holds back only a trailing partial
prefix and reports the matched sequence index with the text to emit. See
[CHAT_AND_SAMPLING.md](CHAT_AND_SAMPLING.md) for the matching rules and evidence.
