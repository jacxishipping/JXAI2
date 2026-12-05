# Token sampling

`rci-runtime::sampling` adds seeded, deterministic token selection over the
existing finite-logit decoder output. It closes the "greedy only" limit recorded
in [SUPPORT_POLICY.md](SUPPORT_POLICY.md) and is the first delivered slice of
roadmap milestone M12 in [ROADMAP_v2.md](../ROADMAP_v2.md).

## What is implemented

| Policy | Field | Default | Semantics |
|---|---|---|---|
| Temperature | `temperature` | `1.0` | Logits are divided by the value before softmax. `0.0` is exact greedy selection. Must be finite and nonnegative. |
| Top-k | `top_k` | `0` (off) | Keep the `k` highest-probability tokens. Ties order by ascending token ID. |
| Nucleus / top-p | `top_p` | `1.0` (off) | Keep the smallest descending prefix whose mass reaches `top_p` of the remaining mass. Always keeps one token. |
| Min-p | `min_p` | `0.0` (off) | Drop tokens with probability below `min_p * max_probability`. Always keeps the peak. |
| Repetition penalty | `repetition_penalty` | `1.0` (off) | Sign-preserving llama-style penalty: positive logits divide, negative logits multiply. |
| Frequency penalty | `frequency_penalty` | `0.0` | Subtracts the penalty once per occurrence in the penalty window. |
| Presence penalty | `presence_penalty` | `0.0` | Subtracts the penalty once for any token present in the penalty window. |
| Penalty window | `penalty_window` | `64` | Number of most recent tokens considered; older tokens are evicted. |
| Seed | `seed` | `0` | Selects the deterministic generator stream. |

Filter order is fixed: penalties, then temperature, then top-k, then top-p, then
min-p. Selection is proportional over the surviving mass.

## Determinism

The generator is a locally implemented SplitMix64 stream; no dependency is added.
The same seed and the same logit rows produce the same token sequence on every
platform and build profile. `Sampler::reset()` returns to the configured seed and
clears the penalty history.

Ties are resolved by ascending token ID everywhere: greedy selection, the sorted
filter order, and the final draw. That makes parallel or single-threaded runs
agree bit-for-bit.

## Usage

```rust
use rci_runtime::sampling::{Sampler, SamplerConfig};

let mut sampler = Sampler::new(SamplerConfig {
    temperature: 0.8,
    top_p: 0.95,
    repetition_penalty: 1.1,
    seed: 42,
    ..SamplerConfig::default()
})?;
let token = sampler.sample(&logits_f32_row)?;
```

`SamplingGenerator` wraps the decoder with the same lifecycle as the greedy
generator:

```rust
use rci_runtime::generation::{GenerationConfig, SamplingGenerator};

let config = GenerationConfig { max_new_tokens: 64, stop_token: Some(eos) };
let mut generation = SamplingGenerator::new(&mut decoder, &prompt_ids, config, sampler_config)?;
while let Some(token) = generation.next_token()? {
    // tokens are committed to the decoder and to the penalty history
}
```

## Ownership and failure semantics

- Prompt tokens passed to `SamplingGenerator::new*` are recorded in the penalty
  history after the prompt step succeeds, in prompt order.
- Each chosen token is committed to the decoder and recorded before it is
  returned, matching greedy generation.
- A failed or cancelled decoder step leaves both the decoder and the sampler
  untouched: the sampler is advanced on a clone and only installed after the
  step succeeds. Retrying produces the same token.
- `Sampler::sample` validates the whole row before selection: empty rows,
  `> u32::MAX + 1` entries, NaN and infinities are rejected without changing
  history.

## Resource bounds

Sampling allocates per call:

- one `Vec<f32>` copy of the logit row (penalties are applied in place),
- one `Vec<f64>` of softmax masses,
- a candidate index list of vocabulary size when top-k, top-p or min-p is active.

These are O(vocabulary) transient allocations and are not retained. No model
execution, KV state or payload admission accounting is touched.

## Current limits

Not implemented yet: logit bias, typical sampling, mirostat,
grammar-constrained decoding, per-sequence sampler pools and sampler state
serialization. Penalties only see the bounded window; they do not scan the full
context. Sampling does not add any model-quality claim.

Stop conditions are separate from the sampler: validated token IDs attach to
either generator, and literal stop strings are matched over decoded text by
`rci_runtime::stop::TextStopMatcher`. See
[CHAT_AND_SAMPLING.md](CHAT_AND_SAMPLING.md).

## Evidence

- Unit tests in `crates/rci-runtime/src/sampling.rs` cover configuration domains,
  greedy equivalence at zero temperature, seed reproducibility, empirical
  frequency against a known 70/30 distribution, top-k/top-p/min-p boundaries,
  all three penalties, window eviction, reset parity and invalid rows.
- `crates/rci-runtime/tests/sampling.rs` checks zero-temperature parity with
  `GreedyGenerator` across attention layouts and layer counts, seed
  reproducibility on the synthetic decoder, prompt/window recording, stop-token
  commit order, failed-step state preservation and direct-sampler equivalence.
