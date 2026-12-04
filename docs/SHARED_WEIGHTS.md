# Shared decoder weights

`IncrementalDecoder` now holds `Arc<DecoderWeights>`. The validated FP32 and
compressed tensor payloads remain immutable; sharing clones the ownership handle,
never the model buffers. Existing owning constructors retain their signatures
and wrap the supplied weights. New explicit shared constructors are:

- `new_shared(weights, budget)` for reference attention and private contiguous KV.
- `new_shared_with_attention(weights, budget, backend)` for private contiguous KV.
- `new_shared_with_blocks(weights, budget, block_tokens)` for a private block slab.
- `new_shared_with_block_pool(weights, budget, pool)` for an existing shared slab.

`shared_weights()` exports an owning Arc from any decoder. An exported handle or
another decoder can keep weights alive after the original owner drops. Caches,
sequence length, cancellation and reset remain per sequence. Shared block pools
retain their existing all-layer transactional reservation and contention rules.
No mutable weights are exposed and no additional unsafe code is introduced.

```rust
use std::{fs::File, io::BufReader, sync::Arc};
use rci_runtime::{
    decoder::IncrementalDecoder,
    llama::{load_llama, LlamaLoadOptions},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
let loaded = load_llama(&mut BufReader::new(File::open("model.gguf")?),
                         &LlamaLoadOptions::default())?;
let weights = Arc::new(loaded.weights);
let mut first = IncrementalDecoder::new_shared(weights.clone(), 1 << 30)?;
let mut second = IncrementalDecoder::new_shared(weights.clone(), 1 << 30)?;
first.step(&[1, 2])?;
second.step(&[1, 3])?;
assert!(Arc::ptr_eq(&first.shared_weights(), &second.shared_weights()));
Ok(())
}
```

## Accounting and retained payload evidence

Each decoder conservatively charges the **entire** shared weight allocation to
its byte limit, exactly as the owning API did. Sharing does not weaken admission.
A shared block pool is likewise charged in full to each attached decoder. These
per-decoder limits are not additive physical-memory counters: aggregate actual
payload must count each shared weight owner and each shared slab once, plus
private caches and live request/output payloads. Arc/metadata/allocator overhead,
compiler stack frames and unrelated process memory are outside payload accounting.
For hosted requests, [DECODER_POOL.md](DECODER_POOL.md) now describes enforced
union admission: actual shared weight/slab owners are charged once per
`PayloadAdmission` domain. Clone that handle across pools to enforce one cap.
Direct caller-owned decoders remain outside those domains.

`shared-model` constructs groups of 1, 2 and 4 decoders with independently loaded
or shared weights, deduplicates actual Arc identities, sums retained allocation
capacities and verifies exact logits for `[1,2,3]` in every decoder. Model context
is capped at 256. On the recorded AMD EPYC x86-64 host, four-session retained
weight-plus-private-contiguous-KV payloads were:

| Checkpoint storage | Independent bytes | Shared bytes | Saved weight bytes |
|---|---:|---:|---:|
| FP32 | 5,995,520 | 2,481,920 | 3,513,600 |
| Q4_0 with FP32 down projections | 2,736,000 | 1,667,040 | 1,068,960 |
| Q8_0 with FP32 down projections | 3,210,112 | 1,785,568 | 1,424,544 |

Every group retains 1,310,720 private KV bytes; sharing removes three redundant
weight owners for four sessions. These are allocation-payload measurements,
not RSS, peak loading memory or throughput measurements. Caller-held logits and
step temporaries are excluded. Raw reports include build/source/model hashes,
hardware/environment, all group counts and conservative charges:

- [FP32](qualification/stories260k-shared-weights.json)
- [Q4_0](qualification/stories260k-q4-shared-weights.json)
- [Q8_0](qualification/stories260k-q8-shared-weights.json)

```sh
cargo run --release -p rci-bench --example shared-model --locked -- /path/model.gguf > shared-model.json
cargo test -p rci-runtime --test shared_weights --test quantized_decoder --locked
```

## Validation and remaining scope

Three new lifecycle/admission/concurrency tests exercise all four shared
constructors, exact-budget and one-byte-short admission, failed-constructor Arc
cleanup, malformed pool configuration, concurrent distinct prompts, cancellation,
reset/drop and exact independent-decoder logits. A fourth test covers Q4_0/Q8_0
and mixed compressed payload sharing. Barrier checks establish exactly one parent
weight owner plus two decoder handles while both sequences are live. Existing
block exhaustion, all-layer rollback and checkpoint regressions still pass.

Local validation passed 288 workspace tests/doctests, both optional pinned real
checkpoint regressions, strict Clippy, formatting, warning-free docs and AArch64
cross-compilation. Bounded owned-step hosting and initial request-scaling/tail samples are now
implemented in [DECODER_POOL.md](DECODER_POOL.md), including deduplicated aggregate
admission across pools. Optional verified affinity and worker NUMA policy also
have separate evidence. Broader hardware, steady-state latency and multi-node
model-storage locality qualification remain open. Shared weights alone do not
complete M6.
