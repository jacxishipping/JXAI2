# Post-1.0 implementation ledger

The stable 1.0 source release and original acceptance remain immutable. These
additional milestones are separate from the accepted original roadmap.

| Milestone | State | Acceptance remaining |
|---|---|---|
| Repository integration | Accepted | Final Rust CI passed; GitHub compare confirms main contains release head |
| AVX-512/SVE | Pending | Guarded implementations, native correctness, shape benchmarks, safety review |
| Q4_0/Q8_0 acceleration | In progress | Opt-in AVX2/NEON dot/GEMV/GEMM dispatch implemented; native x86/ARM untiled tests and safety CI pass; native tiled ARM CI passed at b3589f2; explicit decoder policies and seven-artifact local probability/greedy parity pass; native decoder-policy CI, held-out quality and full performance gates pending |
| Text/checkpoint coverage | Pending | TinyMistral/Gemma tokenizers and six immutable Q4_0/BF16 conversion identities |
| Sampling | In progress | Seeded selector and transactional generator implemented; final API and cross-target review outstanding |
| Chat library | In progress | Bounded explicit syntax profiles implemented; upstream fixtures and examples outstanding |
| Registry packages | Pending | Ten library packages, dependency-order staging, ownership and contents checks |
| Physical multi-node NUMA | Externally blocked | Existing runner with at least two physical nodes and placement permission |

Constraints: compatible 1.x APIs; existing four architecture families and small
models; explicit template profiles; temperature/top-k/top-p; existing runners
only. No spending or crates.io publication is authorized by this ledger.

Sampling uses SplitMix64, upper-53-bit uniform draws, top-k then top-p, ascending
token-ID ties and stable maximum-subtracted f64 softmax. Zero temperature is
greedy and consumes no draw. Random state commits only with successful decoder
execution. Host transcendental rounding can affect boundary draws; cross-host
bit-identical samples are not promised. Scratch is bounded by max_vocabulary.
