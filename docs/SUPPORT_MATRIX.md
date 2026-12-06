# Implementation and qualification matrix

This index distinguishes executable adapters, retained formats with synthetic
correctness coverage and individually measured checkpoints. It defines the
accepted version 1 supported scope under the [support contract](SUPPORT_POLICY.md).
Tag `v1.0.0` and its attached exact-source qualification freeze this matrix and
its stated limits; later support additions require their own qualification.
It is not a claim that every file with an architecture name loads or a substitute
for strict loading. The [executable registry](COMPATIBILITY_REGISTRY.md)
now dispatches explicit adapters or verifies the seven exact identities in its
[machine-readable catalogue](compatibility.json). Strict loaders remain the
authority for a file's metadata, names, shapes, formats and budgets.

## Decoder and tokenizer profiles

| Explicit adapter | Synthetic matrix-format coverage | Individually measured trained files | Qualified text profile |
|---|---|---|---|
| Conventional dense Llama | F32, Q4_0, Q8_0, F16, BF16, Q2_K–Q6_K (synthetic only); F32 norms | stories260K F32; derived Q4_0/Q8_0 with F32 FFN down; derived BF16 | Original Llama SentencePiece BPE for the pinned 512-token vocabulary |
| Dense Qwen2 | F32, Q4_0, Q8_0, F16, BF16, Q2_K–Q6_K (synthetic only); F32 norms and Q/K/V biases | Qwen2.5-0.5B-Instruct Q8_0 | Pinned Qwen2 byte BPE; raw text and explicit special parsing |
| Explicit dense Mistral SWA | F32, Q4_0, Q8_0, F16, BF16, Q2_K–Q6_K (synthetic only); F32 norms | Converted TinyMistral-248M Q8_0, explicit window 32 | Token IDs only; old converted tokenizer metadata is unsupported |
| Gemma 3 text | F32, Q4_0, Q8_0, F16, BF16, Q2_K–Q6_K (synthetic only); F32 head/branch norms | Converted Gemma 3 270M Q8_0, window 512, full-attention interval 6 | Token IDs only; no Gemma tokenizer/chat qualification |

All four compute with FP32 activations. Q4_0/Q8_0 and Q2_K–Q6_K matrices retain
block data and use direct scalar compute, not native llama.cpp
quantized-activation arithmetic. K-quants need 256-element-aligned rows and are
covered by synthetic loader evidence only
([K_QUANTS.md](K_QUANTS.md)). BF16 and F16 are retained one-element/two-byte
storage; F16 is widened exactly to FP32 and is not a quantized block format. Norms and supported biases must be
F32. Typed/shape-aware loader validation still applies to each tensor. F16 and every K-quant format have
synthetic end-to-end loader coverage only; no trained F16 or K-quant checkpoint
is measured yet.

Unsupported execution includes IQ variants, scaled/partial rotary
profiles, unimplemented architecture names, MoE, fused projections, unsupported
biases/softcaps, vision/audio paths and family-specific variants not explicitly
mapped. The Gemma 3 27B attention-scale variant rejects. A general architecture
name or metadata abstraction never bypasses a strict loader.

Tokenizer support is narrower than the GGUF vocabulary container. A model's
pieces are not automatically a working encoder/decoder. Normalizer maps,
unqualified token types/pretokenizers, chat-template execution, model-specific
multi-stop/EOG sets and unsupported special parsing reject or remain outside
the documented interface. The raw token-ID path does not silently infer text
behavior. Greedy selection and single declared EOS are supported; stochastic
sampling and chat orchestration remain open.

## Checkpoint evidence

See [native trained-checkpoint CI](NATIVE_CHECKPOINT_CI.md) for automated corpus
preparation, native x86-64/ARM64 regression jobs, evidence artifacts and current
execution status. These regressions complement the independent mathematical
comparisons below.

| Checkpoint/profile | Mathematical comparison and limits | Reproduction and report |
|---|---|---|
| stories260K F32 | 3 prompts, 16 greedy IDs each; all 512 probabilities; pinned llama.cpp F32 K/V | [FP32 qualification](LLAMA_QUALIFICATION.md), [report](qualification/stories260k-f32.json) |
| stories260K Q4_0/Q8_0 + F32 FFN down | Same retained weights expanded only for the FP32 reference; native quantized arithmetic separately measured; toy corpus is not representative quality | [Q4/Q8 qualification](QUANTIZED_QUALIFICATION.md), [report](qualification/stories260k-quantized.json) |
| stories260K BF16 | Exhaustive BF16 decoder fixtures, expanded same-weight checkpoint reference and toy-corpus measurement | [BF16 qualification](BF16_QUALIFICATION.md), [report](qualification/stories260k-bf16.json) |
| stories260K SPM | Complete 512-token vocabulary fixtures, ID/byte differential corpus and text-to-generation comparisons across retained formats | [SPM profile](SPM_TOKENIZER.md), [report](qualification/stories260k-spm.json) |
| Qwen2.5-0.5B-Instruct Q8_0 | 3 prompts × 8 greedy IDs, all 151936 probabilities; same-expanded-weight FP32 comparison; native Q8 activation differences separately labelled | [Dense Qwen2](QWEN2_GGUF.md), [report](qualification/qwen2.5-0.5b-q8.json) |
| Qwen2 tokenizer | Complete vocabulary and merge fixtures, pinned Unicode category audit and trained text continuations | [Qwen2 byte BPE](QWEN2_TOKENIZER.md), [report](qualification/qwen2.5-0.5b-tokenizer.json) |
| TinyMistral-248M Q8_0 | Five prefixes around window 32, 40 exact greedy IDs and full-vocabulary FP32 Transformers comparison; pinned legacy llama.cpp is only a full-causal control | [Explicit Mistral SWA](MISTRAL_GGUF.md), [report](qualification/tinymistral-248m-q8.json) |
| Gemma 3 270M Q8_0 | Five prefixes around window 512, all 262144 probabilities; 24 exact generated IDs and two prefix argmax checks against FP32 Transformers; CPP FP16 GELU lookup separately measured | [Gemma 3 text](GEMMA3_GGUF.md), [report](qualification/gemma3-270m-q8.json) |

Each report pins its model(s), reference, executable, source state, configuration
and measured workload. A source or binary hash in a historical report identifies
that run; it does not imply the latest source has repeated all measurements.
The optional checkpoint regressions recheck selected continuations on the
current worktree; the individual documents give their environment variables.
Models and optional reference environments are obtained separately and are not
bundled or relicensed by this repository.

## Hardware and execution evidence

Linux x86-64 and Linux AArch64 have native CI configurations for the pinned Rust
toolchain, formatting, warning-denying Clippy/docs, workspace tests, release
builds and benchmark smoke tests. Commit `d572d02` passed both default and both
trained-checkpoint jobs in run `47370121481`. All seven exact identities and all
eight optional trained-model regressions passed on Intel Xeon Platinum 8573C
x86-64 and Neoverse N2 ARM64. See the [evidence index](qualification/checkpoint-native-ci.json)
and [native checkpoint CI](NATIVE_CHECKPOINT_CI.md) for retained complete logs
and CPU/source/tool identity. Native CI for each new source state must be checked
separately; a cross-check alone is not native execution.

Recorded performance/placement examples include:

| Area | x86-64 evidence | Native AArch64 evidence | Qualification limit |
|---|---|---|---|
| Packed FP32 GEMM | [CPU/workload report](qualification/packed-gemm-x86_64.json), [CI report](qualification/packed-gemm-x86_64-ci.json) | [Neoverse N2 workload](qualification/packed-gemm-neoverse-n2.json), [CI report](qualification/packed-gemm-aarch64-ci.json) | Named workloads and dispatch thresholds; not a universal speedup |
| Worker CPU affinity | [placement report](qualification/worker-placement-x86_64.json), [CI report](qualification/worker-placement-x86_64-ci.json) | [CI report](qualification/worker-placement-aarch64-ci.json) | Actual allowed-mask verification; broader scaling/locality remains open |
| NUMA memory policy | [placement report](qualification/numa-memory-x86_64.json), [CI report](qualification/numa-memory-x86_64-ci.json) | [CI report](qualification/numa-memory-aarch64-ci.json) | Node-0 evidence; not verified multi-node locality or scaling |

Scalar references and runtime feature/OS checks guard AVX2/NEON dispatch.
The [baseline KVM run](BASELINE_X86.md) additionally passes actual CPU execution
under a no-AVX profile with a deliberate AVX SIGILL check, scalar dispatch and
360 successful tests including trained FP32 inference. This is a recorded
hardware-accelerated virtual CPU/OS profile, not a bare-metal Westmere CPU test.
Optional AVX-512/SVE are not promised. Trained Gemma/Qwen/Mistral independent
reference qualification describes its recorded local x86-64 host. Native ARM64
trained-regression evidence now exists separately for the pinned seven-file
corpus. Neither establishes support on arbitrary CPUs, operating systems or
compilers, or repeats the independent reference environment on ARM64.

## Remaining acceptance

Broader model/task quality, broader model/type combinations,
optimized compressed execution, broad per-CPU performance, steady-state thread
scaling/tail latency and multi-node NUMA locality remain open. Deduplicated
weight/slab admission is enforced within and across explicitly joined pools;
see [decoder hosting](DECODER_POOL.md) for limits and qualification. The
[tiny-checkpoint validation-shard evaluation](HELDOUT_QUALITY.md) measures
FP32/Q4_0/Q8_0/BF16 degradation on 128 sampled stories and documents its scope.
Broader stress, dependency/independent audit and API/release review remain open.
[Memory-safety qualification](MEMORY_SAFETY.md) now adds bounded local ASan/Miri
checks, a source-pinned explicit unsafe-boundary author review and new native CI.
[Parser fuzzing](PARSER_FUZZING.md)
now has bounded local and CI AddressSanitizer campaigns, while broader fuzz
targets and safety qualification remain open. The [locked dependency advisory
baseline](DEPENDENCY_AUDIT.md) reports no known vulnerabilities or warnings for
the recorded database and both lockfile hashes; source/unsafe review remains
separate. The implemented registry
still requires ongoing qualification when entries or dispatch policies change. The owner approved Apache-2.0 for the repository on 2026-12-04; external assets
retain their own licenses. Stable API, versioned support policy, publishing and
release artifacts still require completed qualification and governance. See [implementation status](IMPLEMENTATION_STATUS.md)
and [the original roadmap](../ROADMAP.md); this matrix does not close those gates.
