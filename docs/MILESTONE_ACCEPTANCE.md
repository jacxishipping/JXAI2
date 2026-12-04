# Roadmap acceptance review

Review date: 2026-12-04. The requirements below come from the original
[roadmap](../ROADMAP.md), with [test-plan](../TEST_PLAN.md) release checks retained
as additional qualification inputs. This review distinguishes implemented and
evidenced technical exits from accepted version tags or stable publication.
It does not expand each milestone into arbitrary additional models/CPUs, and it
does not treat future work mentioned in historical slice reports as proof that
the original criterion is unmet.

The earlier review-stage Rust/native-checkpoint snapshot was
`1bc68e859d009b614d72c647b76b6bcda6931df3`, Rust run `47428508166` (four successful
jobs). Memory-safety run `47422767356` at its Rust-source-equivalent predecessor
`7a06950195ec0ad59d59e89c831d812b3eb908f0` passed all four jobs. Those are exact
snapshots, not automatic acceptance of later edits. Historical JSON reports
remain attributed to their own recorded source/binary/model/tool identities.

**Accepted release:** `v1.0.0`, source commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`. All original M0–M9 exits are accepted
for the explicit supported source SDK, with the conditional/unsupported scopes
below retained. [Publication evidence](qualification/v1.0.0-release.json) records
the verified published assets. The release qualification tarball retains full
exact-source CI/artifacts/review and the AT-001–025 acceptance mapping.

The final candidate passed Rust `47434817385` (both default and both trained
native jobs), safety `47434817513` (two ASan, Miri, TSan), baseline CPU
`47434817617`, API `47434817466`, advisory `47434817583`, parser fuzz
`47434817464`, performance screen `47434817534` and source reproduction
`47434817441`. Workflow success is not a performance pass for its 17 inconclusive
x86 cases; the source-review disposition preserves that distinction.

## M0: foundation

Accepted source foundation tag: `v0.1.0-foundation`, peeled commit
`ea1cbb0ed8b4c5af18ffe2923a258878657b7686`. This was not a crates.io or stable SDK
release. The [sprint report](SPRINT_01_REPORT.md) retains the demonstration,
clean-checkout test results, baselines and limitations.

| Original exit | Evidence |
|---|---|
| Workspace builds on both architectures | Native CI, including the current observed snapshot above |
| Actual hardware discovery | `rci-hardware` inspector; [hardware contracts](HARDWARE_DISCOVERY.md) and committed CPU reports |
| Scalar numerical correctness | `rci-kernels/tests/scalar.rs`; f64 reference sweep |
| Malformed GGUF rejection | `rci-gguf/tests/parser.rs`; later [bounded parser fuzz campaigns](PARSER_FUZZING.md) supplement fixtures |
| Benchmark build/machine metadata | `rci-bench` runner; [retained foundation baselines](baselines/18000ca) |

## M1: runtime core

The four technical exits are evidenced. No v0.2.0 release/tag is inferred.

| Original exit | Evidence |
|---|---|
| Synthetic transformer executes | `synthetic-transformer` demo and `rci-runtime/tests/transformer.rs`; [report](SYNTHETIC_TRANSFORMER.md) |
| Deterministic within stated tolerances | Independent token-oriented f64 decoder across MHA/GQA/MQA, widths/depths and causal-prefix tests; documented `3e-5 * (1 + abs(reference))` bound |
| Planner rejects invalid lifetimes/bounds | `tests/execution.rs`: invalid references/shapes, late consumers, pinned outputs, exact-shape slots, generated DAGs against non-reusing interpreter |
| Session create/reset/drop releases request state | `tests/session.rs`: lifecycle, replacement, failure cleanup/recovery, independent sessions and native threads |

## M2: first complete inference

The four technical exits are evidenced for the explicit stories260K FP32 path.
Broader tokenizer/family support is not a prerequisite invented for this milestone.

| Original exit | Evidence |
|---|---|
| One named checkpoint/type loads | Exact `stories260k-f32` catalogue identity; `llama_loader`/`registry_checkpoints` tests |
| Finite prefill logits | `llama_checkpoint` regression and [FP32 reference report](LLAMA_QUALIFICATION.md) |
| Defined reference greedy checks | Three prompts, sixteen IDs each, all 512 probabilities against pinned llama.cpp; tolerance documented in the report |
| Actionable unsupported errors | Strict loader metadata/tensor/type/budget preflight in `tests/llama_loader.rs` and explicit adapter-policy errors in `tests/registry.rs` |

The demonstration is `registered-generate`/`llama-text`; raw IDs and qualified
original-Llama text are distinct documented paths. M2 does not promise arbitrary
Llama conversions, chat behavior or other architectures.

## M3: SIMD

Mandatory AVX2/NEON implementations and their workload evidence exist. The
[KVM baseline CPU/OS run](BASELINE_X86.md) passed native CPU execution under a
configured no-AVX profile, required actual SIGILL on an isolated AVX instruction
and ran the static default workspace plus trained FP32 regression: 360 passed,
zero failed, nine large-file ignores. This is hardware-accelerated virtual CPU
qualification, not a bare-metal historical processor or performance measurement.

| Original exit | Evidence and remaining qualification |
|---|---|
| Every optimized kernel matches scalar | `tests/simd.rs` and `tests/packed_gemm.rs`: native AVX2/NEON differential, tails, offset/guard and numerical-bound checks |
| Baseline binaries run without advanced instructions | [KVM run `47428508232`](qualification/baseline-x86-native-ci.json): actual AVX trap, scalar automatic dispatch and all compiled default test executables plus trained FP32 regression pass |
| Dispatch never selects unavailable/OS-disabled features | Registry eligibility/fallback tests; independent runtime usability checks at safe SIMD entry points; native dispatch reports |
| Results per CPU/workload | [SIMD report](SIMD_KERNELS.md), [packed GEMM](PACKED_GEMM.md), named x86/Neoverse-N2/ARM reports |

AVX-512/SVE variants were optional where compiler/hardware allow. They are not
implemented or claimed in the support matrix; the production compiler is pinned
to 1.85. Feature discovery is not evidence of a compiled kernel. Hardware with
those features still uses qualified AVX2/NEON/scalar paths. The accepted native ARM
profile reports SVE/SVE2 process usability and the x86
profile reports usable AVX-512. Existing NEON/AVX2/scalar paths were exercised on
those capable hosts; optional SVE/AVX-512 implementations remain absent.

## M4: quantization

The four technical exits are evidenced for the declared formats/checkpoints.
The measured Q4 degradation is disclosed, not hidden behind a post hoc threshold.

| Original exit | Evidence |
|---|---|
| Trusted decoded fixtures | `rci-quant/tests/reference.rs`, pinned source/fixture provenance, exact Q4_0/Q8_0 block bytes and decoded values |
| No full-model FP32 expansion | Retained compressed matrices in strict loaders/decoder; `quantized_decoder` and `llama_loader` tests, weight/payload reports |
| Output and task-quality degradation measured | Pinned logits/greedy comparisons; [128-story validation-shard evaluation](HELDOUT_QUALITY.md), 32,439 targets per FP32/Q4/Q8/BF16 format with paired uncertainty |
| Unsupported variants explicitly rejected | Quant descriptors and GGUF/loader rejection tests; [support matrix](SUPPORT_MATRIX.md) |

The quality report is prefix/context-256 teacher-forced perplexity for one tiny
checkpoint family, with tokenizer-training overlap disclosed. It is not full
validation-shard loss or general downstream task/model quality. Broader quality
work remains a support-expansion task, not a retroactive replacement of this
milestone's explicit measured-degradation exit.

## M5: prefill optimization

The five technical exits have named workload evidence. These are scoped
observations, not a universal speedup or equivalence of every reference scope.

| Original exit | Evidence |
|---|---|
| Correct across prompt lengths | `tests/prefill.rs`, `tests/incremental_decoder.rs`, `tests/blocked_decoder.rs`, online/sliding attention tests; full versus chunked/step execution |
| Avoid unnecessary full attention scores | Tiled online softmax and block-backed online attention, bounded scratch tests; [online attention](ONLINE_ATTENTION.md) |
| Reproducible prefill suite | `prefill-model`, source/input/model hashes, raw samples/settings; [chunked prefill](CHUNKED_PREFILL.md) |
| Improvement over initial baseline | [Packed-GEMM report](PACKED_GEMM.md): reconstructed baseline/new source fingerprints, identical named model inputs/settings, fifteen measured cases with recorded improvement |
| Pinned optimized llama.cpp comparison | `stories260k-packed-gemm-reference.json` and prefill reference reports; exact reference revision/settings and final-probability/greedy checks |

The reference usually retains final prompt logits while Rust materializes chunk
logits. Reports disclose that scope difference. Packing is per-call stack work,
not a persistent packed-weight cache; shape thresholds are qualified choices.

## M6: memory and concurrency

The unconditional exits have evidence. Multi-node placement is **conditional and
unverified**, because all retained available hosts expose one NUMA node. It is
neither a positive multi-node pass nor justification for an unsupported locality claim.

| Original exit | Evidence |
|---|---|
| Memory observable | Retained/peak payload, mapping/RSS/page-fault observations and pool charged private/shared statistics; [memory foundations](MEMORY_FOUNDATIONS.md) |
| Controlled resource errors | Loader/decoder/pool exact-cap and below-cap tests; queue/block/cache exhaustion, rollback and ownership-preserving rejection |
| Concurrent sessions independent | Session/pool/decoder-pool tests, exact direct logits; [80 trained shared-admission cases per native host](qualification/shared-admission-native-ci.json) |
| Multi-node placement when available | Real syscall/read-back/fresh-page probes on both ABIs in [NUMA report](NUMA_MEMORY.md); all observed nodes are node 0. Actual multi-node behavior remains unqualified |
| Scaling and concurrent tails reported | [Decoder hosting](DECODER_POOL.md), FP32/Q4/Q8 eight-sequence 1/2/4-worker reports with p50/p95/p99 and exact output checks |

The reported concurrency experiment is closed-batch, not a steady-state arrival
SLA. Batching is bounded formation/length bucketing, not fused execution. CPU
affinity and future-page memory policy do not relocate existing weights/KV.
Those limitations bound support rather than being silently considered implemented.

## M7: compatibility

The three technical exits are evidenced for the four explicit adapters and seven
exact artifacts. This is not acceptance of every family variant or tokenizer.

| Original exit | Evidence |
|---|---|
| Explicit checkpoints and mappings per architecture | [Schema-2 catalogue](compatibility.json); strict Llama/Qwen2/Mistral-SWA/Gemma3 loaders, each loader's mapping tests and independent reference documents |
| Decoder/numerical tests per supported type | F32/Q4_0/Q8_0/BF16 fixtures, synthetic mixed-weight tests and the seven-artifact/eight-harness native regressions |
| Unsupported combinations documented/rejected | [Support matrix](SUPPORT_MATRIX.md); strict architecture/type/window/rotary/bias/softcap/tokenizer validation tests |

The [registry guide](COMPATIBILITY_REGISTRY.md) documents immutable identity
wrappers and policy provenance. Mistral/Gemma accept raw IDs only. Retained
quantized compute is scalar with FP32 activations; there is no advertised
optimized quantized-activation kernel. Actual training context is not inferred
from the file-declared context metadata.

## M8: qualification — accepted

| Original work/exit | Current evidence or action |
|---|---|
| Native x86-64/ARM validation; RC CI | Both native default and trained-checkpoint suites pass at the exact snapshot above. Accepted release `bac7968` passed all four native jobs in run `47434817385` |
| Correctness/parser fuzz/stress | Workspace fixtures/property/concurrency tests and bounded local/CI [parser ASan campaigns](PARSER_FUZZING.md); these are finite campaigns, not proof over all inputs |
| Memory/concurrency qualification | Shared-admission native evidence, failure/cancellation/ownership tests and both native sanitizer jobs |
| Reproducible benchmarks/CPP comparisons | Named kernel/prefill/concurrency reports listed in M3/M5/M6 |
| Performance regression tracking | [Native same-host tracking](PERFORMANCE_TRACKING.md), retained reports and explicit investigation/inconclusive outcomes; candidate ARM: 45 no-regression-observed cases; x86: 28 such cases and 17 retained inconclusive noise cases. Explicit source-review disposition is in the release qualification bundle; no blanket performance pass is claimed |
| Unsafe audit | [Focused author review](MEMORY_SAFETY.md), complete explicit local production-site inventory, Miri and native ASan evidence. Not an independent or complete dependency audit |
| API review/docs | [Recorded interface/semantic review](API_REVIEW.md), both-target all-crate snapshots and CI gate; context-provenance defect corrected in schema 2; integration guide/versioning policy. Freeze activated by accepted `v1.0.0` publication |
| No known critical defects | No critical finding reported by these bounded checks/review. This is not an exhaustive safety proof or automatic release approval |
| Support matrix | [Implemented/qualified profiles and known limitations](SUPPORT_MATRIX.md) |

No multi-node host qualification is retained; the M6 exit is conditional on
availability. Baseline x86 execution is now evidenced by the KVM profile above. The
[selected intermediate comparison](CHECKPOINT_INTERMEDIATES.md) checks two actual
internal tensors for each of the seven exact artifacts against the pinned
upstream GGUF reader/dequantizer plus independent FP64 norm mathematics. All
16,896 values pass locally and on both native architectures in run `47422767036`;
the [native index](qualification/checkpoint-intermediates-native-ci.json) retains
separate reports, CPU identities and complete logs. It is selected
intermediate evidence, not a complete layer trace or a replacement for the
existing full-output/continuation reports. A subsequent local extension verifies
actual GGUF v3 headers, reset-to-zero cache lengths and exact repeat full-logit
equality for all seven artifacts; both native hosts passed this extension in the
accepted release run `47434817385`.

A separate local [ThreadSanitizer campaign](MEMORY_SAFETY.md#threadsanitizer-scope)
passes 37 native pool/decoder/block tests with rebuilt instrumented std. Native
CI run `47419574806` subsequently passed the same 37 checks plus both ASan jobs
and Miri. The pinned compiler explicitly
rejects UBSan's `undefined` option; the diagnostic is retained as an unsupported
check, not passing undefined-behavior coverage.

## M9: stable library — accepted

| Original work/exit | Current evidence or action |
|---|---|
| Stable public API/freeze | Accepted 1.0.0 source API; [API review](API_REVIEW.md), all 26 unchanged target/crate snapshots and published exact-source qualification establish the freeze |
| API documentation | Warning-denying generated Rustdoc, SDK guide compiled as a doctest; versioned API HTML is published in the accepted `v1.0.0` release asset |
| Support configurations and limitations | Matrix/catalogue plus adapter/quality/memory/concurrency documents; [version 1 support contract](SUPPORT_POLICY.md) defines distribution, maintenance and limitations, effective for accepted `v1.0.0` publication |
| Semantic versioning policy | [API policy](API_POLICY.md), including source API versus ABI, exhaustive enums/struct fields, MSRV and independent JSON schema |
| Examples/integration guide | Working native examples and compile-checked [SDK guide](INTEGRATION_GUIDE.md) |
| Artifacts/reproducible instructions | [Verified source packaging/rebuild procedure](RELEASE_REPRODUCTION.md) and CI are implemented; candidate `bac7968` passed source reproduction `47434817441`; archive/manifest/API HTML/qualification/checksums are published and independently downloaded/verified |
| Release qualification complete | All eight exact-source workflows passed; API freeze and verified publication complete at `v1.0.0`, commit `bac7968`; Apache-2.0 approved separately |

The owner approved Apache-2.0 on 2026-12-04. The root license text and all package
metadata record that decision. `publish = false` remains intentional for
source-only distribution. No external model data is bundled or relicensed.
Individual registry crates are not published; versioned source/API/qualification
assets are. The original roadmap is accepted for this explicit supported scope,
with conditional multi-node and optional ISA limitations preserved.
