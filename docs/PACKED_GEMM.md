# Packed SIMD GEMM

Contiguous FP32 GEMM now has a second AVX2/NEON candidate. It packs B into
64-depth panels, reusing each panel across four-row microkernels. AVX2 processes
16 columns and NEON eight columns per tile. Increasing-K accumulation and
separate FP32 multiply/add preserve the original GEMM arithmetic; no FMA or
approximate arithmetic is introduced. Partial tiles use bounded padding and copy
only valid output elements. Empty dimensions and invalid requests retain checked
entry-point behavior.

Automatic dispatch requires usable CPU/OS features and M>=8, K>=64, N>=16.
Smaller shapes retain the original SIMD candidate; unsupported layouts retain
scalar fallback. These conservative gates are not universal CPU tuning rules.
`simd::run` remains an explicit original-SIMD baseline; `simd::run_packed` checks
shape, layout and features independently of registry selection. The public
kernel descriptor now exposes `minimum_dimensions` and `stack_payload_bytes`.
Adding these fields affects external struct literals in this provisional API.

Packing uses no heap payload and no caller workspace. Explicit stack arrays are
4,352 bytes on AVX2 and 2,176 bytes on NEON, excluding compiler frames/spills.
These stack bytes are reported separately from decoder heap-payload admission.
Weights are repacked on every invocation; there is no persistent packed-weight
cache or multithreaded GEMM in this implementation.

## Correctness

Five new tests cover 693 combinations of zero, partial and panel-boundary shapes,
offset slices and output guards, IEEE special values, validation before writes,
dispatch boundaries and scalar-reference comparisons. Direct original, packed
and automatically selected outputs match bitwise on the finite benchmark inputs.
NaN tests compare classification where payload propagation is unspecified.
The optional FP32 and compressed checkpoint regressions also pass. Local checks
passed 284 workspace tests/doctests with the two optional checkpoint tests run
separately, strict Clippy, AArch64 cross-compilation and warning-free docs.

## Local microbenchmark

The raw [x86-64 report](qualification/packed-gemm-x86_64.json) records the AMD EPYC
Linux host, complete build/source hash, deterministic input hashes, 10 warmups and
50 samples per mode. Mode order alternates. Direct entry timings include checked
view construction and per-call packing; automatic timings additionally include
registry selection/reporting. Allocations for inputs/outputs, verification and
serialization are outside the timer. This shared host has no affinity or fixed
frequency controls. Ratios compare original SIMD to packed SIMD, not scalar or
external BLAS. No general speedup follows from one host.

| M,K,N | Original ns | Packed ns | Automatic ns | Original/packed | Automatic kernel |
|---|---:|---:|---:|---:|---|
| 1,64,64 | 440 | 1,180 | 590 | 0.37× | `avx2.f32.gemm` |
| 3,64,16 | 350 | 450 | 500 | 0.78× | `avx2.f32.gemm` |
| 4,64,16 | 430 | 490 | 570 | 0.88× | `avx2.f32.gemm` |
| 4,64,64 | 1,330 | 1,460 | 1,490 | 0.91× | `avx2.f32.gemm` |
| 7,64,64 | 2,350 | 1,820 | 2,500 | 1.29× | `avx2.f32.gemm` |
| 8,63,64 | 2,650 | 1,910 | 2,800 | 1.39× | `avx2.f32.gemm` |
| 8,64,16 | 720 | 600 | 740 | 1.20× | `avx2.f32.gemm_packed` |
| 8,64,64 | 2,670 | 1,940 | 2,090 | 1.38× | `avx2.f32.gemm_packed` |
| 16,64,64 | 5,090 | 2,980 | 3,100 | 1.71× | `avx2.f32.gemm_packed` |
| 32,64,172 | 33,240 | 13,525 | 13,720 | 2.46× | `avx2.f32.gemm_packed` |
| 64,172,64 | 80,825 | 24,455 | 24,320 | 3.31× | `avx2.f32.gemm_packed` |
| 128,64,512 | 1,087,120 | 140,730 | 138,650 | 7.72× | `avx2.f32.gemm_packed` |
| 31,65,33 | 6,480 | 4,600 | 4,760 | 1.41× | `avx2.f32.gemm_packed` |
| 64,128,64 | 50,100 | 17,765 | 17,690 | 2.82× | `avx2.f32.gemm_packed` |
| 64,512,512 | 4,170,630 | 590,740 | 576,785 | 7.06× | `avx2.f32.gemm_packed` |

`profile_packed` performs one separate diagnostic invocation with per-panel
clocks around B packing and compute (including tile staging/copies). Its phase
numbers are retained in each case. Clock overhead perturbs those diagnostics;
they are not an additive decomposition of the normal latency samples.

## Real-model before/after

The baseline report's source hash was reconstructed from commit `f4c70d5` and
matches exactly, although its build occurred before that commit (hence the older
HEAD/dirty metadata). Both runs use the same FP32 stories260K model, token-ID
prompts, context and heap-payload budgets. All 512 last-position logits in each
case are identical before/after. The latest report also records selected kernel
IDs and maximum explicit kernel stack payload. Model loading is outside timing;
each sample resets and prefills the decoder. Two warmups precede ten measured
samples per case. Runs are sequential on a shared host, not paired randomized
trials, so the ratios are observations with uncontrolled system variation.

| Tokens | Chunk | Attention | Before ms | After ms | Before/after |
|---:|---:|---|---:|---:|---:|
| 16 | 16 | reference | 1.314 | 1.028 | 1.28× |
| 16 | 16 | online | 1.064 | 0.774 | 1.38× |
| 16 | 16 | online-blocks16 | 1.001 | 0.742 | 1.35× |
| 64 | 64 | reference | 9.055 | 7.698 | 1.18× |
| 64 | 16 | reference | 9.589 | 8.227 | 1.17× |
| 64 | 64 | online | 5.206 | 3.884 | 1.34× |
| 64 | 16 | online | 5.476 | 4.439 | 1.23× |
| 64 | 64 | online-blocks16 | 4.964 | 3.793 | 1.31× |
| 64 | 16 | online-blocks16 | 5.481 | 4.454 | 1.23× |
| 128 | 128 | reference | 29.006 | 26.044 | 1.11× |
| 128 | 16 | reference | 30.129 | 27.505 | 1.10× |
| 128 | 128 | online | 13.580 | 10.768 | 1.26× |
| 128 | 16 | online | 14.802 | 12.456 | 1.19× |
| 128 | 128 | online-blocks16 | 13.287 | 10.802 | 1.23× |
| 128 | 16 | online-blocks16 | 15.136 | 12.827 | 1.18× |

Raw evidence:
- [Previous implementation](qualification/stories260k-packed-gemm-baseline.json)
- [Packed dispatch](qualification/stories260k-packed-gemm-prefill.json)
- [Pinned optimized llama.cpp comparison](qualification/stories260k-packed-gemm-reference.json)

The reference revision is `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.
Every prompt token is evaluated in each reference timing sample; probability and
next-token checks pass for every Rust case. Reference server prompt-evaluation
scope retains last-position logits, while Rust materializes all chunk logits.
The report includes those scope differences, binary/library hashes and flags;
the timings are not identical end-to-end workloads. This tiny checkpoint is not
representative model-quality or production-throughput qualification.

## Reproduction and remaining qualification

```sh
cargo test --workspace --locked
cargo run --release -p rci-bench --example compare-packed-gemm --locked > packed-gemm.json
cargo run --release -p rci-bench --example prefill-model --locked -- /path/stories260K.gguf > prefill.json
python3 scripts/compare_prefill.py --rust-report prefill.json \
  --model /path/stories260K.gguf --reference-source /path/pinned-llama.cpp \
  --server /path/llama-server --work-dir /tmp/packed-reference --output reference.json
```

CI runs the microbenchmark on native x86-64 and ARM64 and uploads raw reports.
First native correctness/performance runs are retained below. Broader
CPUs/shapes, stable controlled regression tracking, retained
weight packing and whole-model thread scaling remain open. Correctness and
cross-compilation alone do not establish performance acceptance.

## Native CI measurements

Commit `ae34c5e` passed both native jobs in run `47301080029`. Retained reports
from the [Xeon 6975P-C](qualification/packed-gemm-x86_64-ci.json) and
[ARM64 runner](qualification/packed-gemm-aarch64-ci.json) have the same source
hash as the local packed report. The ARM report does not identify the processor
model; it establishes a named runner/architecture observation, not a fully
identified ARM CPU qualification. Subsequent CI artifacts include `lscpu` output
to improve attribution. Git dirty flags in these original CI reports reflect
shell creation of the untracked output file before Cargo's build script ran;
source hashes match the committed source exactly. Subsequent workflow outputs
are written outside the checkout to avoid this ambiguity.

| M,K,N (selected packed) | Xeon original/packed | ARM64 original/packed |
|---|---:|---:|
| 8,64,16 | 1.38× | 1.18× |
| 8,64,64 | 1.46× | 1.23× |
| 16,64,64 | 1.63× | 1.41× |
| 32,64,172 | 2.18× | 1.49× |
| 64,172,64 | 1.79× | 1.57× |
| 128,64,512 | 3.09× | 3.16× |
| 31,65,33 | 1.57× | 1.30× |
| 64,128,64 | 1.73× | 1.58× |
| 64,512,512 | 3.42× | 3.28× |

All outputs passed exact verification on both runners. These are single shared
CI host runs with 50 samples per mode, not controlled regression thresholds or
whole-model ARM measurements. Tiny M=1 packing was slower on both machines;
automatic fallback avoided it. Broader shape/CPU qualification remains open.

A subsequent native run `47302044097` for `16eed35` passed both architectures and
retained matching [Neoverse-N2 lscpu identification](qualification/packed-gemm-neoverse-n2-cpu.json)
and [kernel measurements](qualification/packed-gemm-neoverse-n2.json) from the
same job. This supplies attributed ARM evidence; it does not retrospectively
identify the earlier runner's processor. Its source hash includes the subsequent
shared-weight implementation, and the GEMM implementation is unchanged.
Packed/original comparison on all nine selected shapes gave original/packed
ratios of 1.18–3.27× on that identified ARM host.
