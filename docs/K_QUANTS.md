# K-quant storage and scalar compute (Q2_K–Q6_K)

`rci-quant` retains GGML K-quant super-blocks and decodes one super-block at a
time; no full-model FP32 expansion, allocation in the compute path, SIMD or
threads are involved. This closes the M10 format gap for the five standard
256-value K-quant layouts. It is **not** a checkpoint qualification: no trained
K-quant artifact is pinned or measured (see [Not covered](#not-covered)).

The layouts follow the pinned ggml revision recorded in
`crates/rci-quant/tests/fixtures/provenance.json`
(`59b716523f1ba73be12a9f0f51eb4c072b7fa523`, `ggml/src/ggml-common.h` and
`ggml/src/ggml-quants.c`), not a re-derivation from a description.

## Layouts

All five formats store 256 values per super-block and are 256-element aligned in
GGUF; every matrix row width must therefore be a multiple of 256.

| `QuantFormat` | GGUF type | Bytes | Fields (byte offsets) | Value form |
|---|---|---|---|---|
| `Q2K` | 10 | 84 | `scales[16]` 0–16, `qs[64]` 16–80, `d` 80, `dmin` 82 | `d·(sc & 0xF)·q2 − dmin·(sc >> 4)` per 16-value sub-block |
| `Q3K` | 11 | 110 | `hmask[32]` 0–32, `qs[64]` 32–96, packed scales 96–108, `d` 108 | `d·(sc − 32)·(q2 − 4·¬h)` per 16-value sub-block |
| `Q4K` | 12 | 144 | `d` 0, `dmin` 2, `scales[12]` 4–16, `qs[128]` 16–144 | `d·sc·q4 − dmin·min` per 32-value sub-block |
| `Q5K` | 13 | 176 | `d` 0, `dmin` 2, `scales[12]` 4–16, `qh[32]` 16–48, `qs[128]` 48–176 | as Q4_K with a fifth high bit from `qh` |
| `Q6K` | 14 | 210 | `ql[128]` 0–128, `qh[64]` 128–192, `scales[16]` (int8) 192–208, `d` 208 | `d·sc·(q6 − 32)` per 16-value sub-block |

`Q3K`, `Q4K`, `Q5K` and `Q6K` pack their 6-bit scales exactly as ggml does
(`get_scale_min_k4` and the 12-byte `aux` unpacking), and `Q6K` uses signed
8-bit scales. Decoding reproduces ggml's arithmetic order — the scale multiply
and the minimum subtraction are separate operations — so decoded values are
bit-identical to the reference, not merely close.

## Storage and compute contract

- `QuantFormat::from_gguf_type_id` accepts 10–14 and rejects unassigned or
  unimplemented ids (including every IQ variant) with `UnsupportedType`.
- `QuantMatrix::new` validates the row width against 256, the exact buffer
  length, and the finiteness of every FP16 scale/min field (`d` and `dmin` where
  present) before any read. A non-finite super-block reports
  `NonFiniteScale { block }`.
- `decode_row`, `embedding`, `dot_row`, `gemv` and `gemm` share one decode path
  and one stack buffer of 256 FP32 values. Accumulation order is increasing
  column order with separate multiply/add in FP32, identical to the Q4_0/Q8_0
  contract in [QUANTIZED_KERNELS.md](QUANTIZED_KERNELS.md).
- The dense GGUF loader (`load_llama`/`load_arch`, shared by the Llama, Qwen2,
  explicit-Mistral and Gemma 3 adapters) admits these type ids for
  two-dimensional matrices only, keeps the bytes compressed, charges the
  compressed length to the admission budget, and leaves rank-one norms F32.
  `load_llama_f32` still rejects them.

## Provenance and fixtures

`scripts/generate_quant_fixtures.py` builds a small shared library from the
pinned ggml revision containing only `ggml-quants.c` plus a link-only FP16
lookup-table stub. Every dequantizer converts scales with ggml's own software
`GGML_FP16_TO_FP32`, so the reference values do not depend on the stub.
`provenance.json` records the revision, library SHA-256, the generation command,
the scale/min encodings and a SHA-256 for every fixture file.

Fixtures `q2_k`…`q6_k` each contain four super-blocks whose `d` (and `dmin`
where the format has one) values cover zero, a positive value, a negative value
and a subnormal `dmin`. Regenerating
the older `q4_0`, `q8_0` and `bf16` fixtures from the same pinned library
reproduces them byte-for-byte, which is the check that the reduced reference
build is faithful on the previously qualified formats.

## Evidence

- `crates/rci-quant/tests/k_quants.rs` (5 tests): descriptors and type ids,
  bit-exact decode of every fixture both as one 1024-wide row and as four
  256-wide rows, fused dot/GEMV/GEMM and embedding parity against the expanded
  reference, rejection of a non-finite `d` or `dmin` at each offset, length and
  index errors that leave caller output untouched, and rejection of unassigned
  ids.
- `crates/rci-gguf/tests/parser.rs` (`k_quant_ranges_use_complete_256_element_super_blocks_per_row`)
  checks ids 10–14, byte lengths, the 256-element alignment rule and that ids
  15/16/19/20/29 stay unsupported.
- `crates/rci-runtime/tests/llama_loader.rs`
  (`k_quant_gguf_matrices_execute_and_match_expanded_fp32_weights`) loads a
  synthetic model whose 256-wide attention and FFN projections are stored as
  each K-quant format, checks retained bytes are smaller than the expanded twin,
  rejects `load_llama_f32`, and requires identical decoder logits across two
  incremental steps. Companion test
  `k_quant_malformed_rows_and_nonfinite_superblock_scales_reject` covers a
  non-aligned row and non-finite `d`/`dmin`.
- Mutation controls: shifting the `Q3K` packed-scale field one position makes
  the two fixture tests fail; removing the K-quant ids from the loader preflight
  makes the execution test fail with `Unsupported(... Q2K ...)`.

## Not covered

- No trained K-quant checkpoint is loaded. The four adapters execute synthetic
  graphs only, so no cross-format greedy-continuation parity against an expanded
  FP32 reference is claimed. That M10 exit criterion needs pinned real artifacts.
- No quantizer (float → K-quant) is implemented; fixtures are synthetic blocks.
- No optimized kernels: K-quants use the same scalar decode path as the other
  formats (that work belongs to M11).
- IQ variants, K-quant rows that are not multiples of 256, non-finite super-block
  scales and any K-quant tensor used as a rank-one norm remain rejected.
