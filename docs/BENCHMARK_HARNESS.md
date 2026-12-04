# FP32 benchmark harness

The harness measures synthetic GEMM/GEMV with checked registry dispatch.
The CLI uses automatic SIMD/scalar selection; `run_with_registry` supports
explicit scalar baselines. See [SIMD_KERNELS.md](SIMD_KERNELS.md).
It does not load models, measure token throughput or compare against llama.cpp.
BENCHMARK_PROTOCOL.md remains the requirement for future inference comparisons.

## JSON command

From the workspace root:

```sh
mkdir -p target/benchmark-reports
cargo run --release -p rci-bench --locked -- gemm --m 32 --k 64 --n 32 > target/benchmark-reports/gemm.json
cargo run --release -p rci-bench --locked -- gemv --m 128 --k 256 > target/benchmark-reports/gemv.json
```

Output is a schema-versioned JSON document. Errors go to stderr with nonzero
exit status. Default warmup is five runs and measurement is ten runs. Options
`--warmup`, `--runs` and `--max-bytes` adjust these settings. Run counts are
bounded to 10,000; measured runs and dimensions must be positive. GEMV requires
N=1, the default for that command. A 128 MiB default budget covers input/output
payload buffers; it excludes allocator overhead, reports, binary and dependencies.
Overflow, invalid counts and budget violations fail before buffer allocation.
Use --release; debug runs are labeled diagnostic and emit a stderr notice.

Input buffers follow a deterministic modular sequence (rci_mod97_v1). Their
SHA-256 includes byte labels a/b, little-endian u64 element counts and
little-endian f32 contents. Matrix dimensions are recorded separately. Output
starts as NaN so verification catches unwritten elements.

One preflight kernel invocation occurs before configured warmup runs and is
reported separately. Independent f64 sums verify every output before warmup
and after measurement. Bounds use an absolute floor of 2e-6 plus
`gamma * sum(abs(a*b))`, where `gamma = (2*K*epsilon_f32)/(1-2*K*epsilon_f32)`.
This is a conservative forward-error check for the scalar FP32 accumulation;
it does not certify model correctness or tight optimized-kernel tolerances.
Nonfinite outputs or mismatches fail the run without emitting a success report.
Reductions too large for this bound are rejected.

Each measured sample times exactly one call including view construction,
registry validation/selection, the kernel, selection-report construction and
output black_box. Allocation of payloads, input initialization, input hashing,
reference verification, configured warmup, metrics capture and JSON writing
are outside that interval. Per-call metadata and dispatch allocations are inside.
There is no adaptive batching or timer-overhead subtraction. Tiny workloads
can be dominated by overhead; zero-duration samples fail explicitly.

The report retains every raw nanosecond sample without exclusions. Statistics
include min, median, max, mean and population standard deviation. FLOP count
is conventionally 2*M*K*N (N=1 for GEMV). Median GFLOP/s equals FLOPs divided
by median nanoseconds. Output checksum and successful runtime kernel-selection
report are included. Threads is one. Model, token count and reference engine
are explicitly null because this is a microkernel workload.

## Build and environment provenance

Reports contain compiled Git revision and dirty-state evidence, runtime source
checkout Git state, compiler verbose version, Cargo target/profile/optimization
and debug settings, encoded Rust flags, workspace manifest and observed
CARGO_PROFILE_* environment overrides. Cargo's PROFILE value may be release
for both release and bench builds; the debug-information field distinguishes
the configured bench profile. Compiler version line breaks are escaped by the
build script. Optional flags may be empty, not inferred from detected CPU SIMD.

A build-time SHA-256 fingerprints sorted workspace paths and contents of all
crate .rs/.toml files plus root Cargo.toml, Cargo.lock, rust-toolchain.toml and
local .cargo/config or config.toml if present. For each file the digest includes
little-endian u64 path length, UTF-8 relative path, u64 content length and bytes.
This identifies a source snapshot even when the tree is dirty. It is not a
binary digest. Third-party source bytes, external Cargo configurations, linker
configuration, global environment and build-machine state are not completely
captured; retain those separately for release qualification. Source tree and
Git changes trigger rebuilds. Git dirty state records the observation made at
build time and can age if only nonbuild files change; runtime Git state is also
shown when the original checkout remains available. Unknown Git data is explicit.

Hardware metadata comes from the registry and lists actual compiled scalar/SIMD
implementations. Process affinity, Linux distribution, CPU identity details
including stepping/microcode when available, cpu0 governor and background load
are recorded before warmup. Affinity/governor are observed, not changed. CPU
thermal data, RAM speed and storage model stay unknown. Process RSS/peak RSS
and page-fault snapshots bracket measured runs; page faults are cumulative and
RSS is not per-buffer accounting. The environment is not pinned or isolated,
so these local results are diagnostic measurements, not stable regression gates.

## Criterion

```sh
cargo bench -p rci-bench --bench scalar --locked
```

Six workloads cover GEMM 8x16x8, 32x64x32, 64x128x64 and GEMV 32x64,
128x256, 512x512. Criterion uses ten samples, a 500 ms warmup and at least a
one-second measurement period per case. It may extend sampling as needed.
Native timings should be collected without concurrent compiler/test workloads.
Criterion's standard artifacts are written under target/criterion. Environment
JSON and verified registry paths are printed outside timed sections; retain
stdout/stderr alongside artifacts for provenance:

```sh
cargo bench -p rci-bench --bench scalar --locked > target/benchmark-reports/criterion.log 2>&1
```

Criterion directly calls the scalar function, with view construction/validation
and black_box observation included. It verifies a registry execution before
benchmarking and verifies final output afterwards. Its timing excludes registry
selection/report overhead, unlike the JSON runner. The Criterion throughput
unit labeled elements is one counted floating-point operation, not a tensor
entry or token. Do not compare the two timing scopes without accounting for
that difference. Criterion and JSON input/checksum generation are shared.

A quick correctness smoke run, also configured in native Linux CI:

```sh
cargo bench -p rci-bench --bench scalar --locked -- --test
```

## Validation status

Seven harness tests cover statistics/outliers, configuration limits, independent
reference verification (including corruption), deterministic hash encoding,
JSON fields and CLI success/failure. The workspace has 78 tests and six
documentation tests. Formatting, Clippy, release build, docs and all-targets
AArch64 cross-compilation pass locally on Rust 1.85.0. All six Criterion smoke
cases and a timed small GEMM run passed. Release GEMM/GEMV JSON reports were
captured under target/benchmark-reports, which is ignored by Git. These are
uncommitted local measurements, not performance claims against another engine.
Native ARM Criterion smoke execution passed for `71f9862`; see the
[sprint review](SPRINT_01_REPORT.md) for subsequent qualification and retained
clean-revision baseline artifacts.

## Request-pool scaling diagnostic

```sh
cargo run --release -p rci-bench --example pool-scaling --locked > target/benchmark-reports/pool-scaling.json
```

This example emits JSON for one, two and four request workers using the same
32-wide, 64-hidden, three-layer synthetic multiplicative feed-forward graph.
Each batch has 16 independent requests. Each worker count has two warmup batches
and five measured batches, with every raw batch duration retained. The report
records median requests/second, compiled source/Git/compiler provenance, environment,
hardware, input SHA-256, verified outputs and actual per-node scalar kernel IDs.
The input digest includes each input's little-endian u64 element count followed
by little-endian FP32 bytes in tensor order; dimensions are specified by the
reported graph configuration.

Pools have a 16-request queue and 2 GiB aggregate reservation budget. Each graph
uses the default 128 MiB per-plan allowance, admitting a full batch conservatively.
Payload initialization and cloning occur before the timer. The measured interval
includes submission/admission, queue waits, worker allocation/execution and
collection of owning results; it excludes pool creation, input setup, output
verification, result drop and pool shutdown. Results are compared exactly to a
direct execution outside timing; this measures concurrency parity, not a second
independent numerical reference. Synthetic-graph tests separately check f64
mathematics. Every batch releases results and verifies zero outstanding reservations.

This command requires a release build. It is diagnostic: worker counts run in
fixed order, CPU affinity/governor are not controlled, thread scaling may be
limited by quotas or scheduling, and there are only five samples per count.
Requests/second here are graph requests, not tokens or model throughput. No
performance gate or acceleration claim follows from this measurement.
