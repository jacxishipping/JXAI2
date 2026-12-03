# Initial runtime core

`rci-tensor::OwnedTensor<T>` owns contiguous scalar storage and exposes the
existing checked immutable/mutable views. Native types supported by the sealed
`TensorElement` trait are accepted; runtime plans currently use FP32 exclusively.
Construct from a Vec with `from_vec(shape, data, max_bytes)` or allocate initialized
storage with `filled(shape, value, max_bytes)`. Exact element count is required.
Rank-zero scalars and empty dimensions retain the existing tensor contracts.

The byte limit includes the Vec's retained capacity, which can exceed its length.
Oversized supplied capacity is rejected without silently shrinking it. Allocation
checks logical bytes before fallible payload reservation and rechecks capacity
before initialization. Shape and length remain private; mutable slice access can
change values but cannot invalidate metadata. Strong SIMD alignment is not
promised. No unsafe code or new external dependency was introduced.

## Sequential plans

`rci-runtime::ExecutionPlan::new` takes ordered input shapes, nodes, output IDs
and limits. Input IDs are `0..input_count`; node N produces ID `input_count+N`.
IDs are scoped to their plan. Each node may reference inputs and preceding nodes
only. This single-assignment representation rejects forward/self references and
cycles without a scheduler. Inputs can be shared by multiple operations.
Output IDs may repeat or refer to original inputs without copying payloads.
Empty plans and empty output lists are valid.

Available operators match all seven built-in scalar operations:

| Operator | Input shapes | Inferred output |
| --- | --- | --- |
| Add / Multiply | Two equal `[N]` vectors | `[N]` |
| Scale | `[N]` and embedded factor | `[N]` |
| Dot | Two equal `[N]` vectors | Rank-zero scalar |
| GEMM | `[M,K]`, `[K,N]` | `[M,N]` |
| GEMV | `[M,K]`, `[K]` | `[M]` |
| RMSNorm | Two equal `[N]` vectors, finite positive epsilon | `[N]` |

Compilation validates operand counts/references, infers shapes, checks storage
arithmetic, validates outputs and bounds planned buffer storage before payload
allocation. Rank and numerical behavior match the scalar kernel contracts;
nonfinite inputs/factors remain allowed as documented there. Empty reductions
produce zero. Scalar Dot results are stored as an owning rank-zero FP32 tensor.

`plan.execute(&inputs, &registry)` checks every supplied owning tensor's shape
and actual capacity against the plan before running nodes. It then constructs
owning buffer slots for that execution and executes each operation through the registry in
declaration order. Reports identify the implementations that actually completed.
No input is mutated. An error drops private partial results; no partial execution
is returned. Results are deterministic on the same kernel/build with identical
inputs, subject to the documented FP32 behavior; cross-platform bit identity is
not promised.

`Execution` owns intermediate buffer slots and borrows its input array. `output(index)`
returns a shared reference whose lifetime is bounded by the execution. Rust
prevents mutation or destruction of borrowed input storage while results are
live. Each call uses fresh intermediates, so a plan may be rerun without retaining
previous execution state. The execution does not borrow the plan or registry.

## Resource scope and current limits

Defaults allow at most 4,096 tensors, 4,096 nodes and 128 MiB of retained FP32
payload. The output-ID count is also bounded by the tensor limit. Compilation
budgets logical input bytes plus planned slot bytes after reuse. The diagnostic
`logical_payload_bytes()` still sums every logical result before reuse and may
exceed that budget. At execution, actual input and slot capacities count; a plan
that fits logically can fail with oversized input Vec capacity or allocation
rounding. Checks do not reserve RAM.

## Lifetime analysis and buffer reuse

`plan.memory_plan()` exposes computed tensor lifetimes, assigned slots, shapes,
logical bytes before reuse, and planned payload after reuse. Each computed
value is live from its producing node through its last consuming node. Results
with no consumers are live through their producing node. Selected outputs are
pinned through the execution end, including repeated output IDs. Inputs are
externally owned and are never reusable scratch buffers.

Planning visits nodes in declaration order and chooses the first compatible
slot whose former value's final consumer is strictly earlier than the current
node. Compatibility requires identical shape, including rank; equal byte size
alone is insufficient. This deterministic greedy policy is conservative and
is not an optimal memory planner. It retains slots of obsolete shapes rather
than reallocating them, so planned storage may exceed the minimum live payload.

At execution, the output slot is temporarily taken out of the slot table while
its operands are borrowed. A node never reuses a slot containing one of its own
operands, even on their final use. Kernels overwrite every logical output;
reused storage is not zeroed between nodes. Dot explicitly writes its returned
scalar into the rank-zero output slot. No raw pointer or unsafe aliasing is
involved. Slots allocate lazily and remain allocated until execution drop;
values whose lifetimes ended may be overwritten and are not externally exposed.
Only selected outputs and per-node reports escape execution.

For example, 100 Scale nodes on a four-element FP32 input have 1,616 logical
bytes before reuse. The chain requires two alternating 16-byte intermediate
slots plus its 16-byte read-only input: 48 planned and retained payload bytes.
A 48-byte budget passes; 47 bytes fails at compilation. Adjacent nodes use
distinct slots because the current operand must remain readable while the
output is written. This is a storage reduction, not a measured speedup claim.

No in-place write, dead-node elimination or reuse across executions is implemented.
Payload budgets exclude metadata, reports, allocator overhead, registry storage
and any other live executions. Metadata counts are bounded; this is not a process
RSS or concurrency admission guarantee. Payload allocation is fallible; ordinary
metadata/report allocations follow Rust allocation behavior.

The runtime has no cancellation, tokenizer,
architecture registry, attention, KV cache or model-loading path. M1 is partially
implemented; a complete synthetic transformer graph remains a later acceptance
criterion. This projection/residual graph exercises the initial execution slice:

```sh
cargo run -p rci-runtime --example synthetic-plan --locked
```

Expected outputs: residual `[8, 12]`, squared norm `[208]`, 52 retained payload
bytes and four reported scalar implementations. The inputs account for 24 bytes;
three vector intermediates and one scalar account for another 28.

## Verification

Four ownership tests cover native types, scalar/empty shapes, exact lengths,
retained capacity, mutation through checked views, allocation limits and byte
overflow. Seventeen runtime tests cover all seven operations, branching/shared
inputs, repeated executions, reports, invalid references/arity/shapes/epsilon,
input validation, payload and metadata limits, actual capacity preflight, output
sharing, empty reductions and result-storage overflow. Reuse coverage includes
100-node budget-bound chains, output pinning, repeated/late consumers, exact-shape
compatibility and zero-byte slots. One generated test checks 100 deterministic
40-node DAGs against an independent interpreter that stores all logical results,
runs each plan twice and checks disjoint lifetimes within every shared slot.
Executable docs demonstrate
plan construction, while compile-fail docs cover owner-view and execution-output
lifetimes. Native ARM execution of this M1 slice awaits its next push/CI run.

Next: tokenizer/model interfaces and the
remaining operators for a complete synthetic transformer graph.

## Session lifecycle

`plan.create_session(&registry)` creates a synchronous session in `Idle` state,
borrowing the immutable plan and registry. `session.run(Vec<OwnedTensor<f32>>)`
consumes the run's inputs and invokes the same validated execution implementation
as direct `plan.execute`. Successful runs enter `Completed` and expose outputs,
reports and retained-payload bytes through read-only accessors. Input passthrough
outputs refer to the session-owned input tensors; computed outputs refer to its
owned reusable slots. There are no self-referential borrows or payload copies.

Every new run releases the previous run's inputs, slots and reports first.
Validation or execution errors enter `Failed` and retain no supplied inputs,
partial results or previous outputs. The error is returned to the caller rather
than stored in the session. A failed session may run again directly or reset.
Numerical nonfinite values retain the scalar contracts and do not automatically
mark a run failed. Empty plans may complete with zero outputs.

`reset()` releases all per-run payloads, reports and container capacity and
returns to `Idle`; repeated resets are valid. Drop releases the same owned state
automatically. The plan and registry remain external shared resources. Sessions
do not preserve scratch buffers across runs. This conservative reset contract
avoids stale request data; it does not promise zeroization of deallocated memory.
Output references borrow the session, so Rust prevents reset/rerun/drop while
those references remain in use.

Independent sessions may share the same immutable plan and registry. Native
thread tests exercise separate sessions on four threads; each kernel still
executes on one calling thread. No internal worker pool, asynchronous run,
cancellation, KV state or model inference session is implemented. Payload budgets
apply per execution and exclude other sessions and metadata/report overhead.

Eight session tests cover run/reset/drop behavior, 200 changing-input runs,
failed shape/count/capacity validation, clearing previous success on failure,
recovery, passthrough/duplicate outputs, direct-execution parity, independent
sessions/threads and reused slots with pinned outputs. Two additional doctests
cover the public API and reject reset while an output is borrowed.

## Explicit worker policy

`WorkerConfig::new(count)` validates the worker request. The current synchronous
backend accepts exactly one worker, running on the calling thread. Zero and
multiple workers return `RuntimeError::UnsupportedWorkerCount`; there is no
silent fallback or automatic CPU-count selection. The count is private, so
callers cannot construct an unchecked configuration.

`plan.execute_with_config(inputs, registry, config)` and
`plan.create_session_with_config(registry, config)` select the explicit policy.
Existing execute/create_session methods use the same one-worker default.
`worker_config()` on an execution or session reports that policy; reset preserves
it. No internal threads, nested parallelism, affinity or NUMA placement are
introduced. Independent caller-managed sessions can still run concurrently.
A separate request-level pool is documented below. A diagnostic scaling
command is described in [the benchmark guide](BENCHMARK_HARNESS.md).

## Larger synthetic feed-forward graph

```sh
cargo run -p rci-runtime --example synthetic-feed-forward --locked
```

This fixture builds three layers at width four and hidden width six. Each layer
computes weighted RMSNorm, two GEMV projections, their elementwise product, a
down projection and a residual addition. A final Dot computes squared norm.
Normalization and projection weights are shared across layers; the original
input, final residual and scalar norm are selected outputs. This is synthetic
multiplicative gating with no SiLU, attention, RoPE, KV state or model loader.
It does not qualify a complete transformer or any model architecture.

The example uses one explicit worker, executes 19 nodes, prints every actual
scalar implementation and resets its session. It reports 684 logical payload
bytes before reuse and 444 planned bytes in inputs/seven reusable slots. Reset
returns to Idle with zero retained payload. The residual is approximately
`[-0.14326325, -0.04610340, 0.2930153, -0.1801599]` and squared norm `0.14096543`.
These are numerical/storage examples, not throughput measurements.

Two integration tests validate worker requests/default parity and the synthetic
graph across four widths, three hidden widths and three depths (36 combinations,
up to eight layers). Independent f64 mathematics checks outputs with absolute
plus relative tolerance `2e-5 * (1 + abs(expected))`. Each graph also verifies
per-node scalar/threading reports, planned versus actual retained capacity,
unchanged passthrough input, direct/session parity and reset behavior.

## Bounded request worker pool

`WorkerPool::new(PoolConfig { workers, queue_capacity, max_payload_bytes })` creates a fixed set of
named threads and a bounded FIFO request channel. Supported limits are 1–64
workers and 1–1024 waiting requests. Queue access is serialized; execution runs
outside the queue lock. Request completion order is unspecified. Within each
request, declaration-order operators and scalar kernels remain single-threaded.
This is request-level concurrency, not parallel GEMM or graph-node scheduling.
Direct/session `WorkerConfig` therefore still accepts only one calling-thread
worker. The pool creates no nested pools and does not infer CPU availability.

`try_submit(Arc<ExecutionPlan>, Arc<KernelRegistry>, Vec<OwnedTensor<f32>>)` moves
inputs into a request and returns a `JobHandle`. Input count, shapes and retained
capacity are validated before queueing. Full queues return `QueueFull`
immediately, dropping that rejected request's inputs. Active work is bounded
by the worker count; queue slots count waiting requests. Completed results are
outside the queue-count bound but remain inside the payload budget.

Admission atomically reserves the entire per-plan `max_payload_bytes` allowance
against the pool's aggregate budget before queueing. A request that cannot obtain
that allowance returns `PayloadBudgetExceeded`. Using the full plan allowance
conservatively covers slot allocation rounding and excess input capacity. Choose
per-plan limits deliberately: a default 128 MiB plan reserves 128 MiB even for a
small graph. This may reject work that a tighter plan could admit.

Success shrinks the reservation to the result's actual input/slot Vec capacities.
The result keeps that reservation until it drops, including while buffered in an
unobserved handle or retained after pool shutdown. Queue rejection, failed work,
unwinding panics and abandoned result handles release their reservations.
`pool.reserved_payload_bytes()` reports current reserved bytes, not RSS. Atomic
checked addition prevents concurrent over-admission; zero budgets accept only
requests with zero plan allowance. There is no blocking admission or fairness
promise among concurrent submitters.

The budget excludes thread stacks, plan/registry data, metadata/reports, allocator
overhead, OS memory and input buffers still owned outside the pool. It also
does not reserve physical RAM or guarantee allocation success. Inputs must be
constructed before submission, so their initial allocations cannot be governed
by this pool's admission check. Other pools have independent budgets.

`job.wait()` returns `OwnedExecution`, which owns input tensors and computed slots
and exposes outputs/reports/capacity without borrowing a plan or registry. Shared
resource Arcs are retained while a request runs. Duplicate output IDs share
storage. Dropping a job handle abandons result observation, not execution; the
worker finishes and releases an unobserved result. Invalid execution returns a
structured `PoolError::Execution` without exposing partial state. Unwinding
request panics become `WorkerPanicked` and the worker can process another request.
The normal panic hook may still log. Abort builds and allocation aborts cannot
be recovered by catch_unwind.

Dropping the pool disconnects submission, drains accepted work and joins every
worker. This can block until requests finish; there is no timeout or cancellation.
Thread-spawn failure cleans up workers already created. Finished results and
handles remain usable after the pool drops. No unsafe code or external thread
runtime dependency was introduced.

```sh
cargo run -p rci-runtime --example pooled-requests --locked
```

The example submits four three-layer synthetic graphs to two workers and observes
their owning results after pool shutdown. Every result has 19 scalar-node reports,
444 retained payload bytes and squared norm near 0.14096543. It does not measure
throughput or establish thread-scaling speedup.

Thirteen pool tests cover configuration limits, parity with direct execution at
one/two/four workers, reverse-order result observation, failure isolation,
abandoned handles, result/resource lifetimes and repeated pool teardown. Private
barrier-controlled tests verify concurrent work and nonblocking queue saturation,
drain/join behavior and panic recovery. Admission tests cover retained result
charges, shrink/release, queue rejection rollback, input validation, zero budgets
and atomic admission from 16 simultaneous contenders. Native ARM execution of this pool awaits
push/CI; affinity, NUMA placement and performance qualification remain pending.
