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

The runtime has no worker pool, session lifecycle, cancellation, tokenizer,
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

Next: session lifecycle and a fuller synthetic graph. Model loading remains separate.
