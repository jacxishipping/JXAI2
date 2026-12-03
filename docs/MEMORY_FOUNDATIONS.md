# Memory foundations

`rci-memory` supplies bounded file storage, aligned scratch bytes, a monotonic
arena, process metrics and advisory memory admission. It is not yet integrated
with model loading or kernel dispatch. There is no KV-cache allocator, global
allocator instrumentation, NUMA placement, memory locking or cancellation.

## File storage

`OwnedFile::read(&mut file, max_bytes)` safely reads a regular file from byte
zero into owned bytes. It checks file size and addressability before fallible
allocation, rejects premature EOF and detects extra bytes after the expected
length. The owned result survives source changes or deletion. Concurrent source
changes can still produce inconsistent content; use immutable input when a
consistent model snapshot is needed. This path allocates the entire file.

`MappedFile::map(&file, max_bytes, preload)` creates a read-only file mapping.
This function is unsafe: the caller must keep the backing file unmodified and
untruncated for the mapping's entire lifetime, including all borrowed slices.
A read-only handle, private mapping or filesystem permissions alone do not prove
this condition. Dropping the original file handle is permitted once mapped.
Empty files produce empty storage without a zero-length mmap system call.

Only the mapping module relaxes the library's unsafe-code prohibition. Its one
unsafe block forwards the immutable-backing contract to memmap2; bounds and
page alignment are provided by that library, and no mutable or typed references
are exposed. Safe ordinary reads should be used when the mapping contract cannot
be established. Tests exercise mapping only with private temporary files whose
contents remain unchanged until mappings are dropped.

Preload requests memmap2's populate option (MAP_POPULATE on Linux). This is a
best-effort prefault/read-ahead hint, with no residency guarantee or memory lock.
File-size limits bound mapped address space or owned payload bytes; they do not
predict RSS. A successful mapping may still encounter I/O/resource failures on
later page access. Both storage types expose checked range access and shared
byte slices. Turning GGUF offsets into platform-sized ranges and interpreting
typed weights remain future loader work.

## Workspace and arena

`AlignedWorkspace::new(bytes, alignment, max_allocation_bytes)` allocates zeroed
bytes with a power-of-two starting alignment. It uses safe Vec over-allocation
and a subslice, with no manual allocator or pointer dereferences. The limit
includes alignment minus one padding bytes; backing_bytes reports initialized
backing length, excluding allocator capacity/metadata. Alignment applies to the
first byte, including for empty workspaces. Allocation and arithmetic failures
return MemoryError. Operating-system overcommit or process termination cannot
be converted into a recoverable Rust allocation error.

The workspace exposes byte slices only. Typed f32 reinterpretation is not
implemented; alignment alone is insufficient to define a typed ownership API.

`workspace.arena()` borrows the workspace exclusively. `allocate(bytes,
alignment)` splits off aligned disjoint slices without further allocation.
Multiple returned slices may coexist and remain valid if the arena object is
dropped. Failed requests leave the cursor unchanged. Used bytes include padding;
new arenas preserve existing contents. There is no reset operation while
allocations live: drop the arena and let all allocations' borrows end before
reusing the workspace. A compile-fail documentation test checks this constraint.

The crate's runnable documentation example demonstrates estimates and two
simultaneous arena allocations. Use `cargo doc -p rci-memory --open` locally
to browse the API.

## Estimates and metrics

MemoryPlan takes caller-provided estimates for weights, workspace, KV cache,
activations and overhead. MemoryEstimate checks the sum and adds a margin in
basis points (1000 means 10%), rounded up. The supported range is zero through
10000 basis points. Total-size overflow is an error.

`estimate.admit(configured_limit, available_bytes)` checks against the smaller
known budget; both unknown is an error. A successful Admission is an estimate
check, not a reservation. The caller must account for existing allocations,
container/cgroup constraints and concurrent requests before choosing budgets.
Host MemAvailable alone does not enforce a container memory limit. Mapped weight
bytes and resident weight bytes may differ. No estimate is presented as an exact
RAM forecast.

MemoryMetrics::capture reads Linux process VmRSS, VmHWM and cumulative minor/
major page-fault counts from procfs. Values remain unknown on missing or
restricted procfs, malformed fields or unsupported platforms. This snapshot is
best effort and is not atomic across files; RSS is not allocator accounting.
Workspace backing length and arena consumption are separate local counters.

## Verification and unsafe review status

Fourteen memory tests cover mapping bytes/preload/empty files/handle lifetime,
owned reads and limits, power-of-two alignments and zero-length workspaces,
allocation failure, simultaneous arena borrows, padding, exhaustion, estimate
rounding/overflow, and process metric parsing. The existing workspace suite and
four documentation tests (including one compile-fail example) pass on Linux
x86-64 with Rust 1.85.0. Formatting, strict Clippy, release build, warning-free
docs and all-targets AArch64 cross-compilation pass.

The mapping unsafe block was reviewed during implementation against memmap2's
caller contract. Independent unsafe-code review is still pending before release
qualification. Miri is unavailable for the pinned stable 1.85.0 toolchain;
sanitizer runs were not performed. The foundation commit 640beb0 subsequently
passed native x86-64 and AArch64 CI. Unavailable checks are not passing checks.
The byte workspace/arena contain no unsafe code. Dependencies are locked:
memmap2 0.9.12 (declared Rust minimum 1.65) and development-only tempfile 3.15.0
(minimum 1.63), both verified with the project's Rust 1.85 toolchain.

```sh
cargo test -p rci-memory --locked
```
