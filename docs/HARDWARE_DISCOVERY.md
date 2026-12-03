# Hardware discovery

Run the inspector from the workspace root:

```sh
cargo run -p rci-hardware --example inspect-hardware --locked
```

It emits a versioned JSON document to stdout. The library entry point is
`rci_hardware::HardwareInfo::detect()`. Discovery is best effort: unavailable or
unreadable observations become JSON null. No model or kernel is executed by this standalone inspector.

| Field | Meaning |
| --- | --- |
| architecture | x86_64, aarch64, or unknown |
| vendor / model | x86 CPUID identity; Linux model-name fallback when available |
| hardware_advertised | Raw x86 CPUID bit, independent of OS state; null on ARM |
| process_usable | Rust runtime feature detection, including OS enablement |
| enabled_at_compile_time | Target feature enabled globally for this crate |
| compiled_kernels | Empty in standalone hardware discovery; KernelRegistry fills this from compiled implementations |
| online_logical_cpus | Number of CPU IDs in Linux sysfs online list |
| online_physical_cores | Distinct package/core pairs for online CPUs |
| available_parallelism | Rust process parallelism estimate; may reflect affinity or quotas |
| memory | Host total and available bytes from Linux meminfo |
| numa_nodes | Online node IDs with CPU lists and node total memory |
| caches | Cache level/type, size and sharing, deduplicated across online CPUs |

Each feature carries its own three evidence fields. The initial x86 inventory
is SSE2, AVX, AVX2, FMA and AVX-512F. The ARM inventory is NEON, SVE and SVE2.
The list is intentionally limited: it does not establish support for AMX or
all AVX-512 extensions. SVE vector length is not queried yet. ARM OS capability
detection does not expose raw hardware advertisement, so that field stays null.

`enabled_at_compile_time` does not establish that an optimized implementation
exists or was selected. Runtime detection can assume features enabled globally
by compiler flags. Use the baseline build without `target-cpu=native` or global
optional feature flags for portable binaries. No dispatch decisions should be
made from raw CPUID advertisement alone.

CPU identity and feature detection sample the executing CPU. Topology and
memory are separate host snapshots that may race CPU hotplug or resource
changes. They are not a guarantee of uniform features on heterogeneous CPUs.
Memory values do not include cgroup memory limits or establish allocation
admission. Available memory is read from MemAvailable; MemFree is never used
as a substitute. Physical-core counts remain unknown if any online CPU has
missing or negative topology IDs. Restricted procfs/sysfs can leave whole
sections unknown. Non-Linux topology and memory are currently unknown.

Virtual-file reads and CPU-list expansion are bounded. Invalid units, numeric
overflow and malformed ranges are rejected. Tests cover these cases, unknown
serialization and a live report smoke check. Native x86-64 validation passed;
AArch64 cross-compilation passed. The foundation commit 640beb0 also passed
[native x86-64 and ARM CI](https://github.com/jacxishipping/JXAI2/actions/runs/47176179393).
