//! CPU discovery without executing optional SIMD instructions.
//!
//! CPUID advertisement, runtime usability and compile-time target features are
//! separate facts. None of them establishes that an optimized kernel exists.
//! Linux memory and topology describe the host view; they are not container
//! memory limits or a guarantee that memory admission will succeed.

#![deny(unsafe_code)]

pub mod affinity;
mod features;
#[cfg(target_os = "linux")]
mod linux;

use serde::Serialize;

/// Architecture supported by the discovery layer, independent of kernel support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    X86_64,
    Aarch64,
    Unknown,
}

/// Feature evidence. Unknown evidence is serialized as `null`, not `false`.
#[derive(Debug, Clone, Serialize)]
pub struct CpuFeature {
    pub name: &'static str,
    /// Raw CPUID on x86. Unknown on ARM, where OS capability bits are used.
    pub hardware_advertised: Option<bool>,
    /// Rust runtime detection, including required OS state enablement.
    pub process_usable: Option<bool>,
    /// Whether this feature was enabled globally for this compiled crate.
    /// This does not indicate that a specialized kernel was compiled or selected.
    pub enabled_at_compile_time: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MemoryInfo {
    pub host_total_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NumaNode {
    pub id: u32,
    pub cpu_ids: Option<Vec<u32>>,
    pub total_memory_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheInfo {
    pub level: u32,
    pub kind: String,
    pub size_bytes: Option<u64>,
    pub shared_cpu_ids: Vec<u32>,
}

/// Best-effort snapshot. Unavailable observations remain `None`.
#[derive(Debug, Clone, Serialize)]
pub struct HardwareInfo {
    pub schema_version: u32,
    pub architecture: Architecture,
    pub os: &'static str,
    pub kernel_release: Option<String>,
    pub vendor: Option<String>,
    pub model: Option<String>,
    /// CPUs online in the Linux sysfs host view.
    pub online_logical_cpus: Option<usize>,
    /// Distinct package/core IDs for online CPUs; unknown if any ID is missing.
    pub online_physical_cores: Option<usize>,
    /// Rust's process parallelism estimate, considering affinity/quotas where supported.
    pub available_parallelism: Option<usize>,
    pub features: Vec<CpuFeature>,
    pub memory: MemoryInfo,
    /// `None` means topology unavailable; an empty CPU list can be a memory-only node.
    pub numa_nodes: Option<Vec<NumaNode>>,
    pub caches: Option<Vec<CacheInfo>>,
    /// Explicitly empty until actual kernel implementations register themselves.
    pub compiled_kernels: Vec<String>,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        let (vendor, model, features) = features::detect();
        let mut info = Self {
            schema_version: 1,
            architecture: if cfg!(target_arch = "x86_64") {
                Architecture::X86_64
            } else if cfg!(target_arch = "aarch64") {
                Architecture::Aarch64
            } else {
                Architecture::Unknown
            },
            os: std::env::consts::OS,
            kernel_release: None,
            vendor,
            model,
            online_logical_cpus: None,
            online_physical_cores: None,
            available_parallelism: std::thread::available_parallelism().ok().map(usize::from),
            features,
            memory: MemoryInfo::default(),
            numa_nodes: None,
            caches: None,
            compiled_kernels: Vec::new(),
        };
        #[cfg(target_os = "linux")]
        linux::populate(&mut info);
        info
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_snapshot_serializes_without_claiming_kernels() {
        let info = HardwareInfo::detect();
        let json = serde_json::to_value(&info).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert!(info.compiled_kernels.is_empty());
        assert!(info.available_parallelism.is_none_or(|n| n > 0));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(info.architecture, Architecture::X86_64);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(info.architecture, Architecture::Aarch64);
    }

    #[test]
    fn unknown_is_distinct_from_unsupported() {
        let feature = CpuFeature {
            name: "test",
            hardware_advertised: None,
            process_usable: Some(false),
            enabled_at_compile_time: false,
        };
        let json = serde_json::to_value(feature).unwrap();
        assert!(json["hardware_advertised"].is_null());
        assert_eq!(json["process_usable"], false);
    }
}
