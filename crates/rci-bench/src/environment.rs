use serde::Serialize;
use std::{io::Read, path::Path, process::Command};

#[derive(Debug, Clone, Serialize)]
pub struct BuildInfo {
    pub git_commit: &'static str,
    pub git_dirty: Option<bool>,
    pub source_sha256: &'static str,
    pub rustc_verbose: &'static str,
    pub target: &'static str,
    pub profile: &'static str,
    pub opt_level: &'static str,
    pub encoded_rustflags: &'static str,
    pub debug_assertions: bool,
    pub debug_information: &'static str,
    pub workspace_manifest: &'static str,
    pub profile_environment_overrides: Vec<&'static str>,
}
impl BuildInfo {
    pub fn capture() -> Self {
        Self {
            git_commit: env!("RCI_GIT_COMMIT"),
            git_dirty: env!("RCI_GIT_DIRTY").parse().ok(),
            source_sha256: env!("RCI_SOURCE_SHA256"),
            rustc_verbose: env!("RCI_RUSTC"),
            target: env!("RCI_TARGET"),
            profile: env!("RCI_PROFILE"),
            opt_level: env!("RCI_OPT_LEVEL"),
            encoded_rustflags: env!("RCI_RUSTFLAGS"),
            debug_assertions: cfg!(debug_assertions),
            debug_information: env!("RCI_DEBUG_INFO"),
            workspace_manifest: include_str!("../../../Cargo.toml"),
            profile_environment_overrides: env!("RCI_PROFILE_OVERRIDES")
                .split('\u{1f}')
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Environment {
    pub command: Vec<String>,
    pub current_git_commit: Option<String>,
    pub current_git_dirty: Option<bool>,
    pub linux_distribution: Option<String>,
    pub cpu_identity_details: Option<std::collections::BTreeMap<String, String>>,
    pub cpu_affinity_list: Option<String>,
    pub governor_cpu0: Option<String>,
    pub load_average: Option<String>,
    pub cpu_temperature_celsius: Option<f64>,
    pub ram_speed: Option<String>,
    pub storage_model: Option<String>,
}
fn read(path: &str) -> Option<String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(65_537)
        .read_to_string(&mut text)
        .ok()?;
    (text.len() <= 65_536).then(|| text.trim().to_owned())
}
fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
impl Environment {
    pub fn capture() -> Self {
        Self {
            command: std::env::args().collect(),
            current_git_commit: git(&["rev-parse", "HEAD"]),
            current_git_dirty: git(&["status", "--porcelain", "--untracked-files=normal"])
                .map(|s| !s.is_empty()),
            linux_distribution: read("/etc/os-release"),
            cpu_identity_details: read("/proc/cpuinfo").map(|text| {
                text.split("\n\n")
                    .next()
                    .unwrap_or("")
                    .lines()
                    .filter_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        matches!(
                            key.trim(),
                            "cpu family"
                                | "model"
                                | "stepping"
                                | "microcode"
                                | "CPU implementer"
                                | "CPU part"
                                | "CPU revision"
                        )
                        .then(|| (key.trim().to_owned(), value.trim().to_owned()))
                    })
                    .collect()
            }),
            cpu_affinity_list: read("/proc/self/status").and_then(|s| {
                s.lines().find_map(|line| {
                    line.strip_prefix("Cpus_allowed_list:")
                        .map(|s| s.trim().to_owned())
                })
            }),
            governor_cpu0: read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            load_average: read("/proc/loadavg"),
            cpu_temperature_celsius: None,
            ram_speed: None,
            storage_model: None,
        }
    }
}
