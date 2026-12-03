use crate::{CacheInfo, HardwareInfo, MemoryInfo, NumaNode};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

// Bound virtual-file reads and CPU list expansion, even for corrupt fixtures.
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CPUS: usize = 1_048_576;

fn read(path: impl AsRef<Path>) -> Option<String> {
    let mut data = String::new();
    File::open(path)
        .ok()?
        .take(MAX_FILE_BYTES + 1)
        .read_to_string(&mut data)
        .ok()?;
    (data.len() as u64 <= MAX_FILE_BYTES).then(|| data.trim().to_owned())
}

fn cpu_list(text: &str) -> Option<Vec<u32>> {
    let mut cpus = BTreeSet::new();
    if text.trim().is_empty() {
        return Some(Vec::new());
    }
    for part in text.trim().split(',') {
        let (first, last) = match part.split_once('-') {
            Some((first, last)) => (first.parse::<u32>().ok()?, last.parse::<u32>().ok()?),
            None => {
                let id = part.parse::<u32>().ok()?;
                (id, id)
            }
        };
        let count = u64::from(last)
            .checked_sub(u64::from(first))?
            .checked_add(1)?;
        if count > MAX_CPUS as u64 || cpus.len().checked_add(count as usize)? > MAX_CPUS {
            return None;
        }
        cpus.extend(first..=last);
    }
    Some(cpus.into_iter().collect())
}

fn kib_field(text: &str, key: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        // Node meminfo prefixes each field with `Node <id>`.
        (name.split_whitespace().last()? == key).then_some(value)
    })?;
    let mut fields = value.split_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    if fields.next()? != "kB" || fields.next().is_some() {
        return None;
    }
    kib.checked_mul(1024)
}

fn cache_size(text: &str) -> Option<u64> {
    let (number, multiplier) = if let Some(v) = text.strip_suffix('K') {
        (v, 1024)
    } else if let Some(v) = text.strip_suffix('M') {
        (v, 1024 * 1024)
    } else {
        (text, 1)
    };
    number.parse::<u64>().ok()?.checked_mul(multiplier)
}

fn physical_cores(root: &Path, cpus: &[u32]) -> Option<usize> {
    let mut cores = BTreeSet::new();
    for cpu in cpus {
        let topology = root.join(format!("cpu{cpu}/topology"));
        let package = read(topology.join("physical_package_id"))?
            .parse::<u32>()
            .ok()?;
        let core = read(topology.join("core_id"))?.parse::<u32>().ok()?;
        cores.insert((package, core));
    }
    (!cores.is_empty()).then_some(cores.len())
}

fn caches(root: &Path, cpus: &[u32]) -> Option<Vec<CacheInfo>> {
    let mut result = Vec::new();
    let mut seen = BTreeSet::new();
    for cpu in cpus {
        for entry in std::fs::read_dir(root.join(format!("cpu{cpu}/cache"))).ok()? {
            let entry = entry.ok()?;
            if !entry.file_name().to_str()?.starts_with("index") {
                continue;
            }
            let path = entry.path();
            let level = read(path.join("level"))?.parse::<u32>().ok()?;
            let kind = read(path.join("type"))?;
            let shared_cpu_ids = cpu_list(&read(path.join("shared_cpu_list"))?)?;
            if seen.insert((level, kind.clone(), shared_cpu_ids.clone())) {
                result.push(CacheInfo {
                    level,
                    kind,
                    size_bytes: read(path.join("size")).and_then(|s| cache_size(&s)),
                    shared_cpu_ids,
                });
            }
        }
    }
    result.sort_by(|a, b| {
        (a.level, &a.kind, &a.shared_cpu_ids).cmp(&(b.level, &b.kind, &b.shared_cpu_ids))
    });
    (!result.is_empty()).then_some(result)
}

fn numa_nodes(root: &Path) -> Option<Vec<NumaNode>> {
    let ids = cpu_list(&read(root.join("online"))?)?;
    let nodes: Vec<_> = ids
        .into_iter()
        .map(|id| {
            let path = root.join(format!("node{id}"));
            NumaNode {
                id,
                cpu_ids: read(path.join("cpulist")).and_then(|s| cpu_list(&s)),
                total_memory_bytes: read(path.join("meminfo"))
                    .and_then(|s| kib_field(&s, "MemTotal")),
            }
        })
        .collect();
    (!nodes.is_empty()).then_some(nodes)
}

pub(crate) fn populate(info: &mut HardwareInfo) {
    let root = Path::new("/sys/devices/system/cpu");
    if let Some(cpus) = read(root.join("online"))
        .and_then(|s| cpu_list(&s))
        .filter(|v| !v.is_empty())
    {
        info.online_logical_cpus = Some(cpus.len());
        info.online_physical_cores = physical_cores(root, &cpus);
        info.caches = caches(root, &cpus);
    }
    info.kernel_release = read("/proc/sys/kernel/osrelease");
    if let Some(text) = read("/proc/meminfo") {
        info.memory = MemoryInfo {
            host_total_bytes: kib_field(&text, "MemTotal"),
            host_available_bytes: kib_field(&text, "MemAvailable"),
        };
    }
    info.numa_nodes = numa_nodes(Path::new("/sys/devices/system/node"));
    if info.model.is_none() {
        info.model = read("/proc/cpuinfo").and_then(|s| {
            s.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "model name" && !value.trim().is_empty())
                    .then(|| value.trim().to_owned())
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_ranges_are_sorted_unique_and_allow_memory_only_nodes() {
        assert_eq!(cpu_list("4-6,0,5,2"), Some(vec![0, 2, 4, 5, 6]));
        assert_eq!(cpu_list("\n"), Some(vec![]));
    }

    #[test]
    fn malformed_or_unbounded_cpu_lists_are_rejected() {
        for input in [
            "3-1",
            "-1",
            "a",
            "1,",
            "1-2-3",
            "0-4294967295",
            "4294967296",
        ] {
            assert!(cpu_list(input).is_none(), "{input}");
        }
    }

    #[test]
    fn memory_units_and_missing_values_are_not_guessed() {
        let text = "MemTotal: 123 kB\nMemFree: 5 kB\n";
        assert_eq!(kib_field(text, "MemTotal"), Some(123 * 1024));
        assert_eq!(kib_field(text, "MemAvailable"), None);
        assert_eq!(
            kib_field("Node 2 MemTotal: 42 kB", "MemTotal"),
            Some(42 * 1024)
        );
        for value in ["1 MB", "-1 kB", "18446744073709551615 kB", "1 kB extra"] {
            assert_eq!(kib_field(&format!("MemTotal: {value}"), "MemTotal"), None);
        }
    }

    #[test]
    fn cache_units_use_checked_arithmetic() {
        assert_eq!(cache_size("32K"), Some(32 * 1024));
        assert_eq!(cache_size("2M"), Some(2 * 1024 * 1024));
        assert_eq!(cache_size("64"), Some(64));
        assert_eq!(cache_size("18446744073709551615M"), None);
        assert_eq!(cache_size("unknown"), None);
    }

    #[test]
    fn missing_topology_is_unknown() {
        let absent = Path::new("/nonexistent-rci-hardware-fixture");
        assert_eq!(physical_cores(absent, &[0]), None);
        assert!(numa_nodes(absent).is_none());
        assert!(caches(absent, &[0]).is_none());
    }
}
