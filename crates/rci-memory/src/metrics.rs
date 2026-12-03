/// Best-effort process snapshot, independent of workspace allocator accounting.
/// Linux RSS/peak values come from procfs; unsupported/missing values are unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryMetrics {
    pub resident_bytes: Option<u64>,
    pub peak_resident_bytes: Option<u64>,
    pub minor_page_faults: Option<u64>,
    pub major_page_faults: Option<u64>,
}
impl MemoryMetrics {
    pub fn capture() -> Self {
        #[cfg(target_os = "linux")]
        {
            let status = read_small("/proc/self/status");
            let stat = read_small("/proc/self/stat");
            parse(status.as_deref(), stat.as_deref())
        }
        #[cfg(not(target_os = "linux"))]
        Self::default()
    }
}

#[cfg(target_os = "linux")]
fn read_small(path: &str) -> Option<String> {
    use std::io::Read;
    let mut s = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(65_537)
        .read_to_string(&mut s)
        .ok()?;
    (s.len() <= 65_536).then_some(s)
}

#[cfg(any(target_os = "linux", test))]
fn parse(status: Option<&str>, stat: Option<&str>) -> MemoryMetrics {
    let kib = |key: &str| -> Option<u64> {
        let line = status?.lines().find_map(|line| line.strip_prefix(key))?;
        let mut fields = line.split_whitespace();
        let n = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" || fields.next().is_some() {
            return None;
        }
        n.checked_mul(1024)
    };
    // comm may contain spaces and ')'; fields after the last ')' begin at field 3.
    let fields: Vec<_> = stat
        .and_then(|s| s.rsplit_once(')'))
        .map(|(_, s)| s.split_whitespace().collect())
        .unwrap_or_default();
    MemoryMetrics {
        resident_bytes: kib("VmRSS:"),
        peak_resident_bytes: kib("VmHWM:"),
        minor_page_faults: fields.get(7).and_then(|s| s.parse().ok()),
        major_page_faults: fields.get(9).and_then(|s| s.parse().ok()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proc_metrics_parse_units_and_parenthesized_names() {
        let m = parse(
            Some("VmRSS: 12 kB\nVmHWM: 20 kB\n"),
            Some("5 (name ) with spaces) R 1 2 3 4 5 6 7 8 9 10"),
        );
        assert_eq!(m.resident_bytes, Some(12 * 1024));
        assert_eq!(m.peak_resident_bytes, Some(20 * 1024));
        assert_eq!(m.minor_page_faults, Some(7));
        assert_eq!(m.major_page_faults, Some(9));
    }
    #[test]
    fn unknown_and_malformed_metrics_stay_unknown() {
        assert_eq!(parse(None, None), MemoryMetrics::default());
        for value in ["1 MB", "-1 kB", "18446744073709551615 kB", "1 kB extra"] {
            assert_eq!(
                parse(Some(&format!("VmRSS: {value}")), Some("broken")).resident_bytes,
                None
            );
        }
    }
}
