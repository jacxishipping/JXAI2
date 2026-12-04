//! Optional Linux current-thread memory policy and bounded first-touch probes.
//! Policies govern future page faults, not already resident allocator/model
//! buffers. Direct policy errors after a set may leave policy changed: use a
//! dedicated thread, as WorkerPool startup does. No page migration is exposed.
use std::{collections::BTreeSet, fmt, io};
pub const MAX_NUMA_NODES: u32 = 4096;
const MAX_PROBE_PAGES: usize = 256;
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum NumaPolicy {
    #[default]
    Inherit,
    Default,
    Bind(Vec<u32>),
    Preferred(u32),
    Interleave(Vec<u32>),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicySnapshot {
    /// Kernel mode including any flags; unknown inherited modes stay raw.
    pub raw_mode: i32,
    pub nodes: Vec<u32>,
}
#[derive(Debug, Clone)]
pub struct NumaObservation {
    pub requested: NumaPolicy,
    pub allowed_nodes: Option<Vec<u32>>,
    pub observed_policy: Option<PolicySnapshot>,
    /// Inherit remains usable if optional observation is denied/unavailable.
    pub observation_error: Option<String>,
}
#[derive(Debug, Clone)]
pub struct PagePlacementProbe {
    pub page_size: usize,
    pub mapped_bytes: usize,
    pub node_ids: Vec<u32>,
    pub policy: PolicySnapshot,
    pub allowed_nodes: Vec<u32>,
}
#[derive(Debug)]
pub enum NumaError {
    UnsupportedPlatform,
    InvalidNodes,
    NodeNotAllowed {
        node: u32,
    },
    ProbeLimit,
    InvalidObservedNode {
        node: i32,
    },
    Os {
        operation: &'static str,
        source: io::Error,
    },
    Verification {
        expected: PolicySnapshot,
        observed: PolicySnapshot,
    },
}
impl fmt::Display for NumaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => write!(f, "NUMA memory policy is supported only on Linux"),
            Self::InvalidNodes => write!(
                f,
                "NUMA nodes must be distinct, nonempty where required and below {MAX_NUMA_NODES}"
            ),
            Self::NodeNotAllowed { node } => {
                write!(f, "NUMA memory node {node} is not allowed for this thread")
            }
            Self::ProbeLimit => write!(
                f,
                "NUMA probe requires 1..=256 pages within its explicit byte limit and 16 MiB cap"
            ),
            Self::InvalidObservedNode { node } => {
                write!(f, "kernel returned invalid NUMA page node {node}")
            }
            Self::Os { operation, source } => write!(f, "{operation}: {source}"),
            Self::Verification { expected, observed } => write!(
                f,
                "NUMA policy verification expected {expected:?}, observed {observed:?}"
            ),
        }
    }
}
impl std::error::Error for NumaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Os { source, .. } = self {
            Some(source)
        } else {
            None
        }
    }
}
impl NumaPolicy {
    /// Validate requests without syscalls or changing any thread policy.
    pub fn validate(&self) -> Result<(), NumaError> {
        self.nodes().map(|_| ())
    }
    fn nodes(&self) -> Result<Vec<u32>, NumaError> {
        let nodes = match self {
            Self::Inherit | Self::Default => return Ok(Vec::new()),
            Self::Preferred(node) => std::slice::from_ref(node),
            Self::Bind(nodes) | Self::Interleave(nodes) => nodes.as_slice(),
        };
        if nodes.is_empty()
            || nodes.len() > MAX_NUMA_NODES as usize
            || nodes.iter().any(|&n| n >= MAX_NUMA_NODES)
        {
            return Err(NumaError::InvalidNodes);
        }
        let sorted: BTreeSet<_> = nodes.iter().copied().collect();
        if sorted.len() != nodes.len() {
            return Err(NumaError::InvalidNodes);
        }
        Ok(sorted.into_iter().collect())
    }
    /// Inherit does not set policy and records observation failures explicitly.
    /// Explicit policies require allowed-node validation and exact read-back.
    /// This affects only the caller and subsequently created child threads.
    pub fn apply_current_thread(&self) -> Result<NumaObservation, NumaError> {
        let nodes = self.nodes()?;
        if matches!(self, Self::Inherit) {
            let allowed = allowed_nodes();
            let observed = current_policy();
            let errors = allowed
                .as_ref()
                .err()
                .map(ToString::to_string)
                .into_iter()
                .chain(observed.as_ref().err().map(ToString::to_string))
                .collect::<Vec<_>>();
            return Ok(NumaObservation {
                requested: self.clone(),
                allowed_nodes: allowed.ok(),
                observed_policy: observed.ok(),
                observation_error: (!errors.is_empty()).then(|| errors.join("; ")),
            });
        }
        #[cfg(target_os = "linux")]
        {
            linux::apply(self, nodes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = nodes;
            Err(NumaError::UnsupportedPlatform)
        }
    }
}
pub fn allowed_nodes() -> Result<Vec<u32>, NumaError> {
    #[cfg(target_os = "linux")]
    {
        linux::allowed()
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(NumaError::UnsupportedPlatform)
    }
}
pub fn current_policy() -> Result<PolicySnapshot, NumaError> {
    #[cfg(target_os = "linux")]
    {
        linux::snapshot()
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(NumaError::UnsupportedPlatform)
    }
}
/// Map fresh anonymous pages, write once per base page, query each sampled
/// address's actual node and unmap before returning. This does not inspect or
/// move existing caller allocations. Samples are point-in-time observations.
pub fn probe_current_thread(pages: usize, max_bytes: u64) -> Result<PagePlacementProbe, NumaError> {
    if pages == 0 || pages > MAX_PROBE_PAGES {
        return Err(NumaError::ProbeLimit);
    }
    #[cfg(target_os = "linux")]
    {
        linux::probe(pages, max_bytes)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = max_bytes;
        Err(NumaError::UnsupportedPlatform)
    }
}
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod linux {
    use super::*;
    type Word = libc::c_ulong;
    const WORD_BITS: usize = std::mem::size_of::<Word>() * 8;
    const WORDS: usize = MAX_NUMA_NODES as usize / WORD_BITS;
    // Linux UAPI linux/mempolicy.h: MEMS_ALLOWED=1<<2, NODE=1<<0,
    // ADDR=1<<1. libc exposes modes but not these query flags.
    const MEMS_ALLOWED: Word = 4;
    const NODE_AND_ADDR: Word = 3;
    fn os(operation: &'static str) -> NumaError {
        NumaError::Os {
            operation,
            source: io::Error::last_os_error(),
        }
    }
    fn decode(mask: &[Word; WORDS]) -> Vec<u32> {
        (0..MAX_NUMA_NODES)
            .filter(|&n| mask[n as usize / WORD_BITS] & (1 << (n as usize % WORD_BITS)) != 0)
            .collect()
    }
    fn encode(nodes: &[u32]) -> [Word; WORDS] {
        let mut mask = [0; WORDS];
        for &node in nodes {
            mask[node as usize / WORD_BITS] |= 1 << (node as usize % WORD_BITS);
        }
        mask
    }
    pub(super) fn allowed() -> Result<Vec<u32>, NumaError> {
        let mut mask = [0; WORDS];
        // SAFETY: Linux SYS_get_mempolicy ABI, pointer-sized arguments and
        // current thread only. The initialized aligned unsigned-long array has
        // exactly MAX_NUMA_NODES bits; that count is word-aligned. MEMS_ALLOWED
        // ignores mode/address, supplied as null. The synchronous kernel call
        // may write only this exclusively borrowed mask. No pointers escape.
        let result = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                std::ptr::null_mut::<libc::c_int>(),
                mask.as_mut_ptr(),
                Word::from(MAX_NUMA_NODES),
                std::ptr::null::<libc::c_void>(),
                MEMS_ALLOWED,
            )
        };
        if result < 0 {
            return Err(os("get_mempolicy allowed nodes"));
        }
        Ok(decode(&mask))
    }
    pub(super) fn snapshot() -> Result<PolicySnapshot, NumaError> {
        let mut mode: libc::c_int = 0;
        let mut mask = [0; WORDS];
        // SAFETY: Same bounded aligned nodemask contract as allowed(). mode is
        // an exclusive initialized C int. Flags zero select the calling thread
        // and require a null address. Outputs live throughout this synchronous
        // call; no input/output aliases or foreign-owned storage are used.
        let result = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &mut mode as *mut libc::c_int,
                mask.as_mut_ptr(),
                Word::from(MAX_NUMA_NODES),
                std::ptr::null::<libc::c_void>(),
                0 as Word,
            )
        };
        if result < 0 {
            return Err(os("get_mempolicy current policy"));
        }
        Ok(PolicySnapshot {
            raw_mode: mode,
            nodes: decode(&mask),
        })
    }
    pub(super) fn apply(
        policy: &NumaPolicy,
        nodes: Vec<u32>,
    ) -> Result<NumaObservation, NumaError> {
        let allowed = allowed()?;
        for &node in &nodes {
            if !allowed.contains(&node) {
                return Err(NumaError::NodeNotAllowed { node });
            }
        }
        let mode = match policy {
            NumaPolicy::Default => libc::MPOL_DEFAULT,
            NumaPolicy::Preferred(_) => libc::MPOL_PREFERRED,
            NumaPolicy::Bind(_) => libc::MPOL_BIND,
            NumaPolicy::Interleave(_) => libc::MPOL_INTERLEAVE,
            NumaPolicy::Inherit => unreachable!("inherit never sets policy"),
        };
        let mask = encode(&nodes);
        let (pointer, maxnode) = if nodes.is_empty() {
            (std::ptr::null(), 0)
        } else {
            (mask.as_ptr(), Word::from(MAX_NUMA_NODES))
        };
        // SAFETY: Linux SYS_set_mempolicy ABI. Mode is a supported constant with
        // no optional flags; scalar varargs are machine-word sized. Nonempty
        // masks contain only validated in-range allowed IDs, exactly fit their
        // MAX_NUMA_NODES-bit initialized array, and are read-only for this call.
        // MPOL_DEFAULT gets a null/zero mask. Kernel state affects the current
        // thread, not Rust object ownership; no raw pointer survives the call.
        let result =
            unsafe { libc::syscall(libc::SYS_set_mempolicy, mode as Word, pointer, maxnode) };
        if result < 0 {
            return Err(os("set_mempolicy"));
        }
        let observed = snapshot()?;
        let expected = PolicySnapshot {
            raw_mode: mode,
            nodes,
        };
        if observed != expected {
            return Err(NumaError::Verification { expected, observed });
        }
        Ok(NumaObservation {
            requested: policy.clone(),
            allowed_nodes: Some(allowed),
            observed_policy: Some(observed),
            observation_error: None,
        })
    }
    pub(super) fn probe(pages: usize, max_bytes: u64) -> Result<PagePlacementProbe, NumaError> {
        let page_size = rustix::param::page_size();
        let bytes = page_size
            .checked_mul(pages)
            .filter(|&n| n <= 16 * 1024 * 1024 && n as u64 <= max_bytes)
            .ok_or(NumaError::ProbeLimit)?;
        let policy = snapshot()?;
        let allowed_nodes = allowed()?;
        let mut map = memmap2::MmapMut::map_anon(bytes).map_err(|source| NumaError::Os {
            operation: "anonymous NUMA probe mapping",
            source,
        })?;
        for offset in (0..bytes).step_by(page_size) {
            map[offset] = 1;
        }
        let mut node_ids = Vec::with_capacity(pages);
        for offset in (0..bytes).step_by(page_size) {
            let mut node: libc::c_int = 0;
            let address = map.as_ptr().wrapping_add(offset);
            // SAFETY: The live private anonymous map owns initialized readable
            // pages and offset<bytes. Every page was write-faulted above; the
            // pointer stays valid until this synchronous query finishes. NODE|
            // ADDR asks for its physical node, not content modification. mode
            // points to an exclusive C int; nodemask is null with zero size.
            // No pointer or mapping escapes, and this does not migrate pages.
            let result = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &mut node as *mut libc::c_int,
                    std::ptr::null_mut::<Word>(),
                    0 as Word,
                    address as *const libc::c_void,
                    NODE_AND_ADDR,
                )
            };
            if result < 0 {
                return Err(os("get_mempolicy page node"));
            }
            node_ids
                .push(u32::try_from(node).map_err(|_| NumaError::InvalidObservedNode { node })?);
        }
        Ok(PagePlacementProbe {
            page_size,
            mapped_bytes: bytes,
            node_ids,
            policy,
            allowed_nodes,
        })
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn nodemask_word_and_highest_bit_boundaries_round_trip() {
            let nodes = [
                0,
                WORD_BITS as u32 - 1,
                WORD_BITS as u32,
                MAX_NUMA_NODES - 1,
            ];
            assert_eq!(decode(&encode(&nodes)), nodes);
            assert!(decode(&encode(&[])).is_empty());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_node_sets_are_rejected_without_syscalls() {
        for policy in [
            NumaPolicy::Bind(vec![]),
            NumaPolicy::Interleave(vec![]),
            NumaPolicy::Bind(vec![1, 1]),
            NumaPolicy::Preferred(MAX_NUMA_NODES),
            NumaPolicy::Interleave(vec![MAX_NUMA_NODES]),
            NumaPolicy::Bind(vec![0; MAX_NUMA_NODES as usize + 1]),
        ] {
            assert!(matches!(policy.validate(), Err(NumaError::InvalidNodes)));
            assert!(matches!(
                policy.apply_current_thread(),
                Err(NumaError::InvalidNodes)
            ));
        }
        assert_eq!(NumaPolicy::Bind(vec![3, 0, 2]).nodes().unwrap(), [0, 2, 3]);
        NumaPolicy::Inherit.validate().unwrap();
        NumaPolicy::Default.validate().unwrap();
    }
    #[test]
    fn inherit_preserves_policy_and_reports_unavailable_observations() {
        let before = current_policy();
        let observed = NumaPolicy::Inherit.apply_current_thread().unwrap();
        assert_eq!(observed.requested, NumaPolicy::Inherit);
        if let Ok(before) = before {
            assert_eq!(observed.observed_policy.as_ref(), Some(&before));
            assert_eq!(current_policy().unwrap(), before);
        } else {
            assert!(observed.observed_policy.is_none());
            assert!(observed.observation_error.is_some());
        }
    }
    #[test]
    fn probe_count_and_budget_are_bounded_before_mapping() {
        for count in [0, MAX_PROBE_PAGES + 1, usize::MAX] {
            assert!(matches!(
                probe_current_thread(count, u64::MAX),
                Err(NumaError::ProbeLimit)
            ));
        }
        #[cfg(target_os = "linux")]
        assert!(matches!(
            probe_current_thread(1, 0),
            Err(NumaError::ProbeLimit)
        ));
    }
    #[cfg(target_os = "linux")]
    fn unavailable(e: &NumaError) -> bool {
        matches!(e,NumaError::Os{source,..} if matches!(source.raw_os_error(),Some(libc::EPERM|libc::EACCES|libc::ENOSYS)))
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn isolated_thread_policy_round_trips_and_first_touch_or_rejection_is_explicit() {
        let before = current_policy().ok();
        std::thread::spawn(|| {
            let allowed=match allowed_nodes() {
                Ok(nodes)=>nodes,
                Err(e)=>{assert!(unavailable(&e),"unexpected NUMA query failure: {e}");assert!(matches!(NumaPolicy::Default.apply_current_thread(),Err(e) if unavailable(&e)));return;}
            };
            assert!(!allowed.is_empty());let node=allowed[0];
            for policy in [NumaPolicy::Default,NumaPolicy::Preferred(node),NumaPolicy::Bind(vec![node]),NumaPolicy::Interleave(vec![node])] {
                let observed=match policy.apply_current_thread() {Ok(observed)=>observed,Err(e)=>{assert!(unavailable(&e),"unexpected policy failure: {e}");return;}};
                assert_eq!(observed.requested,policy);assert!(observed.observation_error.is_none());
                assert_eq!(observed.observed_policy,Some(current_policy().unwrap()));
                match probe_current_thread(4,1024*1024) {
                    Ok(probe)=>{assert_eq!(probe.node_ids.len(),4);assert_eq!(probe.mapped_bytes,probe.page_size*4);if let NumaPolicy::Bind(nodes)=&policy {assert!(probe.node_ids.iter().all(|n|nodes.contains(n)));}},
                    Err(e)=>assert!(unavailable(&e),"unexpected probe failure: {e}"),
                }
            }
        }).join().unwrap();
        assert_eq!(current_policy().ok(), before);
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn disallowed_node_rejection_preserves_the_current_policy() {
        let allowed = match allowed_nodes() {
            Ok(nodes) => nodes,
            Err(e) => {
                assert!(unavailable(&e), "{e}");
                return;
            }
        };
        if let Some(node) = (0..MAX_NUMA_NODES).find(|n| !allowed.contains(n)) {
            let before = current_policy().unwrap();
            for policy in [
                NumaPolicy::Preferred(node),
                NumaPolicy::Bind(vec![node]),
                NumaPolicy::Interleave(vec![node]),
            ] {
                assert!(
                    matches!(policy.apply_current_thread(),Err(NumaError::NodeNotAllowed{node:actual}) if actual==node)
                );
                assert_eq!(current_policy().unwrap(), before);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn explicit_policy_is_unsupported_elsewhere() {
        assert!(matches!(
            NumaPolicy::Default.apply_current_thread(),
            Err(NumaError::UnsupportedPlatform)
        ));
    }
}
