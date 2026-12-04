//! Optional verified CPU placement. NUMA policies select CPUs, not memory nodes.
use rci_hardware::{
    HardwareInfo, NumaNode,
    affinity::{self, AffinityError},
};
use rci_memory::numa::NumaError;
pub use rci_memory::numa::{NumaObservation, NumaPolicy};
use std::{collections::BTreeSet, fmt};
#[derive(Debug, Clone, Default)]
pub struct WorkerOptions {
    pub placement: WorkerPlacement,
    pub memory_policy: NumaPolicy,
}
#[derive(Debug, Clone, Default)]
pub enum WorkerPlacement {
    /// Preserve each worker's inherited affinity; observations are best effort.
    #[default]
    Inherit,
    /// Increasing allowed CPU IDs; does not infer physical core/cache proximity.
    Compact,
    /// Round-robin across NUMA CPU lists, intersected with caller affinity.
    SpreadNuma,
    /// CPU affinity on one NUMA node; does not place or migrate memory.
    NumaNode(u32),
    /// Exactly one distinct, allowed logical CPU per worker, in worker order.
    Explicit(Vec<usize>),
}
#[derive(Debug)]
pub enum PlacementError {
    InvalidWorkerCount,
    InvalidExplicitList,
    InsufficientCpus { needed: usize, available: usize },
    CpuNotAllowed { cpu: usize },
    TopologyUnavailable,
    UnknownNumaNode { node: u32 },
    Affinity(AffinityError),
    MemoryPolicy(NumaError),
}
impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorkerCount => write!(f, "placement requires 1..=64 workers"),
            Self::InvalidExplicitList => {
                write!(f, "explicit placement requires one distinct CPU per worker")
            }
            Self::InsufficientCpus { needed, available } => write!(
                f,
                "placement needs {needed} CPUs, has {available} eligible CPUs"
            ),
            Self::CpuNotAllowed { cpu } => {
                write!(f, "placement CPU {cpu} is not allowed for this caller")
            }
            Self::TopologyUnavailable => {
                write!(f, "complete unambiguous NUMA CPU topology is unavailable")
            }
            Self::UnknownNumaNode { node } => write!(f, "NUMA CPU node {node} is unavailable"),
            Self::Affinity(e) => e.fmt(f),
            Self::MemoryPolicy(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for PlacementError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Affinity(e) => Some(e),
            Self::MemoryPolicy(e) => Some(e),
            _ => None,
        }
    }
}
impl From<AffinityError> for PlacementError {
    fn from(e: AffinityError) -> Self {
        Self::Affinity(e)
    }
}
#[derive(Debug, Clone)]
pub struct PlacementPlan {
    pub allowed_cpu_ids: Option<Vec<usize>>,
    pub worker_cpu_ids: Vec<Option<usize>>,
}
#[derive(Debug, Clone)]
pub struct WorkerBinding {
    pub worker_index: usize,
    pub requested_cpu: Option<usize>,
    pub observed_cpu_ids: Option<Vec<usize>>,
    pub startup_cpu_id: Option<usize>,
}
impl WorkerPlacement {
    pub fn plan(&self, workers: usize) -> Result<PlacementPlan, PlacementError> {
        if !(1..=64).contains(&workers) {
            return Err(PlacementError::InvalidWorkerCount);
        }
        if matches!(self, Self::Inherit) {
            return Ok(PlacementPlan {
                allowed_cpu_ids: affinity::current_thread_cpus().ok(),
                worker_cpu_ids: vec![None; workers],
            });
        }
        let allowed = affinity::current_thread_cpus()?;
        let nodes = if matches!(self, Self::SpreadNuma | Self::NumaNode(_)) {
            HardwareInfo::detect().numa_nodes
        } else {
            None
        };
        let cpus = self.resolve(workers, &allowed, nodes.as_deref())?;
        Ok(PlacementPlan {
            allowed_cpu_ids: Some(allowed),
            worker_cpu_ids: cpus.into_iter().map(Some).collect(),
        })
    }
    fn resolve(
        &self,
        workers: usize,
        allowed: &[usize],
        nodes: Option<&[NumaNode]>,
    ) -> Result<Vec<usize>, PlacementError> {
        if !(1..=64).contains(&workers) {
            return Err(PlacementError::InvalidWorkerCount);
        }
        let allowed: BTreeSet<_> = allowed.iter().copied().collect();
        let ordered = match self {
            Self::Inherit => return Ok(Vec::new()),
            Self::Compact => allowed.iter().copied().collect(),
            Self::Explicit(cpus) => {
                if cpus.len() != workers
                    || cpus.iter().copied().collect::<BTreeSet<_>>().len() != workers
                {
                    return Err(PlacementError::InvalidExplicitList);
                }
                for &cpu in cpus {
                    if !allowed.contains(&cpu) {
                        return Err(PlacementError::CpuNotAllowed { cpu });
                    }
                }
                cpus.clone()
            }
            Self::NumaNode(id) => {
                let mut matches = nodes
                    .ok_or(PlacementError::TopologyUnavailable)?
                    .iter()
                    .filter(|n| n.id == *id);
                let node = matches
                    .next()
                    .ok_or(PlacementError::UnknownNumaNode { node: *id })?;
                if matches.next().is_some() {
                    return Err(PlacementError::TopologyUnavailable);
                }
                node.cpu_ids
                    .as_ref()
                    .ok_or(PlacementError::TopologyUnavailable)?
                    .iter()
                    .map(|&cpu| cpu as usize)
                    .filter(|cpu| allowed.contains(cpu))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            }
            Self::SpreadNuma => {
                let mut nodes: Vec<_> = nodes
                    .ok_or(PlacementError::TopologyUnavailable)?
                    .iter()
                    .collect();
                nodes.sort_by_key(|n| n.id);
                if nodes.windows(2).any(|w| w[0].id == w[1].id) {
                    return Err(PlacementError::TopologyUnavailable);
                }
                let mut seen = BTreeSet::new();
                let mut groups = Vec::new();
                for node in nodes {
                    let mut group = BTreeSet::new();
                    for &cpu in node
                        .cpu_ids
                        .as_ref()
                        .ok_or(PlacementError::TopologyUnavailable)?
                    {
                        let cpu = cpu as usize;
                        if allowed.contains(&cpu) && !seen.insert(cpu) {
                            return Err(PlacementError::TopologyUnavailable);
                        }
                        if allowed.contains(&cpu) {
                            group.insert(cpu);
                        }
                    }
                    groups.push(group.into_iter().collect::<Vec<_>>());
                }
                if seen != allowed {
                    return Err(PlacementError::TopologyUnavailable);
                }
                let mut ordered = Vec::new();
                for offset in 0..groups.iter().map(Vec::len).max().unwrap_or(0) {
                    for group in &groups {
                        if let Some(&cpu) = group.get(offset) {
                            ordered.push(cpu);
                        }
                    }
                }
                ordered
            }
        };
        if ordered.len() < workers {
            return Err(PlacementError::InsufficientCpus {
                needed: workers,
                available: ordered.len(),
            });
        }
        Ok(ordered.into_iter().take(workers).collect())
    }
}
pub(crate) fn initialize(
    index: usize,
    cpu: Option<usize>,
) -> Result<WorkerBinding, PlacementError> {
    let observed_cpu_ids = match cpu {
        Some(cpu) => Some(affinity::bind_current_thread(cpu)?),
        None => affinity::current_thread_cpus().ok(),
    };
    Ok(WorkerBinding {
        worker_index: index,
        requested_cpu: cpu,
        observed_cpu_ids,
        startup_cpu_id: affinity::current_cpu_id().ok(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn node(id: u32, cpus: &[u32]) -> NumaNode {
        NumaNode {
            id,
            cpu_ids: Some(cpus.to_vec()),
            total_memory_bytes: None,
        }
    }
    #[test]
    fn compact_and_explicit_use_sparse_allowed_ids_without_guessing_core_ids() {
        assert_eq!(
            WorkerPlacement::Compact
                .resolve(2, &[9, 2, 6], None)
                .unwrap(),
            [2, 6]
        );
        assert_eq!(
            WorkerPlacement::Explicit(vec![9, 2])
                .resolve(2, &[9, 2, 6], None)
                .unwrap(),
            [9, 2]
        );
        assert!(matches!(
            WorkerPlacement::Compact.resolve(4, &[9, 2, 6], None),
            Err(PlacementError::InsufficientCpus {
                needed: 4,
                available: 3
            })
        ));
    }
    #[test]
    fn malformed_assignment_and_worker_counts_are_rejected() {
        for workers in [0, 65] {
            assert!(matches!(
                WorkerPlacement::Compact.resolve(workers, &[1, 2], None),
                Err(PlacementError::InvalidWorkerCount)
            ));
        }
        for cpus in [vec![], vec![1], vec![1, 1], vec![1, 2, 3]] {
            assert!(matches!(
                WorkerPlacement::Explicit(cpus).resolve(2, &[1, 2, 3], None),
                Err(PlacementError::InvalidExplicitList)
            ));
        }
        assert!(matches!(
            WorkerPlacement::Explicit(vec![1, 3]).resolve(2, &[1, 2], None),
            Err(PlacementError::CpuNotAllowed { cpu: 3 })
        ));
    }
    #[test]
    fn numa_spread_is_deterministic_and_intersects_actual_caller_affinity() {
        let nodes = [node(8, &[7, 9, 11]), node(3, &[0, 2]), node(17, &[])];
        assert_eq!(
            WorkerPlacement::SpreadNuma
                .resolve(5, &[0, 2, 7, 9, 11], Some(&nodes))
                .unwrap(),
            [0, 7, 2, 9, 11]
        );
        assert_eq!(
            WorkerPlacement::SpreadNuma
                .resolve(3, &[2, 9, 11], Some(&nodes))
                .unwrap(),
            [2, 9, 11]
        );
        assert_eq!(
            WorkerPlacement::NumaNode(8)
                .resolve(2, &[0, 2, 7, 9, 11], Some(&nodes))
                .unwrap(),
            [7, 9]
        );
        assert!(matches!(
            WorkerPlacement::NumaNode(8).resolve(4, &[0, 2, 7, 9, 11], Some(&nodes)),
            Err(PlacementError::InsufficientCpus { available: 3, .. })
        ));
        assert!(matches!(
            WorkerPlacement::NumaNode(3).resolve(1, &[7, 9, 11], Some(&nodes)),
            Err(PlacementError::InsufficientCpus { available: 0, .. })
        ));
        assert!(matches!(
            WorkerPlacement::NumaNode(9).resolve(1, &[7], Some(&nodes)),
            Err(PlacementError::UnknownNumaNode { node: 9 })
        ));
    }
    #[test]
    fn unknown_partial_or_ambiguous_numa_topology_never_falls_back_silently() {
        for nodes in [
            None,
            Some(vec![]),
            Some(vec![node(0, &[1])]),
            Some(vec![node(0, &[1, 2]), node(0, &[])]),
            Some(vec![node(0, &[1, 2]), node(1, &[2])]),
            Some(vec![NumaNode {
                id: 0,
                cpu_ids: None,
                total_memory_bytes: None,
            }]),
        ] {
            assert!(matches!(
                WorkerPlacement::SpreadNuma.resolve(1, &[1, 2], nodes.as_deref()),
                Err(PlacementError::TopologyUnavailable)
            ));
        }
        assert!(matches!(
            WorkerPlacement::NumaNode(0).resolve(1, &[1], None),
            Err(PlacementError::TopologyUnavailable)
        ));
        assert!(matches!(
            WorkerPlacement::NumaNode(0).resolve(1, &[1], Some(&[node(0, &[1]), node(0, &[1])])),
            Err(PlacementError::TopologyUnavailable)
        ));
    }
    #[test]
    fn inherited_plan_keeps_existing_worker_count_flexibility() {
        let plan = WorkerPlacement::Inherit.plan(64).unwrap();
        assert_eq!(plan.worker_cpu_ids, vec![None; 64]);
        for workers in [0, 65] {
            assert!(matches!(
                WorkerPlacement::Inherit.plan(workers),
                Err(PlacementError::InvalidWorkerCount)
            ));
        }
    }
}
