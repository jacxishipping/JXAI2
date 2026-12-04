#![cfg(target_os = "linux")]
use rci_hardware::{HardwareInfo, affinity};
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, TensorId, WorkerPool,
    placement::{PlacementError, WorkerPlacement},
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;
#[test]
fn numa_cpu_policies_bind_only_allowed_cpus_and_execute_correctly() {
    let allowed = affinity::current_thread_cpus().unwrap();
    let hardware = HardwareInfo::detect();
    let mut modes = vec![(WorkerPlacement::SpreadNuma, allowed.len().min(4))];
    if let Some(nodes) = &hardware.numa_nodes {
        for node in nodes {
            let count = node.cpu_ids.as_ref().map_or(0, |cpus| {
                cpus.iter()
                    .filter(|cpu| allowed.contains(&(**cpu as usize)))
                    .count()
            });
            if count > 0 {
                modes.push((WorkerPlacement::NumaNode(node.id), count.min(4)));
            }
        }
    } else {
        assert!(matches!(
            WorkerPlacement::SpreadNuma.plan(1),
            Err(PlacementError::TopologyUnavailable)
        ));
        return;
    }
    for (policy, workers) in modes {
        let pool = WorkerPool::new_with_placement(
            PoolConfig {
                workers,
                queue_capacity: 8,
                max_payload_bytes: 1024,
            },
            policy.clone(),
        )
        .unwrap();
        assert_eq!(pool.worker_bindings().len(), workers);
        for b in pool.worker_bindings() {
            let cpu = b.requested_cpu.unwrap();
            assert!(allowed.contains(&cpu));
            assert_eq!(b.observed_cpu_ids.as_deref(), Some(&[cpu][..]));
            assert_eq!(b.startup_cpu_id, Some(cpu));
            if let WorkerPlacement::NumaNode(id) = policy {
                assert!(
                    hardware
                        .numa_nodes
                        .as_ref()
                        .unwrap()
                        .iter()
                        .find(|n| n.id == id)
                        .unwrap()
                        .cpu_ids
                        .as_ref()
                        .unwrap()
                        .contains(&(cpu as u32))
                );
            }
        }
        let shape = TensorShape::new(&[2]).unwrap();
        let plan = Arc::new(
            ExecutionPlan::new(
                &[shape.clone()],
                vec![Node {
                    operator: Operator::Scale { factor: 3. },
                    inputs: vec![TensorId(0)],
                }],
                vec![TensorId(1)],
                PlanLimits {
                    max_payload_bytes: 16,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let registry = Arc::new(KernelRegistry::new());
        let mut jobs = Vec::new();
        for _ in 0..8 {
            jobs.push(
                pool.try_submit(
                    plan.clone(),
                    registry.clone(),
                    vec![OwnedTensor::from_vec(shape.clone(), vec![2., 4.], 8).unwrap()],
                )
                .unwrap(),
            );
        }
        for job in jobs {
            assert_eq!(job.wait().unwrap().output(0).unwrap().as_slice(), [6., 12.]);
        }
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
    assert_eq!(affinity::current_thread_cpus().unwrap(), allowed);
}
