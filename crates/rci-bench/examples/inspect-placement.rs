//! Native placement evidence without requiring a model checkpoint.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::{HardwareInfo, affinity};
use rci_runtime::{PoolConfig, WorkerPool, placement::WorkerPlacement};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hardware = HardwareInfo::detect();
    let before = affinity::current_thread_cpus().ok();
    let workers = before.as_ref().map_or(1, |ids| ids.len().clamp(1, 4));
    let mut policies = vec![
        WorkerPlacement::Inherit,
        WorkerPlacement::Compact,
        WorkerPlacement::SpreadNuma,
    ];
    if let Some(nodes) = &hardware.numa_nodes {
        policies.extend(nodes.iter().map(|n| WorkerPlacement::NumaNode(n.id)));
    }
    let mut cases = Vec::new();
    for policy in policies {
        let name = format!("{policy:?}");
        // Node-local policies use at most that node's actually allowed CPUs.
        let count = if let WorkerPlacement::NumaNode(id) = policy {
            hardware
                .numa_nodes
                .as_ref()
                .and_then(|nodes| nodes.iter().find(|n| n.id == id))
                .and_then(|n| n.cpu_ids.as_ref())
                .map_or(1, |cpus| {
                    cpus.iter()
                        .filter(|&&cpu| {
                            before
                                .as_ref()
                                .is_some_and(|allowed| allowed.contains(&(cpu as usize)))
                        })
                        .count()
                        .clamp(1, 4)
                })
        } else {
            workers
        };
        match WorkerPool::new_with_placement(PoolConfig {workers:count,queue_capacity:1,max_payload_bytes:0},policy) {
            Ok(pool)=> {
                let bindings:Vec<_>=pool.worker_bindings().iter().map(|b|serde_json::json!({"worker_index":b.worker_index,"requested_cpu":b.requested_cpu,"observed_cpu_ids":b.observed_cpu_ids,"startup_cpu_id":b.startup_cpu_id})).collect();
                for b in pool.worker_bindings() { if let Some(cpu)=b.requested_cpu {assert_eq!(b.observed_cpu_ids.as_deref(),Some(&[cpu][..]));assert_eq!(b.startup_cpu_id,Some(cpu));} }
                cases.push(serde_json::json!({"policy":name,"workers":count,"status":"verified","plan":pool.placement_plan().worker_cpu_ids,"bindings":bindings}));
            }
            Err(error)=>cases.push(serde_json::json!({"policy":name,"workers":count,"status":"not_available","error":error.to_string()})),
        }
    }
    let after = affinity::current_thread_cpus().ok();
    assert_eq!(before, after);
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"schema_version":1,"build":BuildInfo::capture(),"hardware":hardware,"environment":Environment::capture(),"caller_cpus_before":before,"caller_cpus_after":after,"scope":"Verified startup affinity snapshots. CPU-NUMA selection only, no memory policy, page migration or multi-node memory-placement claim. Failures are retained explicitly. Hotplug/cpuset changes after startup can alter masks.","cases":cases})
        )?
    );
    Ok(())
}
