//! Native memory-policy/page-location evidence; denied syscalls stay explicit.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_memory::numa::{self, NumaError, NumaObservation, NumaPolicy};
use rci_runtime::{
    PoolConfig, PoolError, WorkerPool,
    placement::{PlacementError, WorkerOptions, WorkerPlacement},
};
use serde_json::{Value, json};
fn unavailable(error: &NumaError) -> bool {
    match error {
        NumaError::UnsupportedPlatform | NumaError::NodeNotAllowed { .. } => true,
        NumaError::Os { source, .. } => matches!(
            source.kind(),
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
        ),
        _ => false,
    }
}
fn failure(error: &NumaError) -> Value {
    json!({"status":if unavailable(error){"not_available"}else{"error"},"error":error.to_string(),"errno":if let NumaError::Os{source,..}=error {source.raw_os_error()}else{None}})
}
fn observation(value: &NumaObservation) -> Value {
    json!({"requested":format!("{:?}",value.requested),"allowed_nodes":value.allowed_nodes,"observed_policy":value.observed_policy.as_ref().map(|p|json!({"raw_mode":p.raw_mode,"nodes":p.nodes})),"observation_error":value.observation_error})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hardware = HardwareInfo::detect();
    let before = numa::current_policy();
    let allowed = numa::allowed_nodes();
    let candidates: Vec<u32> = allowed
        .as_ref()
        .ok()
        .cloned()
        .unwrap_or_else(|| {
            hardware
                .numa_nodes
                .as_ref()
                .map(|nodes| nodes.iter().map(|n| n.id).collect())
                .unwrap_or_else(|| vec![0])
        })
        .into_iter()
        .take(8)
        .collect();
    let mut policies = vec![NumaPolicy::Inherit, NumaPolicy::Default];
    for &node in &candidates {
        policies.push(NumaPolicy::Preferred(node));
        policies.push(NumaPolicy::Bind(vec![node]));
    }
    if !candidates.is_empty() {
        policies.push(NumaPolicy::Interleave(candidates.clone()));
    }
    let mut cases = Vec::new();
    for policy in policies {
        let workers = match WorkerPool::new_with_options(
            PoolConfig {
                workers: 2,
                queue_capacity: 1,
                max_payload_bytes: 0,
            },
            WorkerOptions {
                placement: WorkerPlacement::Inherit,
                memory_policy: policy.clone(),
            },
        ) {
            Ok(pool) => {
                json!({"status":"started","observations":pool.worker_memory_policies().iter().map(observation).collect::<Vec<_>>()})
            }
            Err(PoolError::Placement(PlacementError::MemoryPolicy(error))) => failure(&error),
            Err(error) => json!({"status":"error","error":error.to_string()}),
        };
        let probe_policy = policy.clone();
        let probe=std::thread::spawn(move || {
            let observed=match probe_policy.apply_current_thread() {Ok(value)=>value,Err(error)=>return failure(&error)};
            match numa::probe_current_thread(16,1024*1024) {
                Ok(p)=> {
                    if let NumaPolicy::Bind(nodes)=&probe_policy {assert!(p.node_ids.iter().all(|id|nodes.contains(id)),"bound page escaped requested nodes");}
                    json!({"status":"verified","policy":observation(&observed),"page_size":p.page_size,"mapped_bytes":p.mapped_bytes,"node_ids":p.node_ids,"observed_raw_mode":p.policy.raw_mode,"observed_policy_nodes":p.policy.nodes,"allowed_nodes":p.allowed_nodes})
                }
                Err(error)=>failure(&error),
            }
        }).join().map_err(|_|"NUMA probe thread panicked")?;
        cases.push(json!({"policy":format!("{policy:?}"),"pool_startup":workers,"first_touch_probe":probe}));
    }
    let after = numa::current_policy();
    let parent_unchanged = match (&before, &after) {
        (Ok(a), Ok(b)) => {
            assert_eq!(a, b);
            Some(true)
        }
        _ => None,
    };
    let failed = cases.iter().any(|c| {
        c["pool_startup"]["status"] == "error" || c["first_touch_probe"]["status"] == "error"
    });
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema_version":1,"build":BuildInfo::capture(),"hardware":hardware,"environment":Environment::capture(),"allowed_nodes":allowed.as_ref().ok(),"allowed_nodes_error":allowed.as_ref().err().map(ToString::to_string),"candidate_nodes":candidates,"parent_policy_unchanged_verified":parent_unchanged,
        "scope":"Dedicated worker policy read-back plus separate isolated-thread first-touch of 16 fresh anonymous base pages, at most 1 MiB. Pool unit tests also query pages inside a hosted worker. No migration or inspection of existing model/allocator pages. Permission/unavailability is retained, not counted as positive placement evidence. Up to eight candidate nodes; not a complete hardware/model qualification matrix.","cases":cases})
        )?
    );
    if failed {
        return Err("unexpected NUMA qualification failure; inspect the JSON report".into());
    }
    Ok(())
}
