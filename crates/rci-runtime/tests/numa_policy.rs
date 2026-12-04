use rci_runtime::{
    PoolConfig, PoolError, WorkerPool,
    placement::{NumaPolicy, PlacementError, WorkerOptions, WorkerPlacement},
};
#[test]
fn default_observations_do_not_make_numa_a_requirement() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 1,
        max_payload_bytes: 0,
    })
    .unwrap();
    assert_eq!(pool.worker_memory_policies().len(), 2);
    for observation in pool.worker_memory_policies() {
        assert_eq!(observation.requested, NumaPolicy::Inherit);
    }
}
#[test]
fn invalid_memory_policy_fails_before_worker_startup() {
    let error = WorkerPool::new_with_options(
        PoolConfig {
            workers: 2,
            queue_capacity: 1,
            max_payload_bytes: 0,
        },
        WorkerOptions {
            placement: WorkerPlacement::Inherit,
            memory_policy: NumaPolicy::Bind(vec![]),
        },
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        PoolError::Placement(PlacementError::MemoryPolicy(
            rci_memory::numa::NumaError::InvalidNodes
        ))
    ));
}
#[test]
fn explicit_worker_policy_is_verified_or_preserves_the_os_rejection() {
    let result = WorkerPool::new_with_options(
        PoolConfig {
            workers: 2,
            queue_capacity: 1,
            max_payload_bytes: 0,
        },
        WorkerOptions {
            placement: WorkerPlacement::Inherit,
            memory_policy: NumaPolicy::Default,
        },
    );
    match result {
        Ok(pool) => {
            for observation in pool.worker_memory_policies() {
                assert_eq!(observation.requested, NumaPolicy::Default);
                assert_eq!(observation.observed_policy.as_ref().unwrap().raw_mode, 0);
                assert!(observation.observation_error.is_none());
            }
        }
        Err(PoolError::Placement(PlacementError::MemoryPolicy(
            rci_memory::numa::NumaError::Os { source, .. },
        ))) => assert!(
            matches!(
                source.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
            ),
            "unexpected NUMA error {source}"
        ),
        #[cfg(not(target_os = "linux"))]
        Err(PoolError::Placement(PlacementError::MemoryPolicy(
            rci_memory::numa::NumaError::UnsupportedPlatform,
        ))) => {}
        Err(e) => panic!("unexpected NUMA startup failure: {e}"),
    }
    WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 0,
    })
    .unwrap();
}
