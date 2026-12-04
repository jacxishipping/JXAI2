use rci_kernels::{AttentionError, KernelError, registry::KernelRegistry};
use rci_runtime::{
    CausalConfig, ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, PoolError, RopeConfig,
    RopeLayout, RuntimeError, SessionState, TensorId, WorkerPool,
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;
fn shape(d: &[usize]) -> TensorShape {
    TensorShape::new(d).unwrap()
}
fn node(ids: &[usize], config: CausalConfig) -> Node {
    Node {
        operator: Operator::CausalAttention { config },
        inputs: ids.iter().map(|&id| TensorId(id)).collect(),
    }
}
fn config() -> CausalConfig {
    CausalConfig::new(1., 0, 0, 4).unwrap()
}
fn inputs() -> Vec<OwnedTensor<f32>> {
    [vec![0.; 6], vec![0.; 3], vec![2., 4., 9.]]
        .into_iter()
        .zip([[3, 2, 1], [3, 1, 1], [3, 1, 1]])
        .map(|(data, d)| OwnedTensor::from_vec(shape(&d), data, 128).unwrap())
        .collect()
}
fn plan(limit: u64) -> Result<ExecutionPlan, RuntimeError> {
    ExecutionPlan::new(
        &[shape(&[3, 2, 1]), shape(&[3, 1, 1]), shape(&[3, 1, 1])],
        vec![node(&[0, 1, 2], config())],
        vec![TensorId(3), TensorId(3)],
        PlanLimits {
            max_payload_bytes: limit,
            ..PlanLimits::default()
        },
    )
}
#[test]
fn attention_plan_counts_workspace_in_compilation_execution_and_pool_result_leases() {
    assert!(matches!(plan(95), Err(RuntimeError::LimitExceeded(_))));
    let plan = Arc::new(plan(96).unwrap());
    assert_eq!(plan.logical_payload_bytes(), 72);
    assert_eq!(plan.memory_plan().workspace_bytes(), 24);
    assert_eq!(plan.memory_plan().planned_payload_bytes(), 96);
    let registry = Arc::new(KernelRegistry::new());
    let data = inputs();
    let direct = plan.execute(&data, &registry).unwrap();
    assert_eq!(
        direct.output(0).unwrap().as_slice(),
        [2., 2., 3., 3., 5., 5.]
    );
    assert_eq!(direct.retained_payload_bytes(), 96);
    assert_eq!(direct.reports()[0].workspace_bytes, 24);
    assert!(std::ptr::eq(
        direct.output(0).unwrap(),
        direct.output(1).unwrap()
    ));
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 1,
        max_payload_bytes: 96,
    })
    .unwrap();
    let result = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs())
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(pool.reserved_payload_bytes(), 96);
    assert!(matches!(
        pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs()),
        Err(PoolError::PayloadBudgetExceeded)
    ));
    drop(result);
    assert_eq!(pool.reserved_payload_bytes(), 0);
    let result = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs())
        .unwrap()
        .wait()
        .unwrap();
    drop(pool);
    assert_eq!(result.retained_payload_bytes(), 96);
}
#[test]
fn attention_failure_releases_workspace_partial_results_and_session_inputs() {
    let plan = Arc::new(plan(96).unwrap());
    let registry = Arc::new(KernelRegistry::new());
    let mut session = plan.create_session(&registry);
    session.run(inputs()).unwrap();
    let mut bad = inputs();
    bad[2].as_mut_slice()[2] = f32::NAN;
    assert!(matches!(
        session.run(bad),
        Err(RuntimeError::Kernel {
            node: 0,
            source: KernelError::Attention(AttentionError::NonFiniteInput { .. })
        })
    ));
    assert_eq!(session.state(), SessionState::Failed);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert!(session.reports().is_empty());
    session.run(inputs()).unwrap();
    session.reset();
    assert_eq!(session.retained_payload_bytes(), 0);
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 96,
    })
    .unwrap();
    let mut bad = inputs();
    bad[0].as_mut_slice()[0] = f32::INFINITY;
    assert!(matches!(
        pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), bad)
            .unwrap()
            .wait(),
        Err(PoolError::Execution(RuntimeError::Kernel { .. }))
    ));
    assert_eq!(pool.reserved_payload_bytes(), 0);
    pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs())
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(pool.reserved_payload_bytes(), 0);
}
#[test]
fn attention_compilation_checks_arity_heads_ranks_positions_and_output_overflow() {
    for ids in [vec![], vec![0], vec![0, 1], vec![0, 1, 2, 0]] {
        assert!(matches!(
            ExecutionPlan::new(
                &[shape(&[3, 2, 1]), shape(&[3, 1, 1]), shape(&[3, 1, 1])],
                vec![node(&ids, config())],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    for (q, k, v, cfg) in [
        (vec![3, 2], vec![3, 1, 1], vec![3, 1, 1], config()),
        (vec![3, 3, 1], vec![3, 2, 1], vec![3, 2, 1], config()),
        (vec![3, 2, 2], vec![3, 1, 1], vec![3, 1, 1], config()),
        (
            vec![3, 2, 1],
            vec![3, 1, 1],
            vec![3, 1, 1],
            CausalConfig::new(1., 0, 1, 4).unwrap(),
        ),
        (
            vec![3, 2, 1],
            vec![3, 1, 1],
            vec![3, 1, 1],
            CausalConfig::new(1., 3, 0, 4).unwrap(),
        ),
    ] {
        assert!(matches!(
            ExecutionPlan::new(
                &[shape(&q), shape(&k), shape(&v)],
                vec![node(&[0, 1, 2], cfg)],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
}
#[test]
fn sequential_attention_nodes_share_maximum_scratch_and_reuse_only_dead_slots() {
    let plan = ExecutionPlan::new(
        &[shape(&[3, 2, 1]), shape(&[3, 1, 1]), shape(&[3, 1, 1])],
        vec![
            node(&[0, 1, 2], config()),
            node(&[3, 1, 2], config()),
            node(&[4, 1, 2], config()),
        ],
        vec![TensorId(5)],
        PlanLimits {
            max_payload_bytes: 120,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    assert_eq!(plan.memory_plan().workspace_bytes(), 24);
    assert_eq!(plan.memory_plan().slot_count(), 2);
    assert_eq!(plan.memory_plan().planned_payload_bytes(), 120);
    let data = inputs();
    let result = plan.execute(&data, &KernelRegistry::new()).unwrap();
    assert_eq!(
        result.output(0).unwrap().as_slice(),
        [2., 2., 3., 3., 5., 5.]
    );
    assert_eq!(result.retained_payload_bytes(), 120);
    assert_eq!(result.reports().len(), 3);
}
#[test]
fn excess_input_capacity_cannot_consume_reserved_workspace() {
    let plan = plan(96).unwrap();
    let mut data = inputs();
    let mut values = Vec::with_capacity(32);
    values.extend_from_slice(data[0].as_slice());
    data[0] = OwnedTensor::from_vec(shape(&[3, 2, 1]), values, 128).unwrap();
    assert!(matches!(
        plan.execute(&data, &KernelRegistry::new()),
        Err(RuntimeError::LimitExceeded(_))
    ));
}
#[test]
fn empty_queries_require_no_scratch_and_allow_zero_payload_budget() {
    let plan = ExecutionPlan::new(
        &[shape(&[0, 2, 1]), shape(&[0, 1, 1]), shape(&[0, 1, 1])],
        vec![node(&[0, 1, 2], config())],
        vec![TensorId(3)],
        PlanLimits {
            max_payload_bytes: 0,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    let inputs: Vec<_> = [[0, 2, 1], [0, 1, 1], [0, 1, 1]]
        .into_iter()
        .map(|d| OwnedTensor::from_vec(shape(&d), vec![], 0).unwrap())
        .collect();
    let result = plan.execute(&inputs, &KernelRegistry::new()).unwrap();
    assert_eq!(result.retained_payload_bytes(), 0);
    assert_eq!(result.reports()[0].workspace_bytes, 0);
    assert!(result.output(0).unwrap().as_slice().is_empty());
}
#[test]
fn rotary_query_key_nodes_feed_attention_and_match_direct_reference() {
    let dims = [[3, 2, 4], [3, 1, 4], [3, 1, 2]];
    let data: Vec<_> = dims
        .iter()
        .enumerate()
        .map(|(seed, d)| {
            OwnedTensor::from_vec(
                shape(d),
                (0..d.iter().product())
                    .map(|i| ((i * 7 + seed) % 17) as f32 / 8. - 1.)
                    .collect(),
                1024,
            )
            .unwrap()
        })
        .collect();
    let rope = RopeConfig::new(4, 10000., 1., 4, RopeLayout::SplitHalf).unwrap();
    let plan = ExecutionPlan::new(
        &dims.map(|d| shape(&d)),
        vec![
            Node {
                operator: Operator::Rope {
                    config: rope,
                    start_position: 0,
                },
                inputs: vec![TensorId(0)],
            },
            Node {
                operator: Operator::Rope {
                    config: rope,
                    start_position: 0,
                },
                inputs: vec![TensorId(1)],
            },
            node(&[3, 4, 2], config()),
        ],
        vec![TensorId(5)],
        PlanLimits::default(),
    )
    .unwrap();
    let registry = KernelRegistry::new();
    let result = plan.execute(&data, &registry).unwrap();
    let mut q = OwnedTensor::filled(shape(&dims[0]), 0f32, 1024).unwrap();
    let mut k = OwnedTensor::filled(shape(&dims[1]), 0f32, 1024).unwrap();
    rci_kernels::scalar::rope(
        &data[0].view(),
        rci_kernels::rope::RopePositions::Contiguous { start: 0 },
        rope,
        &mut q.view_mut(),
    )
    .unwrap();
    rci_kernels::scalar::rope(
        &data[1].view(),
        rci_kernels::rope::RopePositions::Contiguous { start: 0 },
        rope,
        &mut k.view_mut(),
    )
    .unwrap();
    let mut expected = OwnedTensor::filled(shape(&[3, 2, 2]), 0f32, 1024).unwrap();
    registry
        .run(rci_kernels::registry::Request::CausalAttention {
            q: &q.view(),
            k: &k.view(),
            v: &data[2].view(),
            config: config(),
            workspace: &mut [0.; 3],
            out: &mut expected.view_mut(),
        })
        .unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), expected.as_slice());
    assert_eq!(
        result
            .reports()
            .iter()
            .map(|r| r.selected.id)
            .collect::<Vec<_>>(),
        [
            "scalar.f32.rope",
            "scalar.f32.rope",
            "scalar.f32.causal_attention"
        ]
    );
}
