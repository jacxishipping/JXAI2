use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, RopeConfig, RopeLayout, RuntimeError,
    TensorId, WorkerPool,
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;
fn cfg() -> RopeConfig {
    RopeConfig::new(4, 10000., 1., 128, RopeLayout::SplitHalf).unwrap()
}
fn node(input: usize, start_position: u32) -> Node {
    Node {
        operator: Operator::Rope {
            config: cfg(),
            start_position,
        },
        inputs: vec![TensorId(input)],
    }
}
fn inputs() -> Vec<OwnedTensor<f32>> {
    vec![
        OwnedTensor::from_vec(
            TensorShape::new(&[2, 1, 5]).unwrap(),
            (0..10).map(|i| i as f32).collect(),
            40,
        )
        .unwrap(),
    ]
}
#[test]
fn rope_plan_sessions_and_pool_match_rotation_and_reuse_slots() {
    let shape = TensorShape::new(&[2, 1, 5]).unwrap();
    let plan = Arc::new(
        ExecutionPlan::new(
            &[shape],
            (0..10).map(|i| node(i, 3)).collect(),
            vec![TensorId(10)],
            PlanLimits::default(),
        )
        .unwrap(),
    );
    assert_eq!(plan.memory_plan().slot_count(), 2);
    let registry = Arc::new(KernelRegistry::new());
    let data = inputs();
    let result = plan.execute(&data, &registry).unwrap();
    let actual = result.output(0).unwrap().as_slice();
    for token in 0..2 {
        for pair in 0..2 {
            let angle = (token + 3) as f64 * 10. / 10000f64.powf(pair as f64 / 2.);
            let a = data[0].as_slice()[token * 5 + pair] as f64;
            let b = data[0].as_slice()[token * 5 + pair + 2] as f64;
            assert!(
                (actual[token * 5 + pair] as f64 - (a * angle.cos() - b * angle.sin())).abs()
                    < 2e-5
            );
            assert!(
                (actual[token * 5 + pair + 2] as f64 - (a * angle.sin() + b * angle.cos())).abs()
                    < 2e-5
            );
        }
        assert_eq!(actual[token * 5 + 4], data[0].as_slice()[token * 5 + 4]);
    }
    assert_eq!(result.reports().len(), 10);
    assert!(
        result
            .reports()
            .iter()
            .all(|r| r.selected.id == "scalar.f32.rope")
    );
    let mut session = plan.create_session(&registry);
    session.run(inputs()).unwrap();
    assert_eq!(session.output(0).unwrap().as_slice(), actual);
    session.reset();
    assert_eq!(session.retained_payload_bytes(), 0);
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 1,
        max_payload_bytes: 128 * 1024 * 1024,
    })
    .unwrap();
    let pooled = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs())
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(pooled.output(0).unwrap().as_slice(), actual);
}
#[test]
fn compilation_checks_rope_rank_width_position_bounds_and_arity() {
    for (shape, start) in [
        (&[2, 5][..], 0),
        (&[2, 1, 2][..], 0),
        (&[2, 1, 5][..], 127),
        (&[0, 1, 5][..], 128),
    ] {
        assert!(matches!(
            ExecutionPlan::new(
                &[TensorShape::new(shape).unwrap()],
                vec![node(0, start)],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    let mut bad = node(0, 0);
    bad.inputs.push(TensorId(0));
    assert!(matches!(
        ExecutionPlan::new(
            &[TensorShape::new(&[2, 1, 5]).unwrap()],
            vec![bad],
            vec![],
            PlanLimits::default()
        ),
        Err(RuntimeError::InvalidNode { .. })
    ));
}
