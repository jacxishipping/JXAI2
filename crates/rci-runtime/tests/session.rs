use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, RuntimeError, SessionState, TensorId,
};
use rci_tensor::{OwnedTensor, TensorShape};

fn shape() -> TensorShape {
    TensorShape::new(&[2]).unwrap()
}
fn plan() -> ExecutionPlan {
    ExecutionPlan::new(
        &[shape()],
        vec![
            Node {
                operator: Operator::Scale { factor: 2. },
                inputs: vec![TensorId(0)],
            },
            Node {
                operator: Operator::Add,
                inputs: vec![TensorId(1), TensorId(0)],
            },
        ],
        vec![TensorId(0), TensorId(2), TensorId(2)],
        PlanLimits::default(),
    )
    .unwrap()
}
fn input(values: [f32; 2]) -> Vec<OwnedTensor<f32>> {
    vec![OwnedTensor::from_vec(shape(), values.to_vec(), 8).unwrap()]
}
fn assert_cleared(session: &rci_runtime::Session<'_>, state: SessionState) {
    assert_eq!(session.state(), state);
    assert_eq!(session.output_count(), 0);
    assert!(session.output(0).is_none());
    assert!(session.reports().is_empty());
    assert_eq!(session.retained_payload_bytes(), 0);
}

#[test]
fn create_run_reset_and_drop_release_observable_request_state() {
    let p = plan();
    let registry = KernelRegistry::scalar();
    let mut s = p.create_session(&registry);
    assert_cleared(&s, SessionState::Idle);
    s.run(input([1., 2.])).unwrap();
    assert_eq!(s.state(), SessionState::Completed);
    assert_eq!(s.output_count(), 3);
    assert_eq!(s.output(0).unwrap().as_slice(), &[1., 2.]);
    assert_eq!(s.output(1).unwrap().as_slice(), &[3., 6.]);
    assert!(std::ptr::eq(s.output(1).unwrap(), s.output(2).unwrap()));
    assert!(s.output(3).is_none());
    assert_eq!(s.retained_payload_bytes(), 24);
    assert_eq!(
        s.reports()
            .iter()
            .map(|r| r.selected.id)
            .collect::<Vec<_>>(),
        ["scalar.f32.scale", "scalar.f32.add"]
    );
    s.reset();
    assert_cleared(&s, SessionState::Idle);
    s.reset();
    assert_cleared(&s, SessionState::Idle);
    drop(s);
    // Dropping a completed session also leaves the shared plan usable.
    let mut completed = p.create_session(&registry);
    completed.run(input([5., 6.])).unwrap();
    drop(completed);
    let mut next = p.create_session(&registry);
    next.run(input([2., 4.])).unwrap();
    assert_eq!(next.output(1).unwrap().as_slice(), &[6., 12.]);
}

#[test]
fn successive_runs_replace_all_inputs_outputs_and_reports() {
    let p = plan();
    let registry = KernelRegistry::scalar();
    let mut s = p.create_session(&registry);
    for i in 0..200 {
        let value = i as f32;
        s.run(input([value, -value])).unwrap();
        assert_eq!(s.output(0).unwrap().as_slice(), &[value, -value]);
        assert_eq!(s.output(1).unwrap().as_slice(), &[3. * value, -3. * value]);
        assert_eq!(s.reports().len(), 2);
        assert_eq!(s.retained_payload_bytes(), 24);
        if i % 3 == 0 {
            s.reset();
            assert_cleared(&s, SessionState::Idle);
        }
    }
}

#[test]
fn failed_run_clears_previous_success_and_can_recover_directly() {
    let p = plan();
    let registry = KernelRegistry::scalar();
    let mut s = p.create_session(&registry);
    s.run(input([7., 8.])).unwrap();
    assert!(matches!(
        s.run(vec![]),
        Err(RuntimeError::InputCount {
            expected: 1,
            actual: 0
        })
    ));
    assert_cleared(&s, SessionState::Failed);
    let wrong = OwnedTensor::from_vec(TensorShape::new(&[1]).unwrap(), vec![9f32], 4).unwrap();
    assert!(matches!(
        s.run(vec![wrong]),
        Err(RuntimeError::InputShape { index: 0 })
    ));
    assert_cleared(&s, SessionState::Failed);
    s.run(input([2., 3.])).unwrap();
    assert_eq!(s.state(), SessionState::Completed);
    assert_eq!(s.output(1).unwrap().as_slice(), &[6., 9.]);
    assert_eq!(s.reports().len(), 2);
}

#[test]
fn failed_capacity_preflight_retains_no_inputs_or_results() {
    let p = ExecutionPlan::new(
        &[shape()],
        vec![Node {
            operator: Operator::Scale { factor: 2. },
            inputs: vec![TensorId(0)],
        }],
        vec![TensorId(1)],
        PlanLimits {
            max_payload_bytes: 16,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    let registry = KernelRegistry::scalar();
    let mut s = p.create_session(&registry);
    let mut large = Vec::with_capacity(32);
    large.extend([1f32, 2.]);
    let owned = OwnedTensor::from_vec(shape(), large, 128).unwrap();
    assert!(matches!(
        s.run(vec![owned]),
        Err(RuntimeError::LimitExceeded("payload bytes"))
    ));
    assert_cleared(&s, SessionState::Failed);
    s.reset();
    assert_cleared(&s, SessionState::Idle);
    s.run(input([1., 2.])).unwrap();
    assert_eq!(s.retained_payload_bytes(), 16);
}

#[test]
fn sessions_on_one_plan_are_independent_and_match_direct_execution() {
    let p = plan();
    let registry = KernelRegistry::scalar();
    let mut a = p.create_session(&registry);
    let mut b = p.create_session(&registry);
    a.run(input([1., 2.])).unwrap();
    b.run(input([10., 20.])).unwrap();
    let inputs = input([10., 20.]);
    let direct = p.execute(&inputs, &registry).unwrap();
    assert_eq!(
        b.output(1).unwrap().as_slice(),
        direct.output(1).unwrap().as_slice()
    );
    assert_eq!(b.retained_payload_bytes(), direct.retained_payload_bytes());
    assert_eq!(b.reports()[0].selected.id, direct.reports()[0].selected.id);
    a.reset();
    assert_eq!(b.output(1).unwrap().as_slice(), &[30., 60.]);
    assert!(a.run(vec![]).is_err());
    drop(a);
    assert_eq!(b.state(), SessionState::Completed);
    assert_eq!(b.output(1).unwrap().as_slice(), &[30., 60.]);
}

#[test]
fn borrowed_plan_and_registry_support_independent_native_threads() {
    let p = plan();
    let registry = KernelRegistry::scalar();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|i| {
                let p = &p;
                let registry = &registry;
                scope.spawn(move || {
                    let mut s = p.create_session(registry);
                    s.run(input([i as f32, 1.])).unwrap();
                    assert_eq!(s.output(1).unwrap().as_slice(), &[3. * i as f32, 3.]);
                    s.reset();
                    assert_cleared(&s, SessionState::Idle);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn empty_output_and_input_passthrough_plans_complete_and_reset() {
    let registry = KernelRegistry::scalar();
    let empty = ExecutionPlan::new(&[], vec![], vec![], PlanLimits::default()).unwrap();
    let mut s = empty.create_session(&registry);
    s.run(vec![]).unwrap();
    assert_eq!(s.state(), SessionState::Completed);
    assert_eq!(s.output_count(), 0);
    assert_eq!(s.retained_payload_bytes(), 0);
    s.reset();
    assert_cleared(&s, SessionState::Idle);
    let passthrough =
        ExecutionPlan::new(&[shape()], vec![], vec![TensorId(0)], PlanLimits::default()).unwrap();
    let mut s = passthrough.create_session(&registry);
    s.run(input([4., 5.])).unwrap();
    assert_eq!(s.output(0).unwrap().as_slice(), &[4., 5.]);
    assert_eq!(s.retained_payload_bytes(), 8);
    assert!(s.reports().is_empty());
}

#[test]
fn session_respects_reused_slots_and_pinned_outputs() {
    let nodes = (0..100)
        .map(|i| Node {
            operator: Operator::Scale { factor: 1. },
            inputs: vec![TensorId(i)],
        })
        .collect();
    let p = ExecutionPlan::new(
        &[shape()],
        nodes,
        vec![TensorId(1), TensorId(100)],
        PlanLimits {
            max_payload_bytes: 32,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    let registry = KernelRegistry::scalar();
    let mut s = p.create_session(&registry);
    for values in [[1., 2.], [20., 30.]] {
        s.run(input(values)).unwrap();
        assert_eq!(s.output(0).unwrap().as_slice(), values);
        assert_eq!(s.output(1).unwrap().as_slice(), values);
        assert_eq!(s.reports().len(), 100);
        assert_eq!(s.retained_payload_bytes(), 32);
    }
}
