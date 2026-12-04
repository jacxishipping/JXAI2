use rci_kernels::registry::KernelRegistry;
use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, RuntimeError, TensorId};
use rci_tensor::{OwnedTensor, TensorShape};
fn shape(d: &[usize]) -> TensorShape {
    TensorShape::new(d).unwrap()
}
fn tensor(d: &[usize], values: &[f32]) -> OwnedTensor<f32> {
    OwnedTensor::from_vec(shape(d), values.to_vec(), 4096).unwrap()
}
fn node(operator: Operator, ids: &[usize]) -> Node {
    Node {
        operator,
        inputs: ids.iter().copied().map(TensorId).collect(),
    }
}
fn plan(
    shapes: &[&[usize]],
    nodes: Vec<Node>,
    outputs: &[usize],
) -> Result<ExecutionPlan, RuntimeError> {
    ExecutionPlan::new(
        &shapes.iter().map(|s| shape(s)).collect::<Vec<_>>(),
        nodes,
        outputs.iter().copied().map(TensorId).collect(),
        PlanLimits::default(),
    )
}
#[test]
fn branched_projection_residual_graph_is_repeatable_and_reports_actual_kernels() {
    // IDs 0=A, 1=x; 2=A*x; 3=2*x; 4=projection+scaled; 5=dot(residual,residual).
    let p = plan(
        &[&[2, 2], &[2]],
        vec![
            node(Operator::Gemv, &[0, 1]),
            node(Operator::Scale { factor: 2. }, &[1]),
            node(Operator::Add, &[2, 3]),
            node(Operator::Dot, &[4, 4]),
        ],
        &[4, 5],
    )
    .unwrap();
    let inputs = [tensor(&[2, 2], &[1., 2., 3., 4.]), tensor(&[2], &[2., 1.])];
    let registry = KernelRegistry::scalar();
    let first = p.execute(&inputs, &registry).unwrap();
    let second = p.execute(&inputs, &registry).unwrap();
    assert_eq!(first.output(0).unwrap().as_slice(), &[8., 12.]);
    assert_eq!(first.output(1).unwrap().as_slice(), &[208.]);
    assert_eq!(first.output(1).unwrap().metadata().shape().rank(), 0);
    assert_eq!(
        first.output(0).unwrap().as_slice(),
        second.output(0).unwrap().as_slice()
    );
    assert_eq!(first.retained_payload_bytes(), p.logical_payload_bytes());
    assert_eq!(
        first
            .reports()
            .iter()
            .map(|r| r.selected.id)
            .collect::<Vec<_>>(),
        [
            "scalar.f32.gemv",
            "scalar.f32.scale",
            "scalar.f32.add",
            "scalar.f32.dot"
        ]
    );
    assert_eq!(inputs[1].as_slice(), &[2., 1.]);
}
#[test]
fn gemm_multiply_and_weighted_norm_execute_with_inferred_shapes() {
    let p = plan(
        &[&[2, 3], &[3, 1], &[2]],
        vec![
            node(Operator::Gemm, &[0, 1]),
            node(Operator::Multiply, &[2, 2]),
            node(Operator::RmsNorm { epsilon: 1. }, &[2, 4]),
        ],
        &[3, 4, 5],
    )
    .unwrap();
    let inputs = [
        tensor(&[2, 3], &[1., 2., 3., 4., 5., 6.]),
        tensor(&[3, 1], &[1., 2., 3.]),
        tensor(&[2], &[1., 1.]),
    ];
    let result = p.execute(&inputs, &KernelRegistry::scalar()).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), &[14., 32.]);
    assert_eq!(
        result.output(0).unwrap().metadata().shape().dimensions(),
        &[2, 1]
    );
    assert_eq!(result.output(1).unwrap().as_slice(), &[1., 1.]);
    let expected = 1f32 / 2f32.sqrt();
    for &n in result.output(2).unwrap().as_slice() {
        assert!((n - expected).abs() < 1e-6);
    }
    assert_eq!(result.reports()[2].selected.id, "scalar.f32.rms_norm");
}
#[test]
fn forward_self_and_unknown_output_references_fail_at_compilation() {
    for id in [1, 2, usize::MAX] {
        assert!(matches!(
            plan(
                &[&[2]],
                vec![node(Operator::Scale { factor: 1. }, &[id])],
                &[1]
            ),
            Err(RuntimeError::InvalidTensor { .. })
        ));
    }
    assert!(matches!(
        plan(&[&[2]], vec![], &[1]),
        Err(RuntimeError::InvalidTensor { .. })
    ));
}
#[test]
fn operand_counts_ranks_dimensions_and_epsilon_fail_at_compilation() {
    for bad in [
        node(Operator::Add, &[0]),
        node(Operator::Scale { factor: 1. }, &[0, 0]),
        node(Operator::Gemm, &[0, 0]),
        node(Operator::RmsNorm { epsilon: 0. }, &[0, 0]),
        node(Operator::RmsNorm { epsilon: f32::NAN }, &[0, 0]),
    ] {
        assert!(matches!(
            plan(&[&[2]], vec![bad], &[1]),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    assert!(plan(&[&[2], &[3]], vec![node(Operator::Add, &[0, 1])], &[2]).is_err());
    assert!(
        plan(
            &[&[2, 3], &[2, 2]],
            vec![node(Operator::Gemm, &[0, 1])],
            &[2]
        )
        .is_err()
    );
}
#[test]
fn invalid_inputs_fail_without_mutating_borrowed_storage() {
    let p = plan(&[&[2], &[2]], vec![node(Operator::Add, &[0, 1])], &[2]).unwrap();
    let registry = KernelRegistry::scalar();
    assert!(matches!(
        p.execute(&[], &registry),
        Err(RuntimeError::InputCount { .. })
    ));
    let inputs = [tensor(&[2], &[1., 2.]), tensor(&[1], &[3.])];
    assert!(matches!(
        p.execute(&inputs, &registry),
        Err(RuntimeError::InputShape { index: 1 })
    ));
    assert_eq!(inputs[0].as_slice(), &[1., 2.]);
}
#[test]
fn payload_and_metadata_limits_are_enforced() {
    let inputs = [shape(&[2])];
    let nodes = vec![node(Operator::Scale { factor: 1. }, &[0])];
    for limits in [
        PlanLimits {
            max_payload_bytes: 15,
            ..PlanLimits::default()
        },
        PlanLimits {
            max_tensors: 1,
            ..PlanLimits::default()
        },
        PlanLimits {
            max_nodes: 0,
            ..PlanLimits::default()
        },
    ] {
        assert!(matches!(
            ExecutionPlan::new(&inputs, nodes.clone(), vec![TensorId(1)], limits),
            Err(RuntimeError::LimitExceeded(_))
        ));
    }
    let p = ExecutionPlan::new(
        &inputs,
        nodes,
        vec![TensorId(1)],
        PlanLimits {
            max_payload_bytes: 16,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    assert!(
        p.execute(&[tensor(&[2], &[1., 2.])], &KernelRegistry::scalar())
            .is_ok()
    );
}
#[test]
fn retained_input_capacity_is_counted_before_intermediate_allocation() {
    let p = ExecutionPlan::new(
        &[shape(&[1])],
        vec![node(Operator::Scale { factor: 2. }, &[0])],
        vec![TensorId(1)],
        PlanLimits {
            max_payload_bytes: 8,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    let mut data = Vec::with_capacity(32);
    data.push(1.);
    let inputs = [OwnedTensor::from_vec(shape(&[1]), data, 128).unwrap()];
    assert!(matches!(
        p.execute(&inputs, &KernelRegistry::scalar()),
        Err(RuntimeError::LimitExceeded("payload bytes"))
    ));
    assert_eq!(inputs[0].as_slice(), &[1.]);
}
#[test]
fn repeated_and_input_outputs_share_storage_without_copying() {
    let p = plan(&[&[2]], vec![], &[0, 0]).unwrap();
    let inputs = [tensor(&[2], &[3., 4.])];
    let registry = KernelRegistry::scalar();
    let result = p.execute(&inputs, &registry).unwrap();
    assert!(std::ptr::eq(
        result.output(0).unwrap(),
        result.output(1).unwrap()
    ));
    assert!(std::ptr::eq(result.output(0).unwrap(), &inputs[0]));
    assert!(result.reports().is_empty());
    assert_eq!(result.output_count(), 2);
    assert!(result.output(2).is_none());
    assert!(p.tensor_shape(TensorId(1)).is_none());
}
#[test]
fn empty_reductions_and_zero_node_plans_are_defined() {
    let p = plan(
        &[&[2, 0], &[0]],
        vec![node(Operator::Gemv, &[0, 1]), node(Operator::Dot, &[1, 1])],
        &[2, 3],
    )
    .unwrap();
    let inputs = [tensor(&[2, 0], &[]), tensor(&[0], &[])];
    let registry = KernelRegistry::scalar();
    let result = p.execute(&inputs, &registry).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), &[0., 0.]);
    assert_eq!(result.output(1).unwrap().as_slice(), &[0.]);
    let empty = plan(&[], vec![], &[]).unwrap();
    assert_eq!(
        empty
            .execute(&[], &registry)
            .unwrap()
            .retained_payload_bytes(),
        0
    );
}

#[test]
fn input_capacity_that_fits_alone_can_exhaust_intermediate_budget() {
    let p = ExecutionPlan::new(
        &[shape(&[1])],
        vec![node(Operator::Scale { factor: 2. }, &[0])],
        vec![TensorId(1)],
        PlanLimits {
            max_payload_bytes: 8,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    let mut data = Vec::with_capacity(2);
    data.push(1f32);
    let inputs = [OwnedTensor::from_vec(shape(&[1]), data, 8).unwrap()];
    assert!(matches!(
        p.execute(&inputs, &KernelRegistry::scalar()),
        Err(RuntimeError::LimitExceeded("payload bytes"))
    ));
}

#[test]
fn inferred_output_storage_overflow_is_rejected_without_allocating() {
    assert!(
        plan(
            &[&[usize::MAX, 0], &[0, 2]],
            vec![node(Operator::Gemm, &[0, 1])],
            &[2]
        )
        .is_err()
    );
    assert!(plan(&[&[usize::MAX]], vec![], &[0]).is_err());
}

#[test]
fn long_chain_reuses_two_slots_without_in_place_aliasing() {
    let nodes = (0..100)
        .map(|i| node(Operator::Scale { factor: 1. }, &[i]))
        .collect();
    let p = ExecutionPlan::new(
        &[shape(&[4])],
        nodes,
        vec![TensorId(100)],
        PlanLimits {
            max_payload_bytes: 48,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    assert_eq!(p.logical_payload_bytes(), 1616);
    assert_eq!(p.memory_plan().planned_payload_bytes(), 48);
    assert_eq!(p.memory_plan().slot_count(), 2);
    let lives = p.memory_plan().lifetimes();
    for pair in lives.windows(2) {
        assert_ne!(pair[0].slot, pair[1].slot);
    }
    assert_eq!(lives[0].slot, lives[2].slot);
    let inputs = [tensor(&[4], &[1., 2., 3., 4.])];
    let result = p.execute(&inputs, &KernelRegistry::scalar()).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), inputs[0].as_slice());
    assert_eq!(result.retained_payload_bytes(), 48);
    assert_eq!(result.reports().len(), 100);
    let too_small = ExecutionPlan::new(
        &[shape(&[4])],
        (0..100)
            .map(|i| node(Operator::Scale { factor: 1. }, &[i]))
            .collect(),
        vec![TensorId(100)],
        PlanLimits {
            max_payload_bytes: 47,
            ..PlanLimits::default()
        },
    );
    assert!(matches!(
        too_small,
        Err(RuntimeError::LimitExceeded("payload bytes"))
    ));
}

#[test]
fn selected_early_outputs_and_duplicate_outputs_are_pinned() {
    let p = plan(
        &[&[2]],
        (0..6)
            .map(|i| node(Operator::Scale { factor: 2. }, &[i]))
            .collect(),
        &[1, 1, 6],
    )
    .unwrap();
    let lives = p.memory_plan().lifetimes();
    assert!(lives[0].output_pinned);
    assert_eq!(lives[0].live_through, 6);
    assert!(lives[1..].iter().all(|l| l.slot != lives[0].slot));
    let inputs = [tensor(&[2], &[1., 3.])];
    let result = p.execute(&inputs, &KernelRegistry::scalar()).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), &[2., 6.]);
    assert!(std::ptr::eq(
        result.output(0).unwrap(),
        result.output(1).unwrap()
    ));
    assert_eq!(result.output(2).unwrap().as_slice(), &[64., 192.]);
}

#[test]
fn last_use_includes_repeated_operands_and_late_branch_consumers() {
    let p = plan(
        &[&[2]],
        vec![
            node(Operator::Scale { factor: 2. }, &[0]),
            node(Operator::Scale { factor: 3. }, &[1]),
            node(Operator::Add, &[1, 1]),
            node(Operator::Add, &[1, 2]),
        ],
        &[3, 4],
    )
    .unwrap();
    let lives = p.memory_plan().lifetimes();
    assert_eq!(lives[0].live_through, 3);
    for l in &lives[1..] {
        assert_ne!(l.slot, lives[0].slot);
    }
    let inputs = [tensor(&[2], &[1., 2.])];
    let result = p.execute(&inputs, &KernelRegistry::scalar()).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), &[4., 8.]);
    assert_eq!(result.output(1).unwrap().as_slice(), &[8., 16.]);
}

#[test]
fn slots_require_exact_shapes_even_with_equal_element_counts() {
    let p = plan(
        &[&[2], &[1, 2], &[2, 2]],
        vec![
            node(Operator::Scale { factor: 2. }, &[0]), // [2], dead after production
            node(Operator::Gemm, &[1, 2]),              // [1,2], distinct slot
            node(Operator::Scale { factor: 3. }, &[0]), // reuses [2]
        ],
        &[4, 5],
    )
    .unwrap();
    let lives = p.memory_plan().lifetimes();
    assert_ne!(lives[0].slot, lives[1].slot);
    assert_eq!(lives[0].slot, lives[2].slot);
    assert_eq!(lives[0].live_through, 0);
    let inputs = [
        tensor(&[2], &[1., 2.]),
        tensor(&[1, 2], &[1., 2.]),
        tensor(&[2, 2], &[1., 2., 3., 4.]),
    ];
    let result = p.execute(&inputs, &KernelRegistry::scalar()).unwrap();
    assert_eq!(result.output(0).unwrap().as_slice(), &[7., 10.]);
    assert_eq!(result.output(1).unwrap().as_slice(), &[3., 6.]);
}

#[test]
fn zero_byte_slots_obey_lifetimes_and_repeated_execution_has_fresh_state() {
    let p = ExecutionPlan::new(
        &[shape(&[0])],
        (0..10).map(|i| node(Operator::Add, &[i, i])).collect(),
        vec![TensorId(10)],
        PlanLimits {
            max_payload_bytes: 0,
            ..PlanLimits::default()
        },
    )
    .unwrap();
    assert_eq!(p.memory_plan().slot_count(), 2);
    let inputs = [tensor(&[0], &[])];
    let registry = KernelRegistry::scalar();
    for _ in 0..3 {
        let result = p.execute(&inputs, &registry).unwrap();
        assert!(result.output(0).unwrap().as_slice().is_empty());
        assert_eq!(result.retained_payload_bytes(), 0);
    }
}

#[test]
fn generated_dags_match_non_reusing_interpreter_and_disjoint_slot_intervals() {
    let registry = KernelRegistry::scalar();
    for seed in 1..=100u64 {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let mut nodes = Vec::new();
        let mut expected = vec![vec![0.25f32, -0.5, 0.75], vec![0.5f32, 0.25, -0.25]];
        for _ in 0..40 {
            let a = next() as usize % expected.len();
            let b = next() as usize % expected.len();
            let (op, values) = match next() % 3 {
                0 => (
                    Operator::Add,
                    expected[a]
                        .iter()
                        .zip(&expected[b])
                        .map(|(a, b)| a + b)
                        .collect(),
                ),
                1 => (
                    Operator::Multiply,
                    expected[a]
                        .iter()
                        .zip(&expected[b])
                        .map(|(a, b)| a * b)
                        .collect(),
                ),
                _ => (
                    Operator::Scale { factor: 0.5 },
                    expected[a].iter().map(|a| a * 0.5).collect(),
                ),
            };
            let pair = [a, b];
            nodes.push(node(
                op,
                if matches!(op, Operator::Scale { .. }) {
                    std::slice::from_ref(&a)
                } else {
                    &pair
                },
            ));
            expected.push(values);
        }
        let outputs = [0, 5, 15, 41, 5];
        let p = plan(&[&[3], &[3]], nodes, &outputs).unwrap();
        let lives = p.memory_plan().lifetimes();
        for (i, a) in lives.iter().enumerate() {
            for b in &lives[i + 1..] {
                if a.slot == b.slot {
                    assert!(a.live_through < b.produced_at, "seed {seed}: {a:?}, {b:?}");
                }
            }
            if a.output_pinned {
                assert_eq!(a.live_through, lives.len());
            }
        }
        let inputs = [tensor(&[3], &expected[0]), tensor(&[3], &expected[1])];
        for _ in 0..2 {
            let result = p.execute(&inputs, &registry).unwrap();
            for (index, &id) in outputs.iter().enumerate() {
                assert_eq!(
                    result.output(index).unwrap().as_slice(),
                    expected[id],
                    "seed {seed}, tensor {id}"
                );
            }
            assert_eq!(
                result.retained_payload_bytes(),
                p.memory_plan().planned_payload_bytes()
            );
        }
    }
}
