#[path = "../examples/support/token_scores.rs"]
mod token_scores;
use rci_kernels::{KernelError, registry::KernelRegistry};
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, PoolError, RuntimeError, SessionState,
    TensorId, TokenInput, TokenInputId, WorkerPool,
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;

fn shape(dims: &[usize]) -> TensorShape {
    TensorShape::new(dims).unwrap()
}
fn node(operator: Operator, inputs: &[usize]) -> Node {
    Node {
        operator,
        inputs: inputs.iter().map(|&id| TensorId(id)).collect(),
    }
}
fn token(ids: Vec<u32>) -> TokenInput {
    TokenInput::from_vec(ids, 4096).unwrap()
}
fn tensor(dims: &[usize], data: Vec<f32>) -> OwnedTensor<f32> {
    OwnedTensor::from_vec(shape(dims), data, 4096).unwrap()
}
fn embedding_plan(tokens: usize, width: usize, limit: u64) -> ExecutionPlan {
    ExecutionPlan::new_with_tokens(
        &[shape(&[2, width])],
        &[tokens],
        vec![node(
            Operator::Embedding {
                tokens: TokenInputId(0),
            },
            &[0],
        )],
        vec![TensorId(1)],
        PlanLimits {
            max_payload_bytes: limit,
            ..PlanLimits::default()
        },
    )
    .unwrap()
}
fn close(actual: f32, expected: f64) {
    assert!(
        (f64::from(actual) - expected).abs() <= 2e-6 + 2e-5 * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn token_graph_matches_independent_f64_math_and_reports_all_new_operators() {
    let registry = KernelRegistry::scalar();
    for width in [0, 1, 3, 17] {
        for ids in [vec![0], vec![4, 0, 4], vec![0, 1, 2, 3, 4, 1, 0]] {
            let fixture = token_scores::fixture(width, ids.clone()).unwrap();
            let result = fixture
                .plan
                .execute_with_tokens(&fixture.inputs, &fixture.tokens, &registry)
                .unwrap();
            let mut gates = Vec::new();
            let mut ups = Vec::new();
            for (i, id) in ids.into_iter().enumerate() {
                let row: Vec<f64> = (0..width)
                    .map(|j| f64::from(fixture.inputs[0].as_slice()[id as usize * width + j]))
                    .collect();
                for (j, &expected) in row.iter().enumerate() {
                    close(
                        result.output(0).unwrap().as_slice()[i * width + j],
                        expected,
                    );
                }
                gates.push(
                    row.iter()
                        .enumerate()
                        .map(|(j, &x)| x * f64::from(fixture.inputs[1].as_slice()[j]))
                        .sum::<f64>(),
                );
                ups.push(
                    row.iter()
                        .enumerate()
                        .map(|(j, &x)| x * f64::from(fixture.inputs[2].as_slice()[j]))
                        .sum::<f64>(),
                );
            }
            let activated: Vec<_> = gates.iter().map(|&x| x / (1. + (-x).exp())).collect();
            let gated: Vec<_> = activated.iter().zip(&ups).map(|(a, b)| a * b).collect();
            let max = gated.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = gated.iter().map(|&x| (x - max).exp()).sum();
            for i in 0..gated.len() {
                close(result.output(1).unwrap().as_slice()[i], activated[i]);
                close(result.output(2).unwrap().as_slice()[i], gated[i]);
                close(
                    result.output(3).unwrap().as_slice()[i],
                    (gated[i] - max).exp() / sum,
                );
            }
            assert!(std::ptr::eq(
                result.output(3).unwrap(),
                result.output(4).unwrap()
            ));
            assert_eq!(
                result
                    .reports()
                    .iter()
                    .map(|r| r.selected.id)
                    .collect::<Vec<_>>(),
                [
                    "scalar.f32.embedding",
                    "scalar.f32.gemv",
                    "scalar.f32.gemv",
                    "scalar.f32.silu",
                    "scalar.f32.swiglu",
                    "scalar.f32.softmax"
                ]
            );
            assert_eq!(
                result.token_inputs()[0].as_slice(),
                fixture.tokens[0].as_slice()
            );
            let actual = fixture
                .inputs
                .iter()
                .map(OwnedTensor::allocation_bytes)
                .sum::<u64>()
                + fixture.tokens[0].allocation_bytes()
                + fixture.plan.memory_plan().intermediate_slot_bytes();
            assert_eq!(result.retained_payload_bytes(), actual);
        }
    }
}

#[test]
fn token_input_capacity_and_plan_logical_bytes_are_bounded() {
    let mut ids = Vec::with_capacity(32);
    ids.push(0);
    let capacity = ids.capacity() as u64 * 4;
    assert!(matches!(
        TokenInput::from_vec(ids, capacity - 1),
        Err(RuntimeError::LimitExceeded(_))
    ));
    let mut ids = Vec::with_capacity(32);
    ids.push(0);
    let input = TokenInput::from_vec(ids, capacity).unwrap();
    assert_eq!(input.allocation_bytes(), capacity);
    let plan = embedding_plan(1, 2, 28); // table16 + token4 + output8
    assert_eq!(plan.logical_payload_bytes(), 28);
    assert_eq!(plan.memory_plan().planned_payload_bytes(), 28);
    assert_eq!(plan.token_input_length(TokenInputId(0)), Some(1));
    assert_eq!(plan.token_input_length(TokenInputId(1)), None);
    assert!(matches!(
        plan.execute_with_tokens(
            &[tensor(&[2, 2], vec![1.; 4])],
            &[input],
            &KernelRegistry::scalar()
        ),
        Err(RuntimeError::LimitExceeded(_))
    ));
    assert!(matches!(
        ExecutionPlan::new_with_tokens(
            &[shape(&[2, 2])],
            &[1],
            vec![node(
                Operator::Embedding {
                    tokens: TokenInputId(0)
                },
                &[0]
            )],
            vec![TensorId(1)],
            PlanLimits {
                max_payload_bytes: 27,
                ..PlanLimits::default()
            }
        ),
        Err(RuntimeError::LimitExceeded(_))
    ));
    assert!(matches!(
        ExecutionPlan::new_with_tokens(
            &[],
            &[usize::MAX],
            vec![],
            vec![],
            PlanLimits {
                max_payload_bytes: u64::MAX,
                ..PlanLimits::default()
            }
        ),
        Err(RuntimeError::LimitExceeded(_))
    ));
}

#[test]
fn compilation_rejects_bad_namespaces_arities_shapes_and_token_metadata_limits() {
    for (operator, operands) in [
        (
            Operator::Embedding {
                tokens: TokenInputId(0),
            },
            vec![],
        ),
        (Operator::Silu, vec![0, 0]),
        (Operator::Softmax, vec![0, 0]),
        (Operator::SwiGlu, vec![0]),
    ] {
        assert!(matches!(
            ExecutionPlan::new_with_tokens(
                &[shape(&[2])],
                &[1],
                vec![node(operator, &operands)],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    assert!(matches!(
        ExecutionPlan::new(
            &[shape(&[2, 2])],
            vec![node(
                Operator::Embedding {
                    tokens: TokenInputId(0)
                },
                &[0]
            )],
            vec![],
            PlanLimits::default()
        ),
        Err(RuntimeError::InvalidTokenInput { .. })
    ));
    for (operator, inputs, operands) in [
        (
            Operator::Embedding {
                tokens: TokenInputId(0),
            },
            vec![shape(&[2])],
            vec![0],
        ),
        (Operator::Silu, vec![shape(&[1, 2])], vec![0]),
        (Operator::Softmax, vec![shape(&[1, 2])], vec![0]),
        (Operator::SwiGlu, vec![shape(&[1]), shape(&[2])], vec![0, 1]),
    ] {
        assert!(matches!(
            ExecutionPlan::new_with_tokens(
                &inputs,
                &[1],
                vec![node(operator, &operands)],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    assert!(matches!(
        ExecutionPlan::new_with_tokens(
            &[],
            &[0, 0],
            vec![],
            vec![],
            PlanLimits {
                max_tensors: 1,
                ..PlanLimits::default()
            }
        ),
        Err(RuntimeError::LimitExceeded(_))
    ));
}

#[test]
fn token_count_length_and_late_invalid_ids_fail_preflight_without_mutating_inputs() {
    let plan = embedding_plan(2, 2, 1024);
    let inputs = [tensor(&[2, 2], vec![1., 2., 3., 4.])];
    let registry = KernelRegistry::scalar();
    assert!(matches!(
        plan.execute(&inputs, &registry),
        Err(RuntimeError::TokenInputCount {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        plan.execute_with_tokens(&inputs, &[token(vec![0])], &registry),
        Err(RuntimeError::TokenInputLength { index: 0 })
    ));
    assert!(matches!(
        plan.execute_with_tokens(&inputs, &[token(vec![0, 2])], &registry),
        Err(RuntimeError::Kernel {
            node: 0,
            source: KernelError::InvalidEmbeddingId { index: 1, .. }
        })
    ));
    assert_eq!(inputs[0].as_slice(), [1., 2., 3., 4.]);
    let no_tokens = ExecutionPlan::new(&[], vec![], vec![], PlanLimits::default()).unwrap();
    assert!(matches!(
        no_tokens.execute_with_tokens(&[], &[token(vec![])], &registry),
        Err(RuntimeError::TokenInputCount { .. })
    ));
}

#[test]
fn shared_tokens_are_validated_against_each_table_including_computed_tables() {
    let plan = ExecutionPlan::new_with_tokens(
        &[shape(&[5, 2]), shape(&[2, 2]), shape(&[2, 2])],
        &[1],
        vec![
            node(
                Operator::Embedding {
                    tokens: TokenInputId(0),
                },
                &[0],
            ),
            node(Operator::Gemm, &[1, 2]),
            node(
                Operator::Embedding {
                    tokens: TokenInputId(0),
                },
                &[4],
            ),
        ],
        vec![TensorId(3), TensorId(5)],
        PlanLimits::default(),
    )
    .unwrap();
    let inputs = [
        tensor(&[5, 2], vec![1.; 10]),
        tensor(&[2, 2], vec![2.; 4]),
        tensor(&[2, 2], vec![3.; 4]),
    ];
    assert!(matches!(
        plan.execute_with_tokens(&inputs, &[token(vec![4])], &KernelRegistry::scalar()),
        Err(RuntimeError::Kernel {
            node: 2,
            source: KernelError::InvalidEmbeddingId { vocabulary: 2, .. }
        })
    ));
    let tokens = [token(vec![1])];
    let result = plan
        .execute_with_tokens(&inputs, &tokens, &KernelRegistry::scalar())
        .unwrap();
    assert_eq!(result.output(1).unwrap().as_slice(), [12., 12.]);
}

#[test]
fn empty_tokens_and_zero_width_embeddings_execute_and_validate_ids() {
    let registry = KernelRegistry::scalar();
    let fixture = token_scores::fixture(3, vec![]).unwrap();
    let result = fixture
        .plan
        .execute_with_tokens(&fixture.inputs, &fixture.tokens, &registry)
        .unwrap();
    assert!((0..result.output_count()).all(|i| result.output(i).unwrap().as_slice().is_empty()));
    let plan = embedding_plan(2, 0, 8);
    assert!(matches!(
        plan.execute_with_tokens(&[tensor(&[2, 0], vec![])], &[token(vec![0, 2])], &registry),
        Err(RuntimeError::Kernel {
            source: KernelError::InvalidEmbeddingId { .. },
            ..
        })
    ));
    let inputs = [tensor(&[2, 0], vec![])];
    let tokens = [token(vec![1, 0])];
    let result = plan
        .execute_with_tokens(&inputs, &tokens, &registry)
        .unwrap();
    assert_eq!(
        result.output(0).unwrap().metadata().shape().dimensions(),
        [2, 0]
    );
    assert_eq!(result.retained_payload_bytes(), 8);
}

#[test]
fn sessions_release_token_capacity_on_reset_and_failed_rerun_then_recover() {
    let registry = KernelRegistry::scalar();
    let fixture = token_scores::fixture(3, vec![4, 0, 4]).unwrap();
    let mut session = fixture.plan.create_session(&registry);
    session
        .run_with_tokens(fixture.inputs, fixture.tokens)
        .unwrap();
    assert_eq!(session.state(), SessionState::Completed);
    assert_eq!(session.token_inputs()[0].as_slice(), [4, 0, 4]);
    let fixture = token_scores::fixture(3, vec![0, 1, 5]).unwrap();
    assert!(
        session
            .run_with_tokens(fixture.inputs, fixture.tokens)
            .is_err()
    );
    assert_eq!(session.state(), SessionState::Failed);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert!(session.token_inputs().is_empty());
    assert!(session.reports().is_empty());
    assert_eq!(session.output_count(), 0);
    let fixture = token_scores::fixture(3, vec![1, 2, 3]).unwrap();
    session
        .run_with_tokens(fixture.inputs, fixture.tokens)
        .unwrap();
    session.reset();
    assert_eq!(session.state(), SessionState::Idle);
    assert!(session.token_inputs().is_empty());
    assert_eq!(session.retained_payload_bytes(), 0);
}

#[test]
fn pool_retains_integer_capacity_and_results_outlive_shared_resources() {
    for workers in [1, 2, 4] {
        let fixture = token_scores::fixture(3, vec![4, 0, 4]).unwrap();
        let plan = Arc::new(fixture.plan);
        let registry = Arc::new(KernelRegistry::scalar());
        let expected = plan
            .execute_with_tokens(&fixture.inputs, &fixture.tokens, &registry)
            .unwrap()
            .output(3)
            .unwrap()
            .as_slice()
            .to_vec();
        let pool = WorkerPool::new(PoolConfig {
            workers,
            queue_capacity: 4,
            max_payload_bytes: 128 * 1024 * 1024,
        })
        .unwrap();
        let result = pool
            .try_submit_with_tokens(plan, registry, fixture.inputs, fixture.tokens)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            pool.reserved_payload_bytes(),
            result.retained_payload_bytes()
        );
        assert_eq!(result.token_inputs()[0].as_slice(), [4, 0, 4]);
        assert_eq!(result.output(3).unwrap().as_slice(), expected);
        assert!(std::ptr::eq(
            result.output(3).unwrap(),
            result.output(4).unwrap()
        ));
        drop(pool);
        assert_eq!(result.output(3).unwrap().as_slice(), expected);
    }
}

#[test]
fn pool_rejects_token_errors_before_reservation_and_releases_held_token_bytes() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 28,
    })
    .unwrap();
    let plan = Arc::new(embedding_plan(1, 2, 28));
    let registry = Arc::new(KernelRegistry::scalar());
    let inputs = || vec![tensor(&[2, 2], vec![1.; 4])];
    assert!(matches!(
        pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs()),
        Err(PoolError::Execution(RuntimeError::TokenInputCount { .. }))
    ));
    assert!(matches!(
        pool.try_submit_with_tokens(
            Arc::clone(&plan),
            Arc::clone(&registry),
            inputs(),
            vec![token(vec![0, 1])]
        ),
        Err(PoolError::Execution(RuntimeError::TokenInputLength { .. }))
    ));
    assert!(matches!(
        pool.try_submit_with_tokens(
            Arc::clone(&plan),
            Arc::clone(&registry),
            inputs(),
            vec![token(vec![u32::MAX])]
        ),
        Err(PoolError::Execution(RuntimeError::Kernel { .. }))
    ));
    let mut ids = Vec::with_capacity(32);
    ids.push(0);
    assert!(matches!(
        pool.try_submit_with_tokens(
            Arc::clone(&plan),
            Arc::clone(&registry),
            inputs(),
            vec![token(ids)]
        ),
        Err(PoolError::Execution(RuntimeError::LimitExceeded(_)))
    ));
    assert_eq!(pool.reserved_payload_bytes(), 0);
    let result = pool
        .try_submit_with_tokens(
            Arc::clone(&plan),
            Arc::clone(&registry),
            inputs(),
            vec![token(vec![1])],
        )
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(result.retained_payload_bytes(), 28);
    assert_eq!(pool.reserved_payload_bytes(), 28);
    assert!(matches!(
        pool.try_submit_with_tokens(
            Arc::clone(&plan),
            Arc::clone(&registry),
            inputs(),
            vec![token(vec![0])]
        ),
        Err(PoolError::PayloadBudgetExceeded)
    ));
    drop(result);
    assert_eq!(pool.reserved_payload_bytes(), 0);
    pool.try_submit_with_tokens(plan, registry, inputs(), vec![token(vec![0])])
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(pool.reserved_payload_bytes(), 0);
}

#[test]
fn softmax_failure_after_intermediate_computation_clears_session_and_pool_state() {
    let plan = Arc::new(
        ExecutionPlan::new(
            &[shape(&[2])],
            vec![node(Operator::Silu, &[0]), node(Operator::Softmax, &[1])],
            vec![TensorId(2)],
            PlanLimits {
                max_payload_bytes: 24,
                ..PlanLimits::default()
            },
        )
        .unwrap(),
    );
    let registry = Arc::new(KernelRegistry::scalar());
    let mut session = plan.create_session(&registry);
    session.run(vec![tensor(&[2], vec![0., 1.])]).unwrap();
    assert!(matches!(
        session.run(vec![tensor(&[2], vec![0., f32::INFINITY])]),
        Err(RuntimeError::Kernel {
            node: 1,
            source: KernelError::InvalidSoftmaxValue { index: 1 }
        })
    ));
    assert_eq!(session.state(), SessionState::Failed);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert!(session.reports().is_empty());
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 24,
    })
    .unwrap();
    assert!(matches!(
        pool.try_submit(
            Arc::clone(&plan),
            Arc::clone(&registry),
            vec![tensor(&[2], vec![0., f32::INFINITY])]
        )
        .unwrap()
        .wait(),
        Err(PoolError::Execution(RuntimeError::Kernel { node: 1, .. }))
    ));
    assert_eq!(pool.reserved_payload_bytes(), 0);
    let result = pool
        .try_submit(
            Arc::clone(&plan),
            Arc::clone(&registry),
            vec![tensor(&[2], vec![0., 1.])],
        )
        .unwrap()
        .wait()
        .unwrap();
    close(result.output(0).unwrap().as_slice().iter().sum(), 1.0);
}
