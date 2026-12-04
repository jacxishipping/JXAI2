#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, RuntimeError, SessionState, TensorId,
    WorkerPool,
};
use rci_tensor::TensorShape;
use std::sync::Arc;

fn normalize(x: &[f64], w: &[f32]) -> Vec<f64> {
    let rms = (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64 + f64::from(1e-5f32)).sqrt();
    x.iter()
        .zip(w)
        .map(|(x, w)| x / rms * f64::from(*w))
        .collect()
}
fn project(x: &[f64], w: &[f32], columns: usize) -> Vec<f64> {
    (0..columns)
        .map(|j| {
            x.iter()
                .enumerate()
                .map(|(i, x)| x * f64::from(w[i * columns + j]))
                .sum()
        })
        .collect()
}
fn rotate(x: &mut [f64], heads: usize, d: usize, position: usize) {
    for h in 0..heads {
        for j in 0..d / 2 {
            let angle = position as f64 / 10000f64.powf((2 * j) as f64 / d as f64);
            let (a, b) = (h * d + j, h * d + j + d / 2);
            let (x0, x1) = (x[a], x[b]);
            x[a] = x0 * angle.cos() - x1 * angle.sin();
            x[b] = x0 * angle.sin() + x1 * angle.cos();
        }
    }
}
/// Token-oriented f64 interpreter, independent of plan nodes, reshape kernels,
/// reusable slots and production attention's unnormalized weighted-sum loop.
fn reference(
    f: &transformer::Fixture,
    heads: usize,
    kvheads: usize,
    d: usize,
    hidden: usize,
    layers: usize,
) -> (Vec<f64>, Vec<f64>) {
    let width = heads * d;
    let kvwidth = kvheads * d;
    let weight = |id: usize| f.inputs[id].as_slice();
    let mut residual: Vec<Vec<f64>> = f.tokens[0]
        .as_slice()
        .iter()
        .map(|&id| {
            weight(0)[id as usize * width..(id as usize + 1) * width]
                .iter()
                .map(|&x| f64::from(x))
                .collect()
        })
        .collect();
    for layer in 0..layers {
        let w = 1 + 9 * layer;
        let normalized: Vec<_> = residual.iter().map(|x| normalize(x, weight(w))).collect();
        let mut queries: Vec<_> = normalized
            .iter()
            .map(|x| project(x, weight(w + 1), width))
            .collect();
        let mut keys: Vec<_> = normalized
            .iter()
            .map(|x| project(x, weight(w + 2), kvwidth))
            .collect();
        let values: Vec<_> = normalized
            .iter()
            .map(|x| project(x, weight(w + 3), kvwidth))
            .collect();
        for (t, x) in queries.iter_mut().enumerate() {
            rotate(x, heads, d, t);
        }
        for (t, x) in keys.iter_mut().enumerate() {
            rotate(x, kvheads, d, t);
        }
        let mut next = Vec::new();
        for (t, q) in queries.iter().enumerate() {
            let mut attended = vec![0.; width];
            for h in 0..heads {
                let kv = h / (heads / kvheads);
                let scores: Vec<_> = keys[..=t]
                    .iter()
                    .map(|k| {
                        (0..d).map(|j| q[h * d + j] * k[kv * d + j]).sum::<f64>()
                            * f64::from(1. / (d as f32).sqrt())
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut probabilities: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let denominator: f64 = probabilities.iter().sum();
                for p in &mut probabilities {
                    *p /= denominator;
                }
                for j in 0..d {
                    attended[h * d + j] = probabilities
                        .iter()
                        .enumerate()
                        .map(|(s, p)| p * values[s][kv * d + j])
                        .sum();
                }
            }
            let projected = project(&attended, weight(w + 4), width);
            let attention_residual: Vec<_> = residual[t]
                .iter()
                .zip(projected)
                .map(|(x, y)| x + y)
                .collect();
            let norm = normalize(&attention_residual, weight(w + 5));
            let gate = project(&norm, weight(w + 6), hidden);
            let up = project(&norm, weight(w + 7), hidden);
            let gated: Vec<_> = gate
                .iter()
                .zip(up)
                .map(|(x, y)| x / (1. + (-x).exp()) * y)
                .collect();
            let down = project(&gated, weight(w + 8), width);
            next.push(
                attention_residual
                    .iter()
                    .zip(down)
                    .map(|(x, y)| x + y)
                    .collect(),
            );
        }
        residual = next;
    }
    let logits = residual
        .iter()
        .flat_map(|x| {
            project(
                &normalize(x, weight(1 + layers * 9)),
                weight(2 + layers * 9),
                transformer::VOCABULARY,
            )
        })
        .collect();
    (residual.into_iter().flatten().collect(), logits)
}
fn compare(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            (f64::from(a) - b).abs() < 3e-5 * (1. + b.abs()),
            "{a} != {b}"
        );
    }
}
#[test]
fn full_decoder_matches_independent_f64_reference_for_mha_gqa_mqa_widths_and_depths() {
    let registry = KernelRegistry::new();
    for (heads, kvheads) in [(1, 1), (2, 2), (4, 2), (4, 1)] {
        for d in [2, 4] {
            for length in [1, 3, 7] {
                for layers in [1, 3] {
                    let ids = (0..length).map(|i| (i * 3 % 7) as u32).collect();
                    let f = transformer::fixture(heads, kvheads, d, heads * d + 3, layers, ids)
                        .unwrap();
                    let (hidden, logits) = reference(&f, heads, kvheads, d, heads * d + 3, layers);
                    let result = f
                        .plan
                        .execute_with_tokens(&f.inputs, &f.tokens, &registry)
                        .unwrap();
                    compare(result.output(0).unwrap().as_slice(), &hidden);
                    compare(result.output(1).unwrap().as_slice(), &logits);
                    assert_eq!(result.reports().len(), layers * 19 + 3);
                    assert_eq!(
                        result.retained_payload_bytes(),
                        f.plan.memory_plan().planned_payload_bytes()
                    );
                    assert_eq!(f.plan.memory_plan().workspace_bytes(), length as u64 * 8);
                    assert_eq!(
                        result.output(1).unwrap().metadata().shape().dimensions(),
                        [length, 7]
                    );
                    let expected_embedding: Vec<_> = f.tokens[0]
                        .as_slice()
                        .iter()
                        .flat_map(|&id| {
                            f.inputs[0].as_slice()
                                [id as usize * heads * d..(id as usize + 1) * heads * d]
                                .iter()
                                .copied()
                        })
                        .collect();
                    assert_eq!(result.output(2).unwrap().as_slice(), expected_embedding);
                    assert!(
                        result
                            .reports()
                            .iter()
                            .all(|r| registry.descriptors().any(|d| d.id == r.selected.id))
                    );
                }
            }
        }
    }
}
#[test]
fn future_token_changes_do_not_affect_prefix_logits_and_prefix_execution_matches() {
    let registry = KernelRegistry::new();
    let a = transformer::fixture(4, 2, 2, 11, 3, vec![1, 4, 2, 3]).unwrap();
    let b = transformer::fixture(4, 2, 2, 11, 3, vec![1, 4, 2, 6]).unwrap();
    let prefix = transformer::fixture(4, 2, 2, 11, 3, vec![1, 4, 2]).unwrap();
    let a = a
        .plan
        .execute_with_tokens(&a.inputs, &a.tokens, &registry)
        .unwrap();
    let b = b
        .plan
        .execute_with_tokens(&b.inputs, &b.tokens, &registry)
        .unwrap();
    let prefix = prefix
        .plan
        .execute_with_tokens(&prefix.inputs, &prefix.tokens, &registry)
        .unwrap();
    assert_eq!(
        &a.output(1).unwrap().as_slice()[..21],
        &b.output(1).unwrap().as_slice()[..21]
    );
    assert_eq!(
        &a.output(1).unwrap().as_slice()[..21],
        prefix.output(1).unwrap().as_slice()
    );
    assert_ne!(
        &a.output(1).unwrap().as_slice()[21..],
        &b.output(1).unwrap().as_slice()[21..]
    );
}
#[test]
fn synthetic_decoder_sessions_and_pool_match_direct_and_release_payloads_on_failure() {
    let registry = Arc::new(KernelRegistry::new());
    let f = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2]).unwrap();
    let plan = Arc::new(f.plan);
    let expected = plan
        .execute_with_tokens(&f.inputs, &f.tokens, &registry)
        .unwrap()
        .output(1)
        .unwrap()
        .as_slice()
        .to_vec();
    let mut session = plan.create_session(&registry);
    session.run_with_tokens(f.inputs, f.tokens).unwrap();
    assert_eq!(session.output(1).unwrap().as_slice(), expected);
    assert_eq!(session.retained_payload_bytes(), 2008);
    let mut bad = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2]).unwrap();
    bad.inputs[0].as_mut_slice()[4] = f32::NAN;
    assert!(session.run_with_tokens(bad.inputs, bad.tokens).is_err());
    assert_eq!(session.state(), SessionState::Failed);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert!(session.reports().is_empty());
    let f = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2]).unwrap();
    session.run_with_tokens(f.inputs, f.tokens).unwrap();
    session.reset();
    assert_eq!(session.retained_payload_bytes(), 0);
    for workers in [1, 2, 4] {
        let pool = WorkerPool::new(PoolConfig {
            workers,
            queue_capacity: 2,
            max_payload_bytes: 128 * 1024 * 1024,
        })
        .unwrap();
        let f = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2]).unwrap();
        let result = pool
            .try_submit_with_tokens(Arc::clone(&plan), Arc::clone(&registry), f.inputs, f.tokens)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(result.output(1).unwrap().as_slice(), expected);
        assert_eq!(
            pool.reserved_payload_bytes(),
            result.retained_payload_bytes()
        );
        drop(result);
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
}
#[test]
fn empty_sequences_produce_empty_logits_and_no_attention_scratch() {
    let f = transformer::fixture(2, 1, 2, 6, 2, vec![]).unwrap();
    let result = f
        .plan
        .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
        .unwrap();
    assert_eq!(
        result.output(1).unwrap().metadata().shape().dimensions(),
        [0, 7]
    );
    assert!(result.output(1).unwrap().as_slice().is_empty());
    assert_eq!(f.plan.memory_plan().workspace_bytes(), 0);
}
#[test]
fn decoder_node_compilation_rejects_bad_shapes_arity_parameters_and_overflows() {
    let shape = |d: &[usize]| TensorShape::new(d).unwrap();
    for (operator, dims, ids) in [
        (Operator::AddRows, vec![vec![2, 2], vec![1, 4]], vec![0, 1]),
        (Operator::SwiGluRows, vec![vec![2], vec![2]], vec![0, 1]),
        (
            Operator::RmsNormRows { epsilon: 0. },
            vec![vec![2, 2], vec![2]],
            vec![0, 1],
        ),
        (
            Operator::RmsNormRows { epsilon: 1e-5 },
            vec![vec![2, 2], vec![3]],
            vec![0, 1],
        ),
        (
            Operator::SplitHeads {
                heads: 2,
                head_width: 3,
            },
            vec![vec![2, 4]],
            vec![0],
        ),
        (
            Operator::SplitHeads {
                heads: 0,
                head_width: 2,
            },
            vec![vec![0, 0]],
            vec![0],
        ),
        (
            Operator::SplitHeads {
                heads: usize::MAX,
                head_width: 2,
            },
            vec![vec![0, 0]],
            vec![0],
        ),
        (Operator::MergeHeads, vec![vec![2, 2]], vec![0]),
        (Operator::MergeHeads, vec![vec![0, usize::MAX, 2]], vec![0]),
        (Operator::MergeHeads, vec![vec![0, 0, 2]], vec![0]),
        (
            Operator::SplitHeads {
                heads: 2,
                head_width: 2,
            },
            vec![vec![2, 4]],
            vec![0, 0],
        ),
        (
            Operator::RmsNormRows { epsilon: 1e-5 },
            vec![vec![2, 2]],
            vec![0],
        ),
    ] {
        let shapes: Vec<_> = dims.iter().map(|d| shape(d)).collect();
        assert!(matches!(
            ExecutionPlan::new(
                &shapes,
                vec![Node {
                    operator,
                    inputs: ids.into_iter().map(TensorId).collect()
                }],
                vec![],
                PlanLimits::default()
            ),
            Err(RuntimeError::InvalidNode { .. })
        ));
    }
    assert!(transformer::fixture(3, 2, 2, 6, 1, vec![0]).is_err());
    assert!(transformer::fixture(2, 1, 3, 6, 1, vec![0]).is_err());
    assert!(transformer::fixture(2, 1, 2, 6, 0, vec![0]).is_err());
}
