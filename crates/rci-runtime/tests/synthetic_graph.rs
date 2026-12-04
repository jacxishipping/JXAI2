#[path = "../examples/support/feed_forward.rs"]
mod feed_forward;

use rci_kernels::registry::{KernelRegistry, Threading};
use rci_runtime::{RuntimeError, SessionState, WorkerConfig};

// Independent f64 mathematics operates on fixture buffers, never on runtime
// inference, dispatch or scalar kernels. Tolerance allows FP32 accumulation.
fn reference(
    inputs: &[rci_tensor::OwnedTensor<f32>],
    width: usize,
    hidden: usize,
    layers: usize,
) -> (Vec<f64>, f64) {
    let values: Vec<Vec<f64>> = inputs
        .iter()
        .map(|t| t.as_slice().iter().map(|&x| f64::from(x)).collect())
        .collect();
    let mut x = values[0].clone();
    let mv = |matrix: &[f64], v: &[f64], rows: usize, cols: usize| -> Vec<f64> {
        (0..rows)
            .map(|i| (0..cols).map(|j| matrix[i * cols + j] * v[j]).sum())
            .collect()
    };
    for _ in 0..layers {
        let mean = x.iter().map(|x| x * x).sum::<f64>() / width as f64;
        let denom = (mean + f64::from(1e-5f32)).sqrt();
        let norm: Vec<_> = x
            .iter()
            .zip(&values[1])
            .map(|(x, w)| x / denom * w)
            .collect();
        let gate = mv(&values[2], &norm, hidden, width);
        let up = mv(&values[3], &norm, hidden, width);
        let product: Vec<_> = gate.iter().zip(up).map(|(a, b)| a * b).collect();
        let down = mv(&values[4], &product, width, hidden);
        for (x, d) in x.iter_mut().zip(down) {
            *x += d;
        }
    }
    let energy = x.iter().map(|x| x * x).sum();
    (x, energy)
}
fn close(actual: f32, expected: f64) {
    assert!(actual.is_finite());
    assert!(
        (f64::from(actual) - expected).abs() <= 2e-5 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
fn multilayer_graph_matches_independent_f64_math_across_shapes_and_depths() {
    let registry = KernelRegistry::scalar();
    for width in [1, 2, 4, 7] {
        for hidden in [1, 3, 6] {
            for layers in [1, 3, 8] {
                let fixture = feed_forward::fixture(width, hidden, layers).unwrap();
                let (expected, energy) = reference(&fixture.inputs, width, hidden, layers);
                let memory = fixture.plan.memory_plan();
                assert!(memory.planned_payload_bytes() <= memory.logical_payload_bytes());
                if layers > 1 {
                    assert!(memory.planned_payload_bytes() < memory.logical_payload_bytes());
                }
                let direct = fixture
                    .plan
                    .execute_with_config(&fixture.inputs, &registry, WorkerConfig::new(1).unwrap())
                    .unwrap();
                assert_eq!(direct.worker_config().workers(), 1);
                assert_eq!(direct.reports().len(), 6 * layers + 1);
                assert_eq!(
                    direct.retained_payload_bytes(),
                    memory.planned_payload_bytes()
                );
                assert_eq!(
                    direct.output(0).unwrap().as_slice(),
                    fixture.inputs[0].as_slice()
                );
                for (&a, &b) in direct.output(1).unwrap().as_slice().iter().zip(&expected) {
                    close(a, b);
                }
                close(direct.output(2).unwrap().as_slice()[0], energy);
                for (i, report) in direct.reports().iter().enumerate() {
                    let expected = if i == 6 * layers {
                        "scalar.f32.dot"
                    } else {
                        match i % 6 {
                            0 => "scalar.f32.rms_norm",
                            1 | 2 | 4 => "scalar.f32.gemv",
                            3 => "scalar.f32.multiply",
                            _ => "scalar.f32.add",
                        }
                    };
                    assert_eq!(report.selected.id, expected);
                    assert_eq!(report.selected.threading, Threading::SingleThreaded);
                }
                let saved = direct.output(1).unwrap().as_slice().to_vec();
                drop(direct);
                let mut session = fixture
                    .plan
                    .create_session_with_config(&registry, WorkerConfig::new(1).unwrap());
                session.run(fixture.inputs).unwrap();
                assert_eq!(session.output(1).unwrap().as_slice(), saved);
                session.reset();
                assert_eq!(session.state(), SessionState::Idle);
                assert_eq!(session.worker_config().workers(), 1);
                assert_eq!(session.retained_payload_bytes(), 0);
            }
        }
    }
}

#[test]
fn worker_policy_rejects_zero_and_unimplemented_parallelism() {
    for workers in [0, 2, 4, usize::MAX] {
        assert!(
            matches!(WorkerConfig::new(workers), Err(RuntimeError::UnsupportedWorkerCount { requested }) if requested == workers)
        );
    }
    assert_eq!(WorkerConfig::default(), WorkerConfig::new(1).unwrap());
    let fixture = feed_forward::fixture(4, 6, 3).unwrap();
    let registry = KernelRegistry::scalar();
    let implicit = fixture.plan.execute(&fixture.inputs, &registry).unwrap();
    let explicit = fixture
        .plan
        .execute_with_config(&fixture.inputs, &registry, WorkerConfig::new(1).unwrap())
        .unwrap();
    assert_eq!(
        implicit.output(1).unwrap().as_slice(),
        explicit.output(1).unwrap().as_slice()
    );
    let session = fixture.plan.create_session(&registry);
    assert_eq!(session.worker_config(), WorkerConfig::default());
}
