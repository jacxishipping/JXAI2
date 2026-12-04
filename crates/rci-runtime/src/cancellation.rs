//! Cooperative one-way request cancellation shared across threads.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Clones share a cancellation flag. There is deliberately no reset: create a
/// fresh token for a retry/new request so another holder cannot lose a signal.
/// Cancellation publishes no request data; the atomic is only a stop flag.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);
impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionPlan, Node, Operator, PlanLimits, RuntimeError, TensorId};
    use rci_kernels::registry::KernelRegistry;
    use rci_tensor::{OwnedTensor, TensorShape};
    #[test]
    fn clones_share_one_way_cross_thread_flag_without_cancelling_other_tokens() {
        let token = CancellationToken::new();
        let observer = token.clone();
        let independent = CancellationToken::new();
        std::thread::spawn(move || token.cancel()).join().unwrap();
        assert!(observer.is_cancelled());
        observer.cancel();
        assert!(observer.is_cancelled());
        assert!(!independent.is_cancelled());
    }
    #[test]
    fn cancellation_at_every_graph_boundary_returns_no_partial_result_and_keeps_inputs() {
        let shape = TensorShape::new(&[2]).unwrap();
        let plan = ExecutionPlan::new(
            &[shape.clone()],
            vec![
                Node {
                    operator: Operator::Scale { factor: 2. },
                    inputs: vec![TensorId(0)],
                },
                Node {
                    operator: Operator::Scale { factor: 3. },
                    inputs: vec![TensorId(1)],
                },
            ],
            vec![TensorId(2)],
            PlanLimits::default(),
        )
        .unwrap();
        let inputs = vec![OwnedTensor::from_vec(shape, vec![1., 2.], 8).unwrap()];
        let registry = KernelRegistry::new();
        // Initial checkpoint, each node boundary and final publication checkpoint.
        for stop in 1..=4 {
            let mut checks = 0;
            let result = plan.execute_storage_controlled(&inputs, &[], &registry, &mut || {
                checks += 1;
                checks == stop
            });
            assert!(matches!(result, Err(RuntimeError::Cancelled)));
            assert_eq!(checks, stop);
            assert_eq!(inputs[0].as_slice(), [1., 2.]);
            assert_eq!(
                plan.execute(&inputs, &registry)
                    .unwrap()
                    .output(0)
                    .unwrap()
                    .as_slice(),
                [6., 12.]
            );
        }
    }
}
