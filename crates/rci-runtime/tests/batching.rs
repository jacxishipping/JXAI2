use rci_kernels::registry::KernelRegistry;
use rci_runtime::batching::{BatchConfig, BatchError, BatchQueue, BatchRequest};
use rci_runtime::cancellation::CancellationToken;
use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, PoolConfig, TensorId, WorkerPool};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;

fn config() -> BatchConfig {
    BatchConfig {
        queue_capacity: 16,
        max_queued_payload_bytes: 4096,
        max_batch_requests: 4,
        max_padded_tokens: 64,
    }
}
fn request(id: usize, key: u64, tokens: u32, bytes: u64) -> BatchRequest<usize> {
    BatchRequest {
        compatibility_key: key,
        tokens,
        payload_bytes: bytes,
        cancellation: CancellationToken::new(),
        payload: id,
    }
}

#[test]
fn oldest_anchor_compatibility_buckets_and_padding_limits_preserve_fifo() {
    let mut queue = BatchQueue::new(config()).unwrap();
    for (id, key, len) in [(0, 7, 17), (1, 8, 18), (2, 7, 8), (3, 7, 20), (4, 7, 31)] {
        queue.try_enqueue(request(id, key, len, 10)).unwrap();
    }
    let batch = queue.select();
    assert_eq!(
        batch.requests.iter().map(|r| r.payload).collect::<Vec<_>>(),
        [0, 3]
    );
    assert_eq!((batch.useful_tokens, batch.padded_tokens), (37, 40));
    assert_eq!(queue.queued_payload_bytes(), 30);
    // New matching work cannot displace the oldest other-model request.
    queue.try_enqueue(request(5, 7, 17, 10)).unwrap();
    assert_eq!(queue.select().requests[0].payload, 1);
    assert_eq!(queue.select().requests[0].payload, 2);
    let last = queue.select();
    assert_eq!(
        last.requests.iter().map(|r| r.payload).collect::<Vec<_>>(),
        [4, 5]
    );
    assert_eq!(last.padded_tokens, 62);
    assert!(queue.is_empty());
    assert_eq!(queue.queued_payload_bytes(), 0);
    assert!(queue.select().requests.is_empty());
}

#[test]
fn rejected_ownership_overflow_configuration_and_cancellation_accounting() {
    for bad in [
        BatchConfig {
            queue_capacity: 0,
            ..config()
        },
        BatchConfig {
            queue_capacity: 1025,
            ..config()
        },
        BatchConfig {
            max_batch_requests: 0,
            ..config()
        },
        BatchConfig {
            max_batch_requests: 17,
            ..config()
        },
        BatchConfig {
            max_padded_tokens: 0,
            ..config()
        },
    ] {
        assert!(matches!(
            BatchQueue::<usize>::new(bad),
            Err(BatchError::InvalidConfig)
        ));
    }
    let mut queue = BatchQueue::new(BatchConfig {
        queue_capacity: 1,
        max_batch_requests: 1,
        max_queued_payload_bytes: u64::MAX,
        ..config()
    })
    .unwrap();
    for len in [0, 65] {
        let error = queue.try_enqueue(request(99, 0, len, 1)).unwrap_err();
        assert_eq!(error.reason, BatchError::InvalidLength);
        assert_eq!(error.request.payload, 99);
    }
    let cancelled = request(98, 0, 1, 1);
    cancelled.cancellation.cancel();
    assert_eq!(
        queue.try_enqueue(cancelled).unwrap_err().reason,
        BatchError::Cancelled
    );
    let accepted = request(0, 0, 1, u64::MAX);
    let controller = accepted.cancellation.clone();
    queue.try_enqueue(accepted).unwrap();
    assert_eq!(
        queue.try_enqueue(request(1, 0, 1, 1)).unwrap_err().reason,
        BatchError::QueueFull
    );
    std::thread::spawn(move || controller.cancel())
        .join()
        .unwrap();
    assert_eq!(queue.queued_payload_bytes(), u64::MAX);
    let selected = queue.select();
    assert!(selected.requests.is_empty());
    assert_eq!(selected.cancelled[0].payload, 0);
    assert_eq!(queue.queued_payload_bytes(), 0);

    let mut queue = BatchQueue::new(BatchConfig {
        max_queued_payload_bytes: u64::MAX,
        ..config()
    })
    .unwrap();
    queue.try_enqueue(request(0, 0, 1, u64::MAX)).unwrap();
    let error = queue.try_enqueue(request(1, 0, 1, 1)).unwrap_err();
    assert_eq!(error.reason, BatchError::PayloadBudgetExceeded);
    assert_eq!(error.request.payload, 1);
    assert_eq!(queue.queued_payload_bytes(), u64::MAX);
}

#[test]
fn schedule_matrix_never_loses_duplicates_or_overcommits_requests() {
    for padded_limit in [1, 2, 7, 32, 63, 64, 129, u64::MAX] {
        for batch_size in [1, 2, 7, 16] {
            let mut queue = BatchQueue::new(BatchConfig {
                max_batch_requests: batch_size,
                max_padded_tokens: padded_limit,
                ..config()
            })
            .unwrap();
            let mut expected = Vec::new();
            for id in 0..16 {
                let len = (1 + (id * 17) % 65) as u32;
                if u64::from(len) <= padded_limit {
                    queue
                        .try_enqueue(request(id, (id % 3) as u64, len, 3))
                        .unwrap();
                    expected.push(id);
                }
            }
            let mut seen = Vec::<usize>::new();
            while !queue.is_empty() {
                let before = queue.len();
                let selected = queue.select();
                assert!(!selected.requests.is_empty());
                assert!(selected.requests.len() <= batch_size);
                assert!(selected.padded_tokens <= padded_limit);
                assert!(selected.useful_tokens <= selected.padded_tokens);
                let first = &selected.requests[0];
                assert_eq!(
                    first.payload,
                    *expected
                        .iter()
                        .filter(|id| !seen.contains(*id))
                        .min()
                        .unwrap()
                );
                for r in &selected.requests {
                    assert_eq!(r.compatibility_key, first.compatibility_key);
                    assert_eq!(r.tokens.ilog2(), first.tokens.ilog2());
                    assert!(!seen.contains(&r.payload));
                    seen.push(r.payload);
                }
                assert_eq!(queue.len(), before - selected.requests.len());
                assert_eq!(queue.queued_payload_bytes(), queue.len() as u64 * 3);
            }
            seen.sort_unstable();
            assert_eq!(seen, expected);
        }
    }
}

#[test]
fn maximum_lengths_and_queue_capacity_keep_products_and_cancellation_exact() {
    let mut queue = BatchQueue::new(BatchConfig {
        queue_capacity: 1024,
        max_batch_requests: 1024,
        max_padded_tokens: u64::MAX,
        max_queued_payload_bytes: 1024,
    })
    .unwrap();
    for id in 0..1024 {
        let r = request(id, 1, u32::MAX, 1);
        if id % 2 == 1 {
            // Cancel after admission so the full sweep must remove entries
            // behind live requests without skipping shifted queue indices.
            let token = r.cancellation.clone();
            queue.try_enqueue(r).unwrap();
            token.cancel();
        } else {
            queue.try_enqueue(r).unwrap();
        }
    }
    assert_eq!(queue.len(), 1024);
    let batch = queue.select();
    assert_eq!(batch.requests.len(), 512);
    assert_eq!(batch.cancelled.len(), 512);
    assert_eq!(batch.padded_tokens, u64::from(u32::MAX) * 512);
    assert_eq!(batch.useful_tokens, batch.padded_tokens);
    for (index, r) in batch.requests.iter().enumerate() {
        assert_eq!(r.payload, index * 2);
    }
    for (index, r) in batch.cancelled.iter().enumerate() {
        assert_eq!(r.payload, index * 2 + 1);
    }
    assert_eq!(queue.queued_payload_bytes(), 0);
    assert!(queue.is_empty());
}

#[test]
fn variable_length_batches_execute_independent_graphs_through_bounded_pool() {
    let mut queue = BatchQueue::new(config()).unwrap();
    for (id, len) in [17, 8, 20, 31, 9, 1].into_iter().enumerate() {
        queue
            .try_enqueue(request(id, 1, len, u64::from(len) * 4))
            .unwrap();
    }
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 4,
        max_payload_bytes: 4096,
    })
    .unwrap();
    let registry = Arc::new(KernelRegistry::new());
    let mut completed = Vec::new();
    while !queue.is_empty() {
        let selected = queue.select();
        let mut jobs = Vec::new();
        for r in selected.requests {
            let shape = TensorShape::new(&[r.tokens as usize]).unwrap();
            let plan = Arc::new(
                ExecutionPlan::new(
                    std::slice::from_ref(&shape),
                    vec![Node {
                        operator: Operator::Scale { factor: 3. },
                        inputs: vec![TensorId(0)],
                    }],
                    vec![TensorId(1)],
                    PlanLimits {
                        max_payload_bytes: 1024,
                        ..PlanLimits::default()
                    },
                )
                .unwrap(),
            );
            let input =
                OwnedTensor::from_vec(shape, vec![r.payload as f32; r.tokens as usize], 1024)
                    .unwrap();
            let oracle = plan
                .execute(std::slice::from_ref(&input), &registry)
                .unwrap();
            let expected = oracle.output(0).unwrap().as_slice().to_vec();
            drop(oracle);
            jobs.push((
                r.payload,
                expected,
                pool.try_submit_cancellable(
                    plan,
                    Arc::clone(&registry),
                    vec![input],
                    r.cancellation,
                )
                .unwrap(),
            ));
        }
        for (id, expected, job) in jobs.into_iter().rev() {
            let output = job.wait().unwrap();
            assert_eq!(output.output(0).unwrap().as_slice(), expected);
            completed.push(id);
        }
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
    completed.sort_unstable();
    assert_eq!(completed, [0, 1, 2, 3, 4, 5]);
}
