//! Bounded, oldest-first length bucketing for independently owned requests.
//! This forms batches; it does not fuse operators or execute their payloads.
use crate::cancellation::CancellationToken;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    /// Pending requests only; 1..=1024.
    pub queue_capacity: usize,
    pub max_queued_payload_bytes: u64,
    /// 1..=queue_capacity.
    pub max_batch_requests: usize,
    /// Maximum `largest request length * batch size`, including padding.
    pub max_padded_tokens: u64,
}

/// A caller-owned request. Equal compatibility keys must mean the same model,
/// execution phase, dtype/layout and other requirements of the downstream runner.
#[derive(Debug)]
pub struct BatchRequest<T> {
    pub compatibility_key: u64,
    /// Nonzero work length, e.g. prompt tokens. No padding is allocated here.
    pub tokens: u32,
    /// Caller-provided retained payload estimate, not an allocator measurement.
    pub payload_bytes: u64,
    pub cancellation: CancellationToken,
    pub payload: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchError {
    InvalidConfig,
    InvalidLength,
    Cancelled,
    QueueFull,
    PayloadBudgetExceeded,
}
impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidConfig => "batching requires 1..=1024 queue slots, a positive token limit and a batch size within queue capacity",
            Self::InvalidLength => "request length must be nonzero and fit the batch token limit",
            Self::Cancelled => "batch request already cancelled",
            Self::QueueFull => "batch request queue is full",
            Self::PayloadBudgetExceeded => "batch queue payload estimate budget exceeded",
        })
    }
}
impl std::error::Error for BatchError {}

/// Rejection preserves ownership, allowing the caller to retry or shed load.
#[derive(Debug)]
pub struct BatchRejection<T> {
    pub reason: BatchError,
    pub request: BatchRequest<T>,
}

#[derive(Debug)]
pub struct BatchSelection<T> {
    /// FIFO order within the chosen compatibility key and power-of-two bucket.
    pub requests: Vec<BatchRequest<T>>,
    /// Queued cancellations removed during this selection, in queue order.
    pub cancelled: Vec<BatchRequest<T>>,
    pub padded_tokens: u64,
    pub useful_tokens: u64,
}

/// Single-owner scheduler; callers may protect it with a mutex if needed.
/// Every selection anchors on the oldest live request, so new arrivals cannot
/// indefinitely starve an older bucket. There is no timer or implicit waiting.
pub struct BatchQueue<T> {
    config: BatchConfig,
    pending: VecDeque<BatchRequest<T>>,
    queued_payload_bytes: u64,
}
impl<T> BatchQueue<T> {
    pub fn new(config: BatchConfig) -> Result<Self, BatchError> {
        if !(1..=1024).contains(&config.queue_capacity)
            || !(1..=config.queue_capacity).contains(&config.max_batch_requests)
            || config.max_padded_tokens == 0
        {
            return Err(BatchError::InvalidConfig);
        }
        Ok(Self {
            config,
            pending: VecDeque::new(),
            queued_payload_bytes: 0,
        })
    }
    pub fn len(&self) -> usize {
        self.pending.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
    pub fn queued_payload_bytes(&self) -> u64 {
        self.queued_payload_bytes
    }
    /// Cancelled queued entries keep their reservation until `select` removes
    /// them. Admission never silently destroys accepted or rejected payloads.
    pub fn try_enqueue(&mut self, request: BatchRequest<T>) -> Result<(), BatchRejection<T>> {
        let next_bytes = self.queued_payload_bytes.checked_add(request.payload_bytes);
        let reason =
            if request.tokens == 0 || u64::from(request.tokens) > self.config.max_padded_tokens {
                Some(BatchError::InvalidLength)
            } else if request.cancellation.is_cancelled() {
                Some(BatchError::Cancelled)
            } else if self.len() == self.config.queue_capacity {
                Some(BatchError::QueueFull)
            } else if next_bytes.is_none_or(|n| n > self.config.max_queued_payload_bytes) {
                Some(BatchError::PayloadBudgetExceeded)
            } else {
                None
            };
        if let Some(reason) = reason {
            return Err(BatchRejection { reason, request });
        }
        self.queued_payload_bytes = next_bytes.expect("checked admission");
        self.pending.push_back(request);
        Ok(())
    }
    /// Remove cancellations, then select compatible requests in the oldest
    /// request's [2^k, 2^(k+1)) bucket. A request that cannot fit ends the scan
    /// for that bucket, preserving its FIFO order. Other buckets stay queued.
    /// Reservations transfer out of this queue with the returned owned requests.
    /// The downstream executor must enforce its own active/result memory budget.
    pub fn select(&mut self) -> BatchSelection<T> {
        let mut selection = BatchSelection {
            requests: Vec::new(),
            cancelled: Vec::new(),
            padded_tokens: 0,
            useful_tokens: 0,
        };
        let mut index = 0;
        while index < self.pending.len() {
            if self.pending[index].cancellation.is_cancelled() {
                let request = self.remove(index);
                selection.cancelled.push(request);
            } else {
                index += 1;
            }
        }
        let Some(first) = self.pending.front() else {
            return selection;
        };
        let key = first.compatibility_key;
        let bucket = first.tokens.ilog2();
        let mut largest = 0u64;
        index = 0;
        while index < self.pending.len()
            && selection.requests.len() < self.config.max_batch_requests
        {
            let request = &self.pending[index];
            if request.compatibility_key != key || request.tokens.ilog2() != bucket {
                index += 1;
                continue;
            }
            let next_largest = largest.max(u64::from(request.tokens));
            // u32 lengths and at most 1024 requests make this product fit u64.
            let padded = next_largest * (selection.requests.len() as u64 + 1);
            if padded > self.config.max_padded_tokens {
                break;
            }
            let request = self.remove(index);
            largest = next_largest;
            selection.padded_tokens = padded;
            selection.useful_tokens += u64::from(request.tokens);
            selection.requests.push(request);
        }
        selection
    }
    fn remove(&mut self, index: usize) -> BatchRequest<T> {
        let request = self.pending.remove(index).expect("queue index in range");
        self.queued_payload_bytes -= request.payload_bytes;
        request
    }
}
