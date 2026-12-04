//! Bounded request-level parallelism. Operators within each request stay serial.
use crate::cancellation::CancellationToken;
use crate::decoder::{DecodeOutput, DecoderError, DecoderWeights, IncrementalDecoder};
use crate::placement::{
    self, NumaObservation, NumaPolicy, PlacementError, PlacementPlan, WorkerBinding, WorkerOptions,
    WorkerPlacement,
};
use crate::{ExecutionPlan, ExecutionStorage, RuntimeError, TokenInput};
use rci_attention::blocks::{KvBlockPool, KvBlockPoolId};
use rci_kernels::registry::{KernelRegistry, SelectionReport};
use rci_tensor::OwnedTensor;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Task = Box<dyn FnOnce() + Send + 'static>;

/// Explicit resource counts, independent of the direct execution worker policy.
/// At most 64 workers and 1024 queued requests are supported. Queue capacity
/// excludes requests already running and caller-retained completed results.
#[derive(Debug, Clone, Copy)]
pub struct PoolConfig {
    pub workers: usize,
    pub queue_capacity: usize,
    /// Maximum reserved payload across queued/active requests and held results.
    /// Pools sharing a PayloadAdmission must specify its same aggregate limit.
    pub max_payload_bytes: u64,
}
/// Point-in-time payload accounting for one aggregate admission domain.
/// Shared decoder weights/slabs are counted by allocation identity, not content.
/// Metadata, caller-owned allocations and independent domains are excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolPayloadStats {
    pub reserved_payload_bytes: u64,
    /// Includes graph reservations and each decoder's private working/retained
    /// payload plus owned token/logit capacities.
    pub private_payload_bytes: u64,
    pub shared_payload_bytes: u64,
    pub shared_allocations: usize,
}
/// Cloneable aggregate admission domain. Default pool construction creates a
/// private domain; pass the same handle to several pools to enforce one cap and
/// one deduplicated weight/slab ledger across their requests and held results.
/// This does not account for unrelated caller owners or arbitrary process RSS.
#[derive(Debug, Clone)]
pub struct PayloadAdmission(Arc<Budget>);
impl PayloadAdmission {
    pub fn new(max_payload_bytes: u64) -> Self {
        Self(Arc::new(Budget {
            reserved: AtomicU64::new(0),
            limit: max_payload_bytes,
            shared: Mutex::new(BTreeMap::new()),
        }))
    }
    pub fn limit_bytes(&self) -> u64 {
        self.0.limit
    }
    pub fn payload_stats(&self) -> PoolPayloadStats {
        self.0.stats()
    }
}
#[derive(Debug)]
pub enum PoolError {
    InvalidConfig,
    PayloadBudgetExceeded,
    AdmissionLimitMismatch { expected: u64, actual: u64 },
    Spawn(std::io::Error),
    Placement(PlacementError),
    QueueFull,
    Disconnected,
    WorkerPanicked,
    Execution(RuntimeError),
}
impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => {
                write!(f, "pool requires 1..=64 workers and 1..=1024 queue slots")
            }
            Self::PayloadBudgetExceeded => write!(f, "pool payload reservation budget exceeded"),
            Self::AdmissionLimitMismatch { expected, actual } => write!(
                f,
                "pool payload limit {actual} differs from shared admission limit {expected}"
            ),
            Self::Spawn(e) => write!(f, "cannot spawn runtime worker: {e}"),
            Self::Placement(e) => write!(f, "worker placement: {e}"),
            Self::QueueFull => write!(f, "runtime request queue is full"),
            Self::Disconnected => write!(f, "runtime worker or result channel disconnected"),
            Self::WorkerPanicked => write!(f, "runtime request panicked"),
            Self::Execution(e) => write!(f, "runtime request: {e}"),
        }
    }
}
impl std::error::Error for PoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn(e) => Some(e),
            Self::Placement(e) => Some(e),
            Self::Execution(e) => Some(e),
            _ => None,
        }
    }
}

/// Fixed worker threads and a bounded FIFO channel. Submission never waits for
/// space. Dropping the pool drains accepted requests and joins all workers; it
/// can block until execution finishes. Cancellation is cooperative; no nested pool.
/// Panics unwinding within a request become a result error; allocation aborts
/// and panic=abort builds cannot be recovered this way.
pub struct WorkerPool {
    sender: Option<mpsc::SyncSender<Task>>,
    workers: Vec<JoinHandle<()>>,
    config: PoolConfig,
    budget: Arc<Budget>,
    placement: PlacementPlan,
    bindings: Vec<WorkerBinding>,
    memory_policies: Vec<NumaObservation>,
}
impl WorkerPool {
    pub fn new(config: PoolConfig) -> Result<Self, PoolError> {
        Self::new_with_placement(config, WorkerPlacement::Inherit)
    }
    /// Verify every worker's requested CPU affinity before returning the pool.
    /// Any startup failure closes the queue and joins already started workers.
    /// NUMA policies select CPUs only; they do not place or migrate allocations.
    pub fn new_with_placement(
        config: PoolConfig,
        placement: WorkerPlacement,
    ) -> Result<Self, PoolError> {
        Self::new_with_options(
            config,
            WorkerOptions {
                placement,
                memory_policy: NumaPolicy::Inherit,
            },
        )
    }
    /// Configure CPU affinity and an independently verified current-thread NUMA
    /// memory policy. Policy applies to future page faults, not existing buffers.
    pub fn new_with_options(config: PoolConfig, options: WorkerOptions) -> Result<Self, PoolError> {
        Self::new_with_admission(
            config,
            options,
            PayloadAdmission::new(config.max_payload_bytes),
        )
    }
    /// Join an explicit aggregate admission domain while retaining this pool's
    /// own worker, queue, affinity and memory-placement configuration.
    pub fn new_with_admission(
        config: PoolConfig,
        options: WorkerOptions,
        admission: PayloadAdmission,
    ) -> Result<Self, PoolError> {
        if !(1..=64).contains(&config.workers) || !(1..=1024).contains(&config.queue_capacity) {
            return Err(PoolError::InvalidConfig);
        }
        if config.max_payload_bytes != admission.limit_bytes() {
            return Err(PoolError::AdmissionLimitMismatch {
                expected: admission.limit_bytes(),
                actual: config.max_payload_bytes,
            });
        }
        options
            .memory_policy
            .validate()
            .map_err(|e| PoolError::Placement(PlacementError::MemoryPolicy(e)))?;
        let plan = options
            .placement
            .plan(config.workers)
            .map_err(PoolError::Placement)?;
        Self::build(
            config,
            plan,
            options.memory_policy,
            placement::initialize,
            admission.0,
        )
    }
    fn build<F>(
        config: PoolConfig,
        placement: PlacementPlan,
        memory_policy: NumaPolicy,
        initialize: F,
        budget: Arc<Budget>,
    ) -> Result<Self, PoolError>
    where
        F: Fn(usize, Option<usize>) -> Result<WorkerBinding, PlacementError>
            + Send
            + Sync
            + 'static,
    {
        if placement.worker_cpu_ids.len() != config.workers {
            return Err(PoolError::InvalidConfig);
        }
        let initialize = Arc::new(initialize);
        let (sender, receiver) = mpsc::sync_channel::<Task>(config.queue_capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut pool = Self {
            sender: Some(sender),
            workers: Vec::new(),
            config,
            budget,
            placement,
            bindings: Vec::new(),
            memory_policies: Vec::new(),
        };
        for index in 0..config.workers {
            let receiver = Arc::clone(&receiver);
            let initialize = initialize.clone();
            let cpu = pool.placement.worker_cpu_ids[index];
            let memory_policy = memory_policy.clone();
            let (ready, readiness) = mpsc::sync_channel(1);
            let worker = thread::Builder::new()
                .name(format!("rci-worker-{index}"))
                .spawn(move || {
                    let result = initialize(index, cpu).and_then(|binding| {
                        let observation = memory_policy
                            .apply_current_thread()
                            .map_err(PlacementError::MemoryPolicy)?;
                        Ok((binding, observation))
                    });
                    let failed = result.is_err();
                    if ready.send(result).is_err() || failed {
                        return;
                    }
                    loop {
                        // Receive serializes queue access only; the guard is released
                        // before task execution so workers execute concurrently.
                        let next = receiver.lock().expect("worker queue lock").recv();
                        match next {
                            Ok(task) => task(),
                            Err(_) => break,
                        }
                    }
                })
                .map_err(PoolError::Spawn)?;
            pool.workers.push(worker);
            let (binding, memory_observation) = readiness
                .recv()
                .map_err(|_| PoolError::WorkerPanicked)?
                .map_err(PoolError::Placement)?;
            pool.bindings.push(binding);
            pool.memory_policies.push(memory_observation);
        }
        Ok(pool)
    }
    pub fn config(&self) -> PoolConfig {
        self.config
    }
    pub fn placement_plan(&self) -> &PlacementPlan {
        &self.placement
    }
    /// Startup snapshots, not a guarantee against later OS cpuset/hotplug changes.
    pub fn worker_bindings(&self) -> &[WorkerBinding] {
        &self.bindings
    }
    /// One observation per worker in worker-index order. Inherit records query
    /// failures without failing startup; explicit policies require verification.
    pub fn worker_memory_policies(&self) -> &[NumaObservation] {
        &self.memory_policies
    }
    /// Current payload reservations, including completed results not yet dropped.
    pub fn reserved_payload_bytes(&self) -> u64 {
        self.budget.reserved.load(Ordering::Acquire)
    }
    /// Join another pool to this same admission domain, or observe reservations
    /// after this pool drops while accepted results remain alive.
    pub fn admission(&self) -> PayloadAdmission {
        PayloadAdmission(self.budget.clone())
    }
    /// Coherent union/private snapshot. The shared ledger lock is held only
    /// while accounting; it is never held during model execution or slab work.
    pub fn payload_stats(&self) -> PoolPayloadStats {
        self.budget.stats()
    }
    /// Move inputs into an independent request. On rejection they are dropped;
    /// on success they live until the returned result or abandoned job drops.
    /// Shared plan/registry Arcs remain alive through execution. Per-plan payload
    /// limits still apply. Admission reserves the entire per-plan payload limit
    /// until execution succeeds, then retains only actual result capacity.
    pub fn try_submit(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
    ) -> Result<JobHandle, PoolError> {
        self.try_submit_with_tokens(plan, registry, inputs, Vec::new())
    }
    /// Submit separate owned u32 token buffers under the same payload lease.
    pub fn try_submit_with_tokens(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        tokens: Vec<TokenInput>,
    ) -> Result<JobHandle, PoolError> {
        self.try_submit_with_tokens_cancellable(
            plan,
            registry,
            inputs,
            tokens,
            CancellationToken::new(),
        )
    }
    pub fn try_submit_cancellable(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        cancellation: CancellationToken,
    ) -> Result<JobHandle, PoolError> {
        self.try_submit_with_tokens_cancellable(plan, registry, inputs, Vec::new(), cancellation)
    }
    /// Cancellation does not remove a queued task. Its payload lease is retained
    /// until a worker dequeues and rejects it; active work checks between nodes.
    pub fn try_submit_with_tokens_cancellable(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        tokens: Vec<TokenInput>,
        cancellation: CancellationToken,
    ) -> Result<JobHandle, PoolError> {
        plan.validate_inputs(&inputs, &tokens)
            .map_err(PoolError::Execution)?;
        if cancellation.is_cancelled() {
            return Err(PoolError::Execution(RuntimeError::Cancelled));
        }
        let lease = Lease::acquire(Arc::clone(&self.budget), plan.limits.max_payload_bytes)?;
        let (sender, receiver) = mpsc::sync_channel(1);
        let worker_cancellation = cancellation.clone();
        let task = Box::new(move || {
            let result = catch_request(|| {
                let storage = plan
                    .execute_storage_cancellable(&inputs, &tokens, &registry, &worker_cancellation)
                    .map_err(PoolError::Execution)?;
                let mut lease = lease;
                lease.shrink(storage.retained_payload_bytes);
                Ok(OwnedExecution {
                    inputs,
                    tokens,
                    storage,
                    _lease: lease,
                })
            });
            // An abandoned handle releases its results rather than blocking a worker.
            let _ = sender.send(result);
        });
        self.enqueue(task)?;
        Ok(JobHandle {
            receiver,
            cancellation,
        })
    }
    /// Execute one owned incremental step on this pool. On any synchronous
    /// rejection, return the entire request unchanged. Admission reserves the
    /// decoder's private step allowance plus retained token capacity. Actual
    /// shared weight/slab owners are charged once across queued/active requests
    /// and held results in this admission domain. Per-decoder limits remain
    /// conservative.
    /// Accepted model errors return the decoder with its state preserved.
    pub fn try_submit_decoder(
        &self,
        request: DecoderRequest,
    ) -> Result<DecoderJobHandle, Box<DecoderRejection>> {
        let submitted = Instant::now();
        if request.cancellation.is_cancelled() {
            return Err(Box::new(DecoderRejection {
                error: PoolError::Execution(RuntimeError::Cancelled),
                request,
            }));
        }
        let token_bytes = (request.tokens.capacity() as u64).checked_mul(4);
        let lease = match token_bytes
            .ok_or(PoolError::PayloadBudgetExceeded)
            .and_then(|bytes| DecoderLease::acquire(self.budget.clone(), &request.decoder, bytes))
        {
            Ok(lease) => lease,
            Err(error) => return Err(Box::new(DecoderRejection { error, request })),
        };
        let token_bytes = token_bytes.expect("validated token payload");
        let cancellation = request.cancellation.clone();
        // Ownership handoff only: the private lock is released before model
        // execution. A rejected task never ran, so its request is still present.
        // This preserves the existing closure queue and its worker lifecycle.
        let slot = Arc::new(Mutex::new(Some(request)));
        let worker_slot = slot.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        let task = Box::new(move || {
            let result = catch_request(|| {
                let mut request = worker_slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("one worker owns each accepted decoder request");
                let started = Instant::now();
                let queue_wait = started.duration_since(submitted);
                let output = request
                    .decoder
                    .step_cancellable(&request.tokens, &request.cancellation);
                let timing = DecoderTiming {
                    queue_wait,
                    execution: started.elapsed(),
                };
                let bytes = request.decoder.retained_payload_bytes()
                    + token_bytes
                    + output
                        .as_ref()
                        .map_or(0, |out| out.logits.allocation_bytes());
                let mut lease = lease;
                lease.shrink(bytes);
                Ok(DecoderExecution {
                    request,
                    output,
                    timing,
                    _lease: lease,
                })
            });
            let _ = sender.send(result);
        });
        if let Err(error) = self.enqueue(task) {
            let request = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .expect("a rejected decoder task has not executed");
            return Err(Box::new(DecoderRejection { error, request }));
        }
        Ok(DecoderJobHandle {
            receiver,
            cancellation,
        })
    }
    fn enqueue(&self, task: Task) -> Result<(), PoolError> {
        self.sender
            .as_ref()
            .ok_or(PoolError::Disconnected)?
            .try_send(task)
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => PoolError::QueueFull,
                mpsc::TrySendError::Disconnected(_) => PoolError::Disconnected,
            })
    }
}
#[derive(Debug)]
struct Budget {
    reserved: AtomicU64,
    limit: u64,
    shared: Mutex<BTreeMap<SharedKey, SharedReservation>>,
}
impl Budget {
    fn stats(&self) -> PoolPayloadStats {
        let ledger = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let shared = ledger.values().map(|entry| entry.bytes).sum::<u64>();
        let reserved = self.reserved.load(Ordering::Acquire);
        PoolPayloadStats {
            reserved_payload_bytes: reserved,
            private_payload_bytes: reserved - shared,
            shared_payload_bytes: shared,
            shared_allocations: ledger.len(),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SharedKey {
    Weights(usize),
    Blocks(KvBlockPoolId),
}
#[derive(Debug)]
struct SharedReservation {
    bytes: u64,
    leases: usize,
}
// Owners stay pinned until DecoderLease::drop unregisters them. IDs cannot be
// recycled while registered, even when the original decoder drops first.
enum SharedAllocation {
    Weights(Arc<DecoderWeights>),
    Blocks { owner: KvBlockPool, bytes: u64 },
}
impl SharedAllocation {
    fn key(&self) -> SharedKey {
        match self {
            Self::Weights(owner) => SharedKey::Weights(Arc::as_ptr(owner) as usize),
            Self::Blocks { owner, .. } => SharedKey::Blocks(owner.allocation_id()),
        }
    }
    fn bytes(&self) -> u64 {
        match self {
            Self::Weights(owner) => owner.retained_payload_bytes(),
            Self::Blocks { bytes, .. } => *bytes,
        }
    }
}
struct DecoderLease {
    private: Lease,
    shared: Vec<SharedAllocation>,
    shared_bytes: u64,
}
impl DecoderLease {
    fn acquire(
        budget: Arc<Budget>,
        decoder: &IncrementalDecoder,
        tokens: u64,
    ) -> Result<Self, PoolError> {
        let weights = decoder.shared_weights();
        let weight_bytes = weights.retained_payload_bytes();
        let mut shared = vec![SharedAllocation::Weights(weights)];
        if let Some(owner) = decoder.shared_block_pool() {
            // Block decoders retain only weights plus the fixed complete slab.
            // No storage lock/stat call is needed, including for poisoned slabs.
            shared.push(SharedAllocation::Blocks {
                owner,
                bytes: decoder.retained_payload_bytes() - weight_bytes,
            });
        }
        let shared_bytes = shared.iter().map(SharedAllocation::bytes).sum::<u64>();
        let private = decoder
            .payload_limit_bytes()
            .checked_sub(shared_bytes)
            .and_then(|n| n.checked_add(tokens))
            .ok_or(PoolError::PayloadBudgetExceeded)?;
        Self::acquire_parts(budget, private, shared, shared_bytes)
    }
    fn acquire_parts(
        budget: Arc<Budget>,
        private: u64,
        shared: Vec<SharedAllocation>,
        shared_bytes: u64,
    ) -> Result<Self, PoolError> {
        let mut ledger = budget
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut additional = private;
        // Validate the entire transaction before changing references or bytes.
        for allocation in &shared {
            match ledger.get(&allocation.key()) {
                Some(entry) => {
                    assert_eq!(
                        entry.bytes,
                        allocation.bytes(),
                        "immutable shared allocation size"
                    );
                    entry
                        .leases
                        .checked_add(1)
                        .ok_or(PoolError::PayloadBudgetExceeded)?;
                }
                None => {
                    additional = additional
                        .checked_add(allocation.bytes())
                        .ok_or(PoolError::PayloadBudgetExceeded)?
                }
            }
        }
        let mut lease = Lease::acquire(budget.clone(), additional)?;
        for allocation in &shared {
            ledger
                .entry(allocation.key())
                .and_modify(|entry| entry.leases += 1)
                .or_insert(SharedReservation {
                    bytes: allocation.bytes(),
                    leases: 1,
                });
        }
        // Move shared-byte responsibility from the temporary aggregate lease
        // to the ledger without subtracting it from the atomic global total.
        lease.bytes = private;
        drop(ledger);
        Ok(Self {
            private: lease,
            shared,
            shared_bytes,
        })
    }
    fn shrink(&mut self, logical_bytes: u64) {
        self.private.shrink(
            logical_bytes
                .checked_sub(self.shared_bytes)
                .expect("retained decoder keeps its immutable shared allocations"),
        );
    }
    fn logical_bytes(&self) -> u64 {
        self.private.bytes + self.shared_bytes
    }
}
impl Drop for DecoderLease {
    fn drop(&mut self) {
        let mut ledger = self
            .private
            .budget
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut released = 0;
        for allocation in &self.shared {
            let key = allocation.key();
            let entry = ledger.get_mut(&key).expect("registered decoder allocation");
            entry.leases -= 1;
            if entry.leases == 0 {
                released += ledger.remove(&key).expect("last allocation lease").bytes;
            }
        }
        self.private
            .budget
            .reserved
            .fetch_sub(released, Ordering::AcqRel);
        // Both owner handles and the private reservation remain alive until
        // this body releases the ledger lock and unregistering is complete.
    }
}
#[derive(Debug)]
struct Lease {
    budget: Arc<Budget>,
    bytes: u64,
}
impl Lease {
    fn acquire(budget: Arc<Budget>, bytes: u64) -> Result<Self, PoolError> {
        budget
            .reserved
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(bytes).filter(|&n| n <= budget.limit)
            })
            .map_err(|_| PoolError::PayloadBudgetExceeded)?;
        Ok(Self { budget, bytes })
    }
    fn shrink(&mut self, bytes: u64) {
        assert!(
            bytes <= self.bytes,
            "execution respects its plan payload limit"
        );
        self.budget
            .reserved
            .fetch_sub(self.bytes - bytes, Ordering::AcqRel);
        self.bytes = bytes;
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.budget.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

fn catch_request<T>(request: impl FnOnce() -> Result<T, PoolError>) -> Result<T, PoolError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(request))
        .unwrap_or(Err(PoolError::WorkerPanicked))
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.sender.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// One request result. Dropping a handle abandons observation, not execution.
pub struct JobHandle {
    receiver: mpsc::Receiver<Result<OwnedExecution, PoolError>>,
    cancellation: CancellationToken,
}
impl JobHandle {
    /// Signal cooperative cancellation. A result already published is preserved.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }
    pub fn wait(self) -> Result<OwnedExecution, PoolError> {
        self.receiver.recv().map_err(|_| PoolError::Disconnected)?
    }
}

/// Owned sequence and one token chunk. Use a fresh cancellation token per
/// step; tokens are one-way. Queue rejection returns these fields unchanged.
pub struct DecoderRequest {
    pub decoder: IncrementalDecoder,
    pub tokens: Vec<u32>,
    pub cancellation: CancellationToken,
}
impl DecoderRequest {
    pub fn new(decoder: IncrementalDecoder, tokens: Vec<u32>) -> Self {
        Self {
            decoder,
            tokens,
            cancellation: CancellationToken::new(),
        }
    }
}
pub struct DecoderRejection {
    pub error: PoolError,
    pub request: DecoderRequest,
}
impl std::fmt::Debug for DecoderRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderRejection")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}
impl std::fmt::Display for DecoderRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl std::error::Error for DecoderRejection {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}
/// Dropping the handle abandons observation; accepted work still runs and its
/// decoder/results are dropped. Cancellation is cooperative, as for graph jobs.
pub struct DecoderJobHandle {
    receiver: mpsc::Receiver<Result<DecoderExecution, PoolError>>,
    cancellation: CancellationToken,
}
impl DecoderJobHandle {
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }
    pub fn wait(self) -> Result<DecoderExecution, PoolError> {
        self.receiver.recv().map_err(|_| PoolError::Disconnected)?
    }
}
/// In-process diagnostic clocks; excludes result transport/observer delay.
#[derive(Debug, Clone, Copy)]
pub struct DecoderTiming {
    /// Submission entry through admission, enqueue and worker handoff.
    pub queue_wait: Duration,
    /// The checked decoder step, including its allocation and kernel work.
    pub execution: Duration,
}
/// A returned model error retains the uncommitted sequence for retry. Panics
/// become PoolError::WorkerPanicked and discard the decoder rather than expose
/// potentially inconsistent state. Retained payload remains admitted while this
/// result is held, even after the pool drops.
pub struct DecoderExecution {
    request: DecoderRequest,
    output: Result<DecodeOutput, DecoderError>,
    timing: DecoderTiming,
    _lease: DecoderLease,
}
impl DecoderExecution {
    pub fn timing(&self) -> DecoderTiming {
        self.timing
    }
    pub fn request(&self) -> &DecoderRequest {
        &self.request
    }
    pub fn output(&self) -> Result<&DecodeOutput, &DecoderError> {
        self.output.as_ref()
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self._lease.logical_bytes()
    }
    /// Request-local retained payload; excludes deduplicated weights/slab.
    pub fn private_payload_bytes(&self) -> u64 {
        self._lease.private.bytes
    }
    /// Full shared payload referenced by this result, also referenced by other
    /// results when owners are shared. The pool charges the union only once.
    pub fn shared_payload_bytes(&self) -> u64 {
        self._lease.shared_bytes
    }
    /// Transfer ownership out of pool admission and release its reservation.
    /// Caller-owned state/results thereafter require caller-side accounting.
    pub fn into_parts(self) -> (DecoderRequest, Result<DecodeOutput, DecoderError>) {
        (self.request, self.output)
    }
}

/// Independent owning result that may outlive the pool, plan and registry.
/// Inputs and slots are moved, not copied; duplicate output IDs share storage.
#[derive(Debug)]
pub struct OwnedExecution {
    inputs: Vec<OwnedTensor<f32>>,
    tokens: Vec<TokenInput>,
    storage: ExecutionStorage,
    _lease: Lease,
}
impl OwnedExecution {
    pub fn token_inputs(&self) -> &[TokenInput] {
        &self.tokens
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.output(&self.inputs, index)
    }
    pub fn output_count(&self) -> usize {
        self.storage.output_locations.len()
    }
    pub fn reports(&self) -> &[SelectionReport] {
        &self.storage.reports
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.storage.retained_payload_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[cfg(target_os = "linux")]
    #[test]
    fn bound_worker_executes_jobs_on_verified_cpu_without_affecting_caller() {
        use rci_hardware::affinity;
        let original = affinity::current_thread_cpus().unwrap();
        let cpu = original[0];
        for placement in [
            WorkerPlacement::Explicit(vec![cpu]),
            WorkerPlacement::Compact,
        ] {
            let pool = WorkerPool::new_with_placement(
                PoolConfig {
                    workers: 1,
                    queue_capacity: 4,
                    max_payload_bytes: 1024,
                },
                placement,
            )
            .unwrap();
            assert_eq!(pool.placement_plan().worker_cpu_ids, [Some(cpu)]);
            let binding = &pool.worker_bindings()[0];
            assert_eq!(binding.worker_index, 0);
            assert_eq!(binding.observed_cpu_ids.as_deref(), Some(&[cpu][..]));
            assert_eq!(binding.startup_cpu_id, Some(cpu));
            for _ in 0..3 {
                let (send, recv) = mpsc::channel();
                pool.enqueue(Box::new(move || {
                    send.send((
                        affinity::current_thread_cpus().unwrap(),
                        affinity::current_cpu_id().unwrap(),
                    ))
                    .unwrap();
                }))
                .unwrap();
                assert_eq!(
                    recv.recv_timeout(Duration::from_secs(5)).unwrap(),
                    (vec![cpu], cpu)
                );
            }
            drop(pool);
            assert_eq!(affinity::current_thread_cpus().unwrap(), original);
        }
    }
    #[test]
    fn initialization_failure_joins_started_workers_and_preserves_error() {
        use std::sync::atomic::AtomicUsize;
        for failure in [0, 1, 2] {
            let panic = failure == 1;
            let lifetime = Arc::new(());
            let owned = lifetime.clone();
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let plan = PlacementPlan {
                allowed_cpu_ids: None,
                worker_cpu_ids: vec![None; 3],
            };
            let result = WorkerPool::build(
                PoolConfig {
                    workers: 3,
                    queue_capacity: 1,
                    max_payload_bytes: 0,
                },
                plan,
                NumaPolicy::Inherit,
                move |index, _| {
                    let _keep = &owned;
                    observed.fetch_add(1, Ordering::SeqCst);
                    if index == 1 {
                        if failure == 2 {
                            return Err(PlacementError::MemoryPolicy(
                                rci_memory::numa::NumaError::Os {
                                    operation: "injected memory policy failure",
                                    source: std::io::Error::from_raw_os_error(1),
                                },
                            ));
                        }
                        assert!(!panic, "injected startup panic");
                        return Err(PlacementError::TopologyUnavailable);
                    }
                    Ok(WorkerBinding {
                        worker_index: index,
                        requested_cpu: None,
                        observed_cpu_ids: None,
                        startup_cpu_id: None,
                    })
                },
                PayloadAdmission::new(0).0,
            );
            if panic {
                assert!(matches!(result, Err(PoolError::WorkerPanicked)));
            } else if failure == 2 {
                assert!(matches!(
                    result,
                    Err(PoolError::Placement(PlacementError::MemoryPolicy(_)))
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(PoolError::Placement(PlacementError::TopologyUnavailable))
                ));
            }
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert_eq!(Arc::strong_count(&lifetime), 1);
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn hosted_worker_first_touches_pages_under_its_verified_memory_policy() {
        use rci_memory::numa::{self, NumaError};
        let unavailable = |e: &NumaError| matches!(e,NumaError::Os{source,..} if matches!(source.kind(),std::io::ErrorKind::PermissionDenied|std::io::ErrorKind::Unsupported));
        let nodes = match numa::allowed_nodes() {
            Ok(nodes) => nodes,
            Err(e) => {
                assert!(unavailable(&e), "{e}");
                return;
            }
        };
        let node = nodes[0];
        let pool = match WorkerPool::new_with_options(
            PoolConfig {
                workers: 1,
                queue_capacity: 1,
                max_payload_bytes: 0,
            },
            WorkerOptions {
                placement: WorkerPlacement::Inherit,
                memory_policy: NumaPolicy::Bind(vec![node]),
            },
        ) {
            Ok(pool) => pool,
            Err(PoolError::Placement(PlacementError::MemoryPolicy(e))) => {
                assert!(unavailable(&e), "{e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let (send, recv) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            send.send(numa::probe_current_thread(4, 1024 * 1024))
                .unwrap();
        }))
        .unwrap();
        match recv.recv_timeout(Duration::from_secs(5)).unwrap() {
            Ok(probe) => {
                assert_eq!(probe.policy.raw_mode, 2);
                assert_eq!(probe.policy.nodes, [node]);
                assert_eq!(probe.node_ids, [node; 4]);
            }
            Err(e) => assert!(unavailable(&e), "{e}"),
        }
    }
    fn decoder_request() -> DecoderRequest {
        use crate::decoder::{DecoderConfig, DecoderWeights};
        use crate::{RopeConfig, RopeLayout};
        use rci_tensor::TensorShape;
        let config = DecoderConfig {
            vocabulary: 7,
            heads: 1,
            kv_heads: 1,
            head_width: 2,
            hidden_width: 3,
            layers: 1,
            context: 8,
            epsilon: 1e-5,
            rope: RopeConfig::new(2, 10000., 1., 8, RopeLayout::SplitHalf).unwrap(),
        };
        let shapes: &[&[usize]] = &[
            &[7, 2],
            &[2],
            &[2, 2],
            &[2, 2],
            &[2, 2],
            &[2, 2],
            &[2],
            &[2, 3],
            &[2, 3],
            &[3, 2],
            &[2],
            &[2, 7],
        ];
        let tensors = shapes
            .iter()
            .map(|dims| OwnedTensor::filled(TensorShape::new(dims).unwrap(), 0.01, 1024).unwrap())
            .collect();
        let weights = DecoderWeights::new(config, tensors, 1024).unwrap();
        DecoderRequest::new(
            IncrementalDecoder::new(weights, 1024 * 1024).unwrap(),
            vec![1],
        )
    }
    fn block_worker(pool: &WorkerPool) -> mpsc::Sender<()> {
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            // Disconnection during assertion unwinding must also release it.
            let _ = wait.recv_timeout(Duration::from_secs(30));
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        release
    }
    #[test]
    fn decoder_union_admission_counts_owner_identity_and_rolls_back_exactly() {
        use rci_attention::blocks::KvBlockConfig;
        const STEP: u64 = 1024 * 1024;
        for blocked in [false, true] {
            for same_weights in [false, true] {
                for same_slab in [false, true] {
                    for short in [false, true] {
                        let weights = decoder_request().decoder.shared_weights();
                        let other = if same_weights {
                            weights.clone()
                        } else {
                            decoder_request().decoder.shared_weights()
                        };
                        let cfg = KvBlockConfig::new(16, 2, 1, 2, 2).unwrap();
                        let slab = KvBlockPool::new(cfg, STEP).unwrap();
                        let other_slab = if same_slab {
                            slab.clone()
                        } else {
                            KvBlockPool::new(cfg, STEP).unwrap()
                        };
                        let w = weights.retained_payload_bytes();
                        assert_eq!(other.retained_payload_bytes(), w);
                        let s = if blocked {
                            slab.stats().unwrap().retained_payload_bytes
                        } else {
                            0
                        };
                        let shared = w * if same_weights { 1 } else { 2 }
                            + s * if same_slab { 1 } else { 2 };
                        let private = STEP - w - s + 4;
                        let needed = 2 * private + shared;
                        let pool = WorkerPool::new(PoolConfig {
                            workers: 1,
                            queue_capacity: 2,
                            max_payload_bytes: needed - u64::from(short),
                        })
                        .unwrap();
                        let release = block_worker(&pool);
                        let make = |weights, slab| {
                            DecoderRequest::new(
                                if blocked {
                                    IncrementalDecoder::new_shared_with_block_pool(
                                        weights, STEP, slab,
                                    )
                                } else {
                                    IncrementalDecoder::new_shared(weights, STEP)
                                }
                                .unwrap(),
                                vec![1],
                            )
                        };
                        let first = pool
                            .try_submit_decoder(make(weights.clone(), slab))
                            .unwrap();
                        let before = pool.payload_stats();
                        assert_eq!(before.reserved_payload_bytes, STEP + 4);
                        let second = pool.try_submit_decoder(make(other, other_slab));
                        if short {
                            let rejected = second.err().expect("one byte below union must reject");
                            assert!(matches!(rejected.error, PoolError::PayloadBudgetExceeded));
                            assert_eq!(rejected.request.tokens, [1]);
                            assert!(rejected.request.decoder.is_empty());
                            assert_eq!(pool.payload_stats(), before);
                            release.send(()).unwrap();
                            drop(first.wait().unwrap());
                        } else {
                            let second = second.unwrap();
                            assert_eq!(
                                pool.payload_stats(),
                                PoolPayloadStats {
                                    reserved_payload_bytes: needed,
                                    private_payload_bytes: private * 2,
                                    shared_payload_bytes: shared,
                                    shared_allocations: if same_weights { 1 } else { 2 }
                                        + if blocked {
                                            if same_slab { 1 } else { 2 }
                                        } else {
                                            0
                                        },
                                }
                            );
                            release.send(()).unwrap();
                            let a = first.wait().unwrap();
                            let b = second.wait().unwrap();
                            assert_eq!(
                                a.output().unwrap().logits.as_slice(),
                                b.output().unwrap().logits.as_slice()
                            );
                            assert_eq!(a.shared_payload_bytes(), w + s);
                            assert_eq!(
                                a.retained_payload_bytes(),
                                a.private_payload_bytes() + w + s
                            );
                            assert_eq!(
                                pool.reserved_payload_bytes(),
                                a.private_payload_bytes() + b.private_payload_bytes() + shared
                            );
                            let parts = a.into_parts();
                            // Transferred external owners no longer participate.
                            assert_eq!(pool.reserved_payload_bytes(), b.retained_payload_bytes());
                            let admission = pool.admission();
                            drop(pool);
                            assert_eq!(
                                admission.payload_stats().reserved_payload_bytes,
                                b.retained_payload_bytes()
                            );
                            drop(b);
                            assert_eq!(admission.payload_stats().reserved_payload_bytes, 0);
                            assert_eq!(admission.payload_stats().shared_allocations, 0);
                            drop(parts);
                            continue;
                        }
                        assert_eq!(pool.payload_stats().reserved_payload_bytes, 0);
                        assert_eq!(pool.payload_stats().shared_allocations, 0);
                    }
                }
            }
        }
    }
    #[test]
    fn shared_decoder_queue_rejection_preserves_live_owner_registration() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 4 * 1024 * 1024,
        })
        .unwrap();
        let release = block_worker(&pool);
        let request = decoder_request();
        let weights = request.decoder.shared_weights();
        let first = pool.try_submit_decoder(request).unwrap();
        let before = pool.payload_stats();
        let request = DecoderRequest::new(
            IncrementalDecoder::new_shared(weights.clone(), 1024 * 1024).unwrap(),
            vec![1],
        );
        let rejected = pool.try_submit_decoder(request).err().unwrap();
        assert!(matches!(rejected.error, PoolError::QueueFull));
        assert_eq!(pool.payload_stats(), before);
        assert!(Arc::ptr_eq(
            &weights,
            &rejected.request.decoder.shared_weights()
        ));
        first.cancel();
        release.send(()).unwrap();
        let result = first.wait().unwrap();
        assert!(matches!(result.output(), Err(DecoderError::Cancelled)));
        drop(result);
        assert_eq!(pool.payload_stats().shared_allocations, 0);
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
    #[test]
    fn shared_decoder_and_graph_atomic_cap_survives_contention_overflow_and_unwind() {
        use std::sync::Barrier;
        let weights = decoder_request().decoder.shared_weights();
        let w = weights.retained_payload_bytes();
        let admission = PayloadAdmission::new(w + 64);
        let budget = admission.0.clone();
        let graph = Lease::acquire(budget.clone(), 16).unwrap();
        let barrier = Arc::new(Barrier::new(17));
        let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..16 {
            let (barrier, budget, weights, accepted) = (
                barrier.clone(),
                budget.clone(),
                weights.clone(),
                accepted.clone(),
            );
            threads.push(thread::spawn(move || {
                barrier.wait();
                let lease = DecoderLease::acquire_parts(
                    budget,
                    8,
                    vec![SharedAllocation::Weights(weights)],
                    w,
                );
                if lease.is_ok() {
                    accepted.fetch_add(1, Ordering::SeqCst);
                } else {
                    assert!(matches!(lease, Err(PoolError::PayloadBudgetExceeded)));
                }
                barrier.wait();
                barrier.wait();
                drop(lease);
            }));
        }
        barrier.wait();
        barrier.wait();
        assert_eq!(accepted.load(Ordering::SeqCst), 6);
        assert_eq!(
            admission.payload_stats(),
            PoolPayloadStats {
                reserved_payload_bytes: w + 64,
                private_payload_bytes: 64,
                shared_payload_bytes: w,
                shared_allocations: 1
            }
        );
        barrier.wait();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(admission.payload_stats().reserved_payload_bytes, 16);
        drop(graph);
        assert_eq!(admission.payload_stats().reserved_payload_bytes, 0);
        let overflow = DecoderLease::acquire_parts(
            budget.clone(),
            u64::MAX,
            vec![SharedAllocation::Weights(weights.clone())],
            w,
        );
        assert!(matches!(overflow, Err(PoolError::PayloadBudgetExceeded)));
        let unwind: Result<(), PoolError> = catch_request(|| {
            let _lease = DecoderLease::acquire_parts(
                budget.clone(),
                8,
                vec![SharedAllocation::Weights(weights.clone())],
                w,
            )?;
            panic!("injected decoder panic");
        });
        assert!(matches!(unwind, Err(PoolError::WorkerPanicked)));
        assert_eq!(admission.payload_stats().shared_allocations, 0);
        assert_eq!(admission.payload_stats().reserved_payload_bytes, 0);
        assert_eq!(Arc::strong_count(&weights), 1);
    }
    #[test]
    fn decoder_queue_rejection_returns_ownership_and_queued_cancellation_releases_admission() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 4 * 1024 * 1024,
        })
        .unwrap();
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let job = pool.try_submit_decoder(decoder_request()).unwrap();
        let reserved = pool.reserved_payload_bytes();
        assert_eq!(reserved, 1024 * 1024 + 4);
        job.cancellation_token().cancel();
        let request = decoder_request();
        let original = request.tokens.as_ptr();
        let rejected = pool.try_submit_decoder(request).err().unwrap();
        assert!(matches!(rejected.error, PoolError::QueueFull));
        assert_eq!(rejected.request.tokens.as_ptr(), original);
        assert_eq!(rejected.request.tokens, [1]);
        assert_eq!(rejected.request.decoder.len(), 0);
        assert_eq!(pool.reserved_payload_bytes(), reserved);
        release.send(()).unwrap();
        let cancelled = job.wait().unwrap();
        assert!(matches!(cancelled.output(), Err(DecoderError::Cancelled)));
        assert_eq!(cancelled.request().decoder.len(), 0);
        assert_eq!(
            pool.reserved_payload_bytes(),
            cancelled.retained_payload_bytes()
        );
        drop(cancelled);
        assert_eq!(pool.reserved_payload_bytes(), 0);
        let success = pool
            .try_submit_decoder(rejected.request)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(success.request().decoder.len(), 1);
        drop(success);
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
    #[test]
    fn decoder_disconnect_returns_request_and_abandoned_job_drops_weights_and_leases() {
        let mut disconnected = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 2 * 1024 * 1024,
        })
        .unwrap();
        disconnected.sender.take();
        let rejected = disconnected
            .try_submit_decoder(decoder_request())
            .err()
            .unwrap();
        assert!(matches!(rejected.error, PoolError::Disconnected));
        assert!(rejected.request.decoder.is_empty());
        assert_eq!(disconnected.reserved_payload_bytes(), 0);
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 2 * 1024 * 1024,
        })
        .unwrap();
        let budget = pool.budget.clone();
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let request = decoder_request();
        let weights = request.decoder.shared_weights();
        let job = pool.try_submit_decoder(request).unwrap();
        assert_eq!(Arc::strong_count(&weights), 3);
        drop(job);
        release.send(()).unwrap();
        drop(pool);
        assert_eq!(Arc::strong_count(&weights), 1);
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
    }
    #[test]
    fn graph_and_decoder_jobs_share_one_payload_budget() {
        let limit = 1024 * 1024 + 4;
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 2,
            max_payload_bytes: limit,
        })
        .unwrap();
        let result = pool
            .try_submit_decoder(decoder_request())
            .unwrap()
            .wait()
            .unwrap();
        let shape = rci_tensor::TensorShape::new(&[2]).unwrap();
        let plan = Arc::new(
            ExecutionPlan::new(
                &[shape.clone()],
                vec![],
                vec![crate::TensorId(0)],
                crate::PlanLimits {
                    max_payload_bytes: limit,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let registry = Arc::new(KernelRegistry::new());
        let inputs = || vec![OwnedTensor::filled(shape.clone(), 1f32, 8).unwrap()];
        assert!(matches!(
            pool.try_submit(plan.clone(), registry.clone(), inputs()),
            Err(PoolError::PayloadBudgetExceeded)
        ));
        drop(result);
        let result = pool
            .try_submit(plan, registry, inputs())
            .unwrap()
            .wait()
            .unwrap();
        let rejected = pool.try_submit_decoder(decoder_request()).err().unwrap();
        assert!(matches!(rejected.error, PoolError::PayloadBudgetExceeded));
        drop(result);
        let result = pool
            .try_submit_decoder(rejected.request)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            pool.reserved_payload_bytes(),
            result.retained_payload_bytes()
        );
        drop(result);
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }
    #[test]
    fn queued_cancellation_retains_admission_until_dequeued_then_releases_all_payload() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 32,
        })
        .unwrap();
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let shape = rci_tensor::TensorShape::new(&[2]).unwrap();
        let plan = Arc::new(
            ExecutionPlan::new(
                &[shape.clone()],
                vec![],
                vec![crate::TensorId(0)],
                crate::PlanLimits {
                    max_payload_bytes: 16,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let registry = Arc::new(KernelRegistry::new());
        let input = || vec![OwnedTensor::from_vec(shape.clone(), vec![1., 2.], 8).unwrap()];
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            pool.try_submit_cancellable(plan.clone(), registry.clone(), input(), cancelled),
            Err(PoolError::Execution(RuntimeError::Cancelled))
        ));
        assert_eq!(pool.reserved_payload_bytes(), 0);
        let job = pool
            .try_submit(plan.clone(), registry.clone(), input())
            .unwrap();
        let token = job.cancellation_token();
        std::thread::spawn(move || token.cancel()).join().unwrap();
        job.cancel(); // Idempotent and shares the same flag.
        assert_eq!(pool.reserved_payload_bytes(), 16);
        assert!(matches!(
            pool.try_submit(plan.clone(), registry.clone(), input()),
            Err(PoolError::QueueFull)
        ));
        assert_eq!(pool.reserved_payload_bytes(), 16);
        release.send(()).unwrap();
        assert!(matches!(
            job.wait(),
            Err(PoolError::Execution(RuntimeError::Cancelled))
        ));
        assert_eq!(pool.reserved_payload_bytes(), 0);
        let next = pool
            .try_submit(plan, registry, input())
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(next.output(0).unwrap().as_slice(), [1., 2.]);
        assert_eq!(pool.reserved_payload_bytes(), 8);
        drop(next);
        assert_eq!(pool.reserved_payload_bytes(), 0);
    }

    #[test]
    fn queue_rejection_and_abandoned_result_release_reservations() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 32,
        })
        .unwrap();
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let shape = rci_tensor::TensorShape::new(&[2]).unwrap();
        let plan = Arc::new(
            ExecutionPlan::new(
                &[shape.clone()],
                vec![],
                vec![crate::TensorId(0)],
                crate::PlanLimits {
                    max_payload_bytes: 16,
                    ..crate::PlanLimits::default()
                },
            )
            .unwrap(),
        );
        let registry = Arc::new(KernelRegistry::new());
        let input = || vec![OwnedTensor::from_vec(shape.clone(), vec![1f32, 2.], 8).unwrap()];
        let job = pool
            .try_submit(Arc::clone(&plan), Arc::clone(&registry), input())
            .unwrap();
        assert_eq!(pool.reserved_payload_bytes(), 16);
        assert!(matches!(
            pool.try_submit(plan, registry, input()),
            Err(PoolError::QueueFull)
        ));
        assert_eq!(pool.reserved_payload_bytes(), 16);
        drop(job);
        let budget = Arc::clone(&pool.budget);
        release.send(()).unwrap();
        drop(pool);
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
    }

    #[test]
    fn concurrent_admission_cannot_exceed_budget_and_panics_release_leases() {
        let budget = Arc::new(Budget {
            reserved: AtomicU64::new(0),
            limit: 64,
            shared: Mutex::new(BTreeMap::new()),
        });
        let barrier = Arc::new(std::sync::Barrier::new(17));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let budget = Arc::clone(&budget);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let lease = Lease::acquire(budget, 8);
                barrier.wait();
                barrier.wait();
                lease.is_ok()
            }));
        }
        barrier.wait();
        assert_eq!(budget.reserved.load(Ordering::Acquire), 64);
        barrier.wait();
        assert_eq!(
            handles
                .into_iter()
                .map(|h| usize::from(h.join().unwrap()))
                .sum::<usize>(),
            8
        );
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
        let lease = Lease::acquire(Arc::clone(&budget), 64).unwrap();
        let result = catch_request::<()>(move || {
            let _lease = lease;
            panic!("lease unwind");
        });
        assert!(matches!(result, Err(PoolError::WorkerPanicked)));
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
    }

    #[test]
    fn request_panic_is_reported_and_worker_accepts_the_next_task() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 2,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (done, results) = mpsc::channel();
        let first = done.clone();
        pool.enqueue(Box::new(move || {
            first
                .send(catch_request::<usize>(|| panic!("injected request panic")))
                .unwrap();
        }))
        .unwrap();
        pool.enqueue(Box::new(move || {
            done.send(catch_request(|| Ok(7))).unwrap();
        }))
        .unwrap();
        assert!(matches!(
            results.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(PoolError::WorkerPanicked)
        ));
        assert_eq!(
            results
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap(),
            7
        );
    }

    #[test]
    fn saturation_is_nonblocking_and_worker_count_bounds_concurrent_tasks() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 2,
            queue_capacity: 1,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (started, starts) = mpsc::channel();
        let mut releases = Vec::new();
        for _ in 0..2 {
            let (release, wait) = mpsc::channel();
            releases.push(release);
            let started = started.clone();
            pool.enqueue(Box::new(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            }))
            .unwrap();
            starts.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        let (finished, finishes) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            finished.send(()).unwrap();
        }))
        .unwrap();
        assert!(matches!(
            pool.enqueue(Box::new(|| {})),
            Err(PoolError::QueueFull)
        ));
        assert!(matches!(
            finishes.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        for release in releases {
            release.send(()).unwrap();
        }
        finishes.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(pool);
    }

    #[test]
    fn dropping_pool_drains_accepted_tasks_and_joins_workers() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 4,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (done, completed) = mpsc::channel();
        for i in 0..4 {
            let done = done.clone();
            pool.enqueue(Box::new(move || {
                done.send(i).unwrap();
            }))
            .unwrap();
        }
        drop(done);
        drop(pool);
        assert_eq!(completed.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
}
