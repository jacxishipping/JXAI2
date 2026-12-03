//! Checked sequential FP32 execution plans over the built-in kernel registry.
//! Plans use single-assignment tensor IDs: inputs first, then one result per
//! node in declaration order. Forward references and cycles are rejected.
//! Lifetime analysis reuses exact-shape intermediate buffers after their final
//! consumer, while pinning selected outputs. Sessions own per-run inputs and
//! results with explicit reset. A bounded pool runs independent requests; model
//! execution is not implemented.
//!
//! ```
//! use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, TensorId};
//! use rci_tensor::{OwnedTensor, TensorShape};
//! use rci_kernels::registry::KernelRegistry;
//! let shape = TensorShape::new(&[2])?;
//! let plan = ExecutionPlan::new(&[shape.clone()], vec![Node {
//!     operator: Operator::Scale { factor: 3. }, inputs: vec![TensorId(0)],
//! }], vec![TensorId(1)], PlanLimits::default())?;
//! let inputs = [OwnedTensor::from_vec(shape, vec![1f32, 2.], 8)?];
//! let result = plan.execute(&inputs, &KernelRegistry::new())?;
//! assert_eq!(result.output(0).unwrap().as_slice(), &[3., 6.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![deny(unsafe_code)]

use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request, SelectionReport},
};
use rci_tensor::{OwnedTensor, TensorError, TensorShape};

mod config;
mod memory_plan;
mod pool;
mod session;
pub use config::WorkerConfig;
pub use memory_plan::{MemoryPlan, TensorLifetime};
pub use pool::{JobHandle, OwnedExecution, PoolConfig, PoolError, WorkerPool};
pub use session::{Session, SessionState};

/// Index scoped to a plan: input IDs precede node-result IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy)]
pub enum Operator {
    Add,
    Multiply,
    Scale { factor: f32 },
    Dot,
    Gemm,
    Gemv,
    RmsNorm { epsilon: f32 },
}
#[derive(Debug, Clone)]
pub struct Node {
    pub operator: Operator,
    pub inputs: Vec<TensorId>,
}
/// Bounds metadata counts and retained tensor payload capacity, excluding
/// allocator/metadata/report overhead and external registry storage.
#[derive(Debug, Clone, Copy)]
pub struct PlanLimits {
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_payload_bytes: u64,
}
impl Default for PlanLimits {
    fn default() -> Self {
        Self {
            max_tensors: 4096,
            max_nodes: 4096,
            max_payload_bytes: 128 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    UnsupportedWorkerCount { requested: usize },
    Tensor(TensorError),
    Kernel { node: usize, source: KernelError },
    InvalidTensor { id: TensorId, available: usize },
    InvalidNode { node: usize, reason: &'static str },
    InputCount { expected: usize, actual: usize },
    InputShape { index: usize },
    LimitExceeded(&'static str),
}
impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedWorkerCount { requested } => write!(
                f,
                "requested {requested} workers; only one calling-thread worker is implemented"
            ),
            Self::Tensor(e) => write!(f, "runtime tensor: {e}"),
            Self::Kernel { node, source } => write!(f, "node {node}: {source}"),
            Self::InvalidTensor { id, available } => write!(
                f,
                "tensor {} is unavailable; {available} tensors precede this reference",
                id.0
            ),
            Self::InvalidNode { node, reason } => write!(f, "invalid node {node}: {reason}"),
            Self::InputCount { expected, actual } => {
                write!(f, "plan requires {expected} inputs, got {actual}")
            }
            Self::InputShape { index } => write!(f, "input {index} has an incompatible shape"),
            Self::LimitExceeded(resource) => write!(f, "plan {resource} budget exceeded"),
        }
    }
}
impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Kernel { source, .. } => Some(source),
            _ => None,
        }
    }
}
impl From<TensorError> for RuntimeError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

/// Validated immutable plan. Compilation infers shapes without allocating payloads.
#[derive(Debug)]
pub struct ExecutionPlan {
    input_count: usize,
    shapes: Vec<TensorShape>,
    nodes: Vec<Node>,
    outputs: Vec<TensorId>,
    limits: PlanLimits,
    memory: MemoryPlan,
}
impl ExecutionPlan {
    pub fn new(
        inputs: &[TensorShape],
        nodes: Vec<Node>,
        outputs: Vec<TensorId>,
        limits: PlanLimits,
    ) -> Result<Self, RuntimeError> {
        let count = inputs
            .len()
            .checked_add(nodes.len())
            .ok_or(RuntimeError::LimitExceeded("tensor count"))?;
        if count > limits.max_tensors || outputs.len() > limits.max_tensors {
            return Err(RuntimeError::LimitExceeded("tensor count"));
        }
        if nodes.len() > limits.max_nodes {
            return Err(RuntimeError::LimitExceeded("node count"));
        }
        let mut shapes = inputs.to_vec();
        for (index, node) in nodes.iter().enumerate() {
            let arity = if matches!(node.operator, Operator::Scale { .. }) {
                1
            } else {
                2
            };
            if node.inputs.len() != arity {
                return Err(RuntimeError::InvalidNode {
                    node: index,
                    reason: "wrong operand count",
                });
            }
            let mut operands = Vec::with_capacity(arity);
            for &id in &node.inputs {
                operands.push(shapes.get(id.0).ok_or(RuntimeError::InvalidTensor {
                    id,
                    available: shapes.len(),
                })?);
            }
            let shape =
                infer(node.operator, &operands).map_err(|reason| RuntimeError::InvalidNode {
                    node: index,
                    reason,
                })?;
            shapes.push(shape);
        }
        for &id in &outputs {
            if id.0 >= shapes.len() {
                return Err(RuntimeError::InvalidTensor {
                    id,
                    available: shapes.len(),
                });
            }
        }
        let memory = MemoryPlan::build(
            inputs.len(),
            &shapes,
            &nodes,
            &outputs,
            limits.max_payload_bytes,
        )?;
        Ok(Self {
            input_count: inputs.len(),
            shapes,
            nodes,
            outputs,
            limits,
            memory,
        })
    }
    pub fn tensor_shape(&self, id: TensorId) -> Option<&TensorShape> {
        self.shapes.get(id.0)
    }
    /// Logical payload sum before reuse, including dead results. This can exceed
    /// the execution budget when disjoint lifetimes permit buffer reuse.
    pub fn logical_payload_bytes(&self) -> u64 {
        self.memory.logical_payload_bytes()
    }
    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.memory
    }
    /// Validate all input shapes/capacities before execution. Inputs are borrowed
    /// read-only. On failure, private intermediates are dropped and inputs remain
    /// unchanged; no partial result escapes.
    pub fn execute<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        registry: &KernelRegistry,
    ) -> Result<Execution<'a>, RuntimeError> {
        self.execute_with_config(inputs, registry, WorkerConfig::default())
    }
    /// Execute with an explicit supported worker policy. No internal thread is
    /// spawned; the configuration is retained as execution evidence.
    pub fn execute_with_config<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        registry: &KernelRegistry,
        config: WorkerConfig,
    ) -> Result<Execution<'a>, RuntimeError> {
        Ok(Execution {
            inputs,
            storage: self.execute_storage(inputs, registry)?,
            config,
        })
    }
    /// Create a synchronous session borrowing this plan and registry. Input and
    /// result payloads belong to each run and are released by reset or drop.
    pub fn create_session<'a>(&'a self, registry: &'a KernelRegistry) -> Session<'a> {
        self.create_session_with_config(registry, WorkerConfig::default())
    }
    pub fn create_session_with_config<'a>(
        &'a self,
        registry: &'a KernelRegistry,
        config: WorkerConfig,
    ) -> Session<'a> {
        Session::new(self, registry, config)
    }
    fn execute_storage(
        &self,
        inputs: &[OwnedTensor<f32>],
        registry: &KernelRegistry,
    ) -> Result<ExecutionStorage, RuntimeError> {
        if inputs.len() != self.input_count {
            return Err(RuntimeError::InputCount {
                expected: self.input_count,
                actual: inputs.len(),
            });
        }
        let mut retained = 0;
        for (index, input) in inputs.iter().enumerate() {
            if input.metadata().shape() != &self.shapes[index] {
                return Err(RuntimeError::InputShape { index });
            }
            retained = add_payload(
                retained,
                input.allocation_bytes(),
                self.limits.max_payload_bytes,
            )?;
        }
        // Preflight planned slots against actual input capacities. Allocator
        // rounding is checked again whenever a new slot is allocated.
        add_payload(
            retained,
            self.memory.slot_bytes,
            self.limits.max_payload_bytes,
        )?;
        let mut slots: Vec<Option<OwnedTensor<f32>>> =
            (0..self.memory.slot_count()).map(|_| None).collect();
        let mut reports = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let slot = self.memory.lifetimes[index].slot;
            let mut out = if let Some(buffer) = slots[slot].take() {
                buffer
            } else {
                let buffer = OwnedTensor::filled(
                    self.shapes[self.input_count + index].clone(),
                    0f32,
                    self.limits.max_payload_bytes - retained,
                )?;
                retained = add_payload(
                    retained,
                    buffer.allocation_bytes(),
                    self.limits.max_payload_bytes,
                )?;
                buffer
            };
            let resolve = |id: TensorId| -> &OwnedTensor<f32> {
                if id.0 < inputs.len() {
                    &inputs[id.0]
                } else {
                    slots[self.memory.lifetimes[id.0 - inputs.len()].slot]
                        .as_ref()
                        .expect("live operand slot")
                }
            };
            let a = resolve(node.inputs[0]).view();
            let b = node.inputs.get(1).map(|&id| resolve(id).view());
            let mut view = out.view_mut();
            let request = match node.operator {
                Operator::Add => Request::Add {
                    a: &a,
                    b: b.as_ref().unwrap(),
                    out: &mut view,
                },
                Operator::Multiply => Request::Multiply {
                    a: &a,
                    b: b.as_ref().unwrap(),
                    out: &mut view,
                },
                Operator::Scale { factor } => Request::Scale {
                    input: &a,
                    factor,
                    out: &mut view,
                },
                Operator::Dot => Request::Dot {
                    a: &a,
                    b: b.as_ref().unwrap(),
                },
                Operator::Gemm => Request::Gemm {
                    a: &a,
                    b: b.as_ref().unwrap(),
                    out: &mut view,
                },
                Operator::Gemv => Request::Gemv {
                    a: &a,
                    x: b.as_ref().unwrap(),
                    out: &mut view,
                },
                Operator::RmsNorm { epsilon } => Request::RmsNorm {
                    input: &a,
                    weight: b.as_ref().unwrap(),
                    epsilon,
                    out: &mut view,
                },
            };
            let result = registry
                .run(request)
                .map_err(|source| RuntimeError::Kernel {
                    node: index,
                    source,
                })?;
            if let Some(value) = result.scalar_value {
                out.as_mut_slice()[0] = value;
            }
            slots[slot] = Some(out);
            reports.push(result.report);
        }
        Ok(ExecutionStorage {
            slots,
            output_locations: self
                .outputs
                .iter()
                .map(|&TensorId(id)| {
                    if id < self.input_count {
                        OutputLocation::Input(id)
                    } else {
                        OutputLocation::Slot(self.memory.lifetimes[id - self.input_count].slot)
                    }
                })
                .collect(),
            reports,
            retained_payload_bytes: retained,
        })
    }
}

/// Owns reusable intermediate slots and borrows inputs. Output references cannot outlive
/// their backing execution/input storage. Repeated output IDs share one tensor.
///
/// ```compile_fail
/// use rci_runtime::{ExecutionPlan, PlanLimits, TensorId};
/// use rci_tensor::{OwnedTensor, TensorShape};
/// use rci_kernels::registry::KernelRegistry;
/// let shape = TensorShape::new(&[1]).unwrap();
/// let plan = ExecutionPlan::new(&[shape.clone()], vec![], vec![TensorId(0)], PlanLimits::default()).unwrap();
/// let inputs = [OwnedTensor::from_vec(shape, vec![1f32], 4).unwrap()];
/// let result = plan.execute(&inputs, &KernelRegistry::new()).unwrap();
/// let output = result.output(0).unwrap();
/// drop(result); // output still borrows execution storage
/// assert_eq!(output.as_slice(), &[1.]);
/// ```
#[derive(Debug)]
pub struct Execution<'a> {
    inputs: &'a [OwnedTensor<f32>],
    storage: ExecutionStorage,
    config: WorkerConfig,
}
#[derive(Debug)]
struct ExecutionStorage {
    slots: Vec<Option<OwnedTensor<f32>>>,
    output_locations: Vec<OutputLocation>,
    reports: Vec<SelectionReport>,
    retained_payload_bytes: u64,
}
#[derive(Debug)]
enum OutputLocation {
    Input(usize),
    Slot(usize),
}
impl Execution<'_> {
    pub fn worker_config(&self) -> WorkerConfig {
        self.config
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.output(self.inputs, index)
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
impl ExecutionStorage {
    fn output<'a>(
        &'a self,
        inputs: &'a [OwnedTensor<f32>],
        index: usize,
    ) -> Option<&'a OwnedTensor<f32>> {
        match self.output_locations.get(index)? {
            OutputLocation::Input(id) => inputs.get(*id),
            OutputLocation::Slot(slot) => self.slots.get(*slot)?.as_ref(),
        }
    }
}
fn add_payload(a: u64, b: u64, limit: u64) -> Result<u64, RuntimeError> {
    a.checked_add(b)
        .filter(|&n| n <= limit)
        .ok_or(RuntimeError::LimitExceeded("payload bytes"))
}
fn infer(op: Operator, inputs: &[&TensorShape]) -> Result<TensorShape, &'static str> {
    let a = inputs[0].dimensions();
    let b = inputs.get(1).map(|s| s.dimensions()).unwrap_or(&[]);
    let dims = match op {
        Operator::Gemm if a.len() == 2 && b.len() == 2 && a[1] == b[0] => vec![a[0], b[1]],
        Operator::Gemv if a.len() == 2 && b.len() == 1 && a[1] == b[0] => vec![a[0]],
        Operator::Scale { .. } if a.len() == 1 => a.to_vec(),
        Operator::Add | Operator::Multiply if a.len() == 1 && a == b => a.to_vec(),
        Operator::Dot if a.len() == 1 && a == b => vec![],
        Operator::RmsNorm { epsilon }
            if a.len() == 1 && a == b && epsilon.is_finite() && epsilon > 0. =>
        {
            a.to_vec()
        }
        _ => return Err("incompatible ranks, dimensions or RMSNorm epsilon"),
    };
    TensorShape::new(&dims).map_err(|_| "result shape overflow")
}
