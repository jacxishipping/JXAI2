use crate::{Node, RuntimeError, TensorId, add_payload};
use rci_tensor::TensorShape;

/// Lifetime of one computed tensor in declaration-order node indices. A result
/// is live through its final consumer; selected outputs are pinned through the
/// end of execution. Inputs are externally owned and never assigned a slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLifetime {
    pub tensor: TensorId,
    pub produced_at: usize,
    pub live_through: usize,
    pub output_pinned: bool,
    pub slot: usize,
}

/// Deterministic exact-shape buffer reuse. A slot can be reassigned only after
/// its former tensor's last consumer completed. This never aliases a node's
/// output with its operands. Slots retain their allocation through execution.
#[derive(Debug)]
pub struct MemoryPlan {
    pub(crate) slots: Vec<TensorShape>,
    pub(crate) lifetimes: Vec<TensorLifetime>,
    pub(crate) input_bytes: u64,
    pub(crate) slot_bytes: u64,
    pub(crate) logical_bytes: u64,
    pub(crate) workspace_elements: usize,
    workspace_bytes: u64,
}
impl MemoryPlan {
    pub fn lifetimes(&self) -> &[TensorLifetime] {
        &self.lifetimes
    }
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }
    pub fn slot_shape(&self, slot: usize) -> Option<&TensorShape> {
        self.slots.get(slot)
    }
    /// All logical inputs and computed values, before reuse, excluding scratch.
    pub fn logical_payload_bytes(&self) -> u64 {
        self.logical_bytes
    }
    /// Logical inputs plus retained slots and shared workspace, after reuse. Actual Vec capacities
    /// are checked separately by execution and may exceed these logical sizes.
    pub fn planned_payload_bytes(&self) -> u64 {
        self.input_bytes + self.slot_bytes + self.workspace_bytes
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }
    pub(crate) fn reserve_workspace(
        &mut self,
        elements: usize,
        limit: u64,
    ) -> Result<(), RuntimeError> {
        let metadata = rci_tensor::TensorMetadata::contiguous(
            rci_tensor::DType::F64,
            TensorShape::new(&[elements])?,
        )?;
        let bytes = u64::try_from(metadata.logical_byte_len())
            .map_err(|_| RuntimeError::LimitExceeded("workspace bytes"))?;
        add_payload(self.planned_payload_bytes(), bytes, limit)?;
        self.workspace_elements = elements;
        self.workspace_bytes = bytes;
        Ok(())
    }
    pub fn intermediate_slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    pub(crate) fn build(
        inputs: usize,
        shapes: &[TensorShape],
        nodes: &[Node],
        outputs: &[TensorId],
        limit: u64,
        token_bytes: u64,
    ) -> Result<Self, RuntimeError> {
        let mut ends: Vec<usize> = (0..nodes.len()).collect();
        let mut pinned = vec![false; nodes.len()];
        for (consumer, node) in nodes.iter().enumerate() {
            for &TensorId(id) in &node.inputs {
                if id >= inputs {
                    ends[id - inputs] = consumer;
                }
            }
        }
        for &TensorId(id) in outputs {
            if id >= inputs {
                ends[id - inputs] = nodes.len();
                pinned[id - inputs] = true;
            }
        }
        let mut logical_bytes = token_bytes;
        let mut input_bytes = token_bytes;
        for (id, shape) in shapes.iter().enumerate() {
            let bytes = bytes(shape)?;
            logical_bytes = add_payload(logical_bytes, bytes, u64::MAX)?;
            if id < inputs {
                input_bytes = add_payload(input_bytes, bytes, limit)?;
            }
        }
        let mut slots: Vec<TensorShape> = Vec::new();
        let mut slot_ends = Vec::new();
        let mut lifetimes = Vec::new();
        let mut slot_bytes = 0;
        for (node, shape) in shapes[inputs..].iter().enumerate() {
            let slot = slots
                .iter()
                .enumerate()
                .find_map(|(slot, existing)| {
                    (slot_ends[slot] < node && existing == shape).then_some(slot)
                })
                .unwrap_or(slots.len());
            if slot == slots.len() {
                slot_bytes = add_payload(slot_bytes, bytes(shape)?, limit)?;
                add_payload(input_bytes, slot_bytes, limit)?;
                slots.push(shape.clone());
                slot_ends.push(ends[node]);
            } else {
                slot_ends[slot] = ends[node];
            }
            lifetimes.push(TensorLifetime {
                tensor: TensorId(inputs + node),
                produced_at: node,
                live_through: ends[node],
                output_pinned: pinned[node],
                slot,
            });
        }
        Ok(Self {
            slots,
            lifetimes,
            input_bytes,
            slot_bytes,
            logical_bytes,
            workspace_elements: 0,
            workspace_bytes: 0,
        })
    }
}
fn bytes(shape: &TensorShape) -> Result<u64, RuntimeError> {
    let metadata = rci_tensor::TensorMetadata::contiguous(rci_tensor::DType::F32, shape.clone())?;
    u64::try_from(metadata.logical_byte_len())
        .map_err(|_| RuntimeError::LimitExceeded("payload bytes"))
}
