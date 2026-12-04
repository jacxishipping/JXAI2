use crate::RuntimeError;
use rci_kernels::KernelError;

/// Index in a plan's separate token-input namespace, never an FP32 TensorId.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenInputId(pub usize);

/// Owned integer IDs with a checked retained-capacity budget. No tokenizer or
/// checkpoint compatibility is implied; embedding checks IDs against its table.
#[derive(Debug)]
pub struct TokenInput {
    ids: Vec<u32>,
    allocation_bytes: u64,
}
impl TokenInput {
    pub fn from_vec(ids: Vec<u32>, max_bytes: u64) -> Result<Self, RuntimeError> {
        let allocation_bytes = logical_bytes(ids.capacity())?;
        if allocation_bytes > max_bytes {
            return Err(RuntimeError::LimitExceeded("token input bytes"));
        }
        Ok(Self {
            ids,
            allocation_bytes,
        })
    }
    pub fn as_slice(&self) -> &[u32] {
        &self.ids
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }
    pub(crate) fn validate_ids(&self, vocabulary: usize) -> Result<(), KernelError> {
        for (index, &id) in self.ids.iter().enumerate() {
            if usize::try_from(id).map_or(true, |id| id >= vocabulary) {
                return Err(KernelError::InvalidEmbeddingId {
                    index,
                    id,
                    vocabulary,
                });
            }
        }
        Ok(())
    }
}
pub(crate) fn logical_bytes(length: usize) -> Result<u64, RuntimeError> {
    length
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(RuntimeError::LimitExceeded("token input bytes"))
}
