use crate::{MemoryError, enforce_limit};

fn check_alignment(alignment: usize) -> Result<(), MemoryError> {
    if !alignment.is_power_of_two() {
        return Err(MemoryError::InvalidAlignment(alignment));
    }
    Ok(())
}
fn padding(address: usize, alignment: usize) -> usize {
    address.wrapping_neg() & (alignment - 1)
}

/// Zero-initialized scratch bytes with alignment guaranteed for the first byte.
/// Overallocates by alignment-1; the allocation limit includes that padding.
#[derive(Debug)]
pub struct AlignedWorkspace {
    storage: Vec<u8>,
    start: usize,
    len: usize,
    alignment: usize,
}
impl AlignedWorkspace {
    pub fn new(
        bytes: usize,
        alignment: usize,
        max_allocation_bytes: u64,
    ) -> Result<Self, MemoryError> {
        check_alignment(alignment)?;
        let allocation = bytes
            .checked_add(alignment - 1)
            .ok_or(MemoryError::ArithmeticOverflow)?;
        let required = u64::try_from(allocation).map_err(|_| MemoryError::ArithmeticOverflow)?;
        enforce_limit(required, max_allocation_bytes)?;
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(allocation)
            .map_err(|_| MemoryError::AllocationFailed)?;
        storage.resize(allocation, 0);
        let start = padding(storage.as_ptr() as usize, alignment);
        Ok(Self {
            storage,
            start,
            len: bytes,
            alignment,
        })
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..self.start + self.len]
    }
    pub fn alignment(&self) -> usize {
        self.alignment
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Initialized backing length including padding, not allocator overhead/capacity.
    pub fn backing_bytes(&self) -> usize {
        self.storage.len()
    }
    pub fn arena(&mut self) -> Arena<'_> {
        Arena::new(self.as_bytes_mut())
    }
}

/// Monotonic byte arena over an exclusive workspace borrow. Returned slices are
/// disjoint and may coexist. Drop the arena and all slices before reusing the
/// original workspace; there is intentionally no reset while allocations live.
///
/// ```compile_fail
/// use rci_memory::AlignedWorkspace;
/// let mut workspace = AlignedWorkspace::new(64, 16, 128).unwrap();
/// let mut arena = workspace.arena();
/// let allocation = arena.allocate(16, 16).unwrap();
/// drop(arena);
/// workspace.as_bytes_mut().fill(0); // still exclusively borrowed by allocation
/// allocation[0] = 1;
/// ```
#[derive(Debug)]
pub struct Arena<'a> {
    remaining: &'a mut [u8],
    capacity: usize,
}
impl<'a> Arena<'a> {
    pub fn new(storage: &'a mut [u8]) -> Self {
        let capacity = storage.len();
        Self {
            remaining: storage,
            capacity,
        }
    }
    /// Align the actual starting address. Failed allocation leaves state unchanged.
    pub fn allocate(
        &mut self,
        bytes: usize,
        alignment: usize,
    ) -> Result<&'a mut [u8], MemoryError> {
        check_alignment(alignment)?;
        let pad = padding(self.remaining.as_ptr() as usize, alignment);
        let used = pad
            .checked_add(bytes)
            .ok_or(MemoryError::ArithmeticOverflow)?;
        enforce_limit(used as u64, self.remaining.len() as u64)?;
        let (_, aligned) = std::mem::take(&mut self.remaining).split_at_mut(pad);
        let (allocation, rest) = aligned.split_at_mut(bytes);
        self.remaining = rest;
        Ok(allocation)
    }
    /// Includes alignment padding consumed so far.
    pub fn used_bytes(&self) -> usize {
        self.capacity - self.remaining.len()
    }
    pub fn remaining_bytes(&self) -> usize {
        self.remaining.len()
    }
}
