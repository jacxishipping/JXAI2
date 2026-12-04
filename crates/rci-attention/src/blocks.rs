//! Shared bounded FP32 KV blocks with independent append-only sequence ownership.
//! The pool eagerly allocates its slab; caches lazily acquire and recycle blocks.
//!
//! ```
//! use rci_attention::blocks::{KvBlockConfig, KvBlockPool};
//! use rci_tensor::{OwnedTensor, TensorShape};
//! let config = KvBlockConfig::new(4, 16, 1, 2, 2)?;
//! let pool = KvBlockPool::new(config, config.logical_bytes())?;
//! let mut cache = pool.new_cache(64, 0, 64)?;
//! let kv = OwnedTensor::from_vec(TensorShape::new(&[1, 1, 2])?, vec![1f32, 2.], 8)?;
//! cache.append(0, &kv.view(), &kv.view())?;
//! assert_eq!(cache.allocated_blocks(), 1);
//! assert_eq!(pool.stats()?.free_blocks, 3);
//! cache.reset()?;
//! assert_eq!(pool.stats()?.free_blocks, 4);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
use crate::{AttentionError, CausalConfig, cache::CacheError, cache::KvCacheConfig, online};
use rci_tensor::{
    DType, OwnedTensor, TensorError, TensorMetadata, TensorShape, TensorView, TensorViewMut,
};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Debug)]
pub enum BlockCacheError {
    Cache(CacheError),
    Exhausted { needed: usize, available: usize },
    Poisoned,
}
impl std::fmt::Display for BlockCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cache(e) => write!(f, "block KV cache: {e}"),
            Self::Exhausted { needed, available } => write!(
                f,
                "KV pool needs {needed} additional blocks, has {available}"
            ),
            Self::Poisoned => f.write_str("KV block pool lock poisoned"),
        }
    }
}
impl std::error::Error for BlockCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cache(e) => Some(e),
            _ => None,
        }
    }
}
impl From<CacheError> for BlockCacheError {
    fn from(e: CacheError) -> Self {
        Self::Cache(e)
    }
}
impl From<TensorError> for BlockCacheError {
    fn from(e: TensorError) -> Self {
        CacheError::Tensor(e).into()
    }
}
impl From<AttentionError> for BlockCacheError {
    fn from(e: AttentionError) -> Self {
        CacheError::Attention(e).into()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvBlockConfig {
    blocks: usize,
    block_tokens: usize,
    heads: usize,
    key_width: usize,
    value_width: usize,
    logical_bytes: u64,
}
impl KvBlockConfig {
    pub fn new(
        blocks: usize,
        block_tokens: usize,
        heads: usize,
        key_width: usize,
        value_width: usize,
    ) -> Result<Self, BlockCacheError> {
        if blocks == 0 || block_tokens == 0 || heads == 0 || key_width == 0 || value_width == 0 {
            return Err(CacheError::InvalidDimensions.into());
        }
        blocks
            .checked_mul(block_tokens)
            .ok_or(CacheError::InvalidDimensions)?;
        let bytes = |width| -> Result<u64, TensorError> {
            let metadata = TensorMetadata::contiguous(
                DType::F32,
                TensorShape::new(&[blocks, block_tokens, heads, width])?,
            )?;
            u64::try_from(metadata.logical_byte_len()).map_err(|_| TensorError::ArithmeticOverflow)
        };
        let logical_bytes = bytes(key_width)?
            .checked_add(bytes(value_width)?)
            .ok_or(TensorError::ArithmeticOverflow)?;
        Ok(Self {
            blocks,
            block_tokens,
            heads,
            key_width,
            value_width,
            logical_bytes,
        })
    }
    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes
    }
    pub fn blocks(&self) -> usize {
        self.blocks
    }
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBlockStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    /// Actual K+V slab capacities, including currently free blocks.
    pub retained_payload_bytes: u64,
}
#[derive(Debug)]
struct Storage {
    keys: OwnedTensor<f32>,
    values: OwnedTensor<f32>,
    free: Vec<usize>,
}
#[derive(Debug)]
struct Shared {
    config: KvBlockConfig,
    storage: Mutex<Storage>,
}
/// Cloneable handle; slab allocation stays alive through every cache handle.
/// A mutex serializes slab operations, including attention. This is a safe
/// ownership baseline, not a parallel attention or NUMA placement policy.
#[derive(Debug, Clone)]
pub struct KvBlockPool(Arc<Shared>);
impl KvBlockPool {
    pub fn new(config: KvBlockConfig, max_payload_bytes: u64) -> Result<Self, BlockCacheError> {
        if config.logical_bytes > max_payload_bytes {
            return Err(TensorError::AllocationLimit {
                required: config.logical_bytes,
                limit: max_payload_bytes,
            }
            .into());
        }
        let shape =
            |width| TensorShape::new(&[config.blocks, config.block_tokens, config.heads, width]);
        let keys = OwnedTensor::filled(shape(config.key_width)?, 0., max_payload_bytes)?;
        let values = OwnedTensor::filled(
            shape(config.value_width)?,
            0.,
            max_payload_bytes - keys.allocation_bytes(),
        )?;
        let mut free = Vec::new();
        free.try_reserve_exact(config.blocks)
            .map_err(|_| TensorError::AllocationFailed)?;
        free.extend((0..config.blocks).rev());
        Ok(Self(Arc::new(Shared {
            config,
            storage: Mutex::new(Storage { keys, values, free }),
        })))
    }
    fn lock(&self) -> Result<MutexGuard<'_, Storage>, BlockCacheError> {
        self.0.storage.lock().map_err(|_| BlockCacheError::Poisoned)
    }
    pub fn stats(&self) -> Result<KvBlockStats, BlockCacheError> {
        let storage = self.lock()?;
        Ok(KvBlockStats {
            total_blocks: self.0.config.blocks,
            free_blocks: storage.free.len(),
            used_blocks: self.0.config.blocks - storage.free.len(),
            retained_payload_bytes: storage.keys.allocation_bytes()
                + storage.values.allocation_bytes(),
        })
    }
    /// Empty sequence with capacity bounded by context and the entire pool.
    /// Allocates its maximum block-table metadata fallibly, but claims no slab
    /// blocks until append. Capacity is not a reservation against other caches.
    pub fn new_cache(
        &self,
        capacity: usize,
        start: u32,
        context: u32,
    ) -> Result<BlockKvCache, BlockCacheError> {
        let config = self.0.config;
        KvCacheConfig::new(
            capacity,
            config.heads,
            config.key_width,
            config.value_width,
            start,
            context,
        )?;
        let max_blocks = capacity.div_ceil(config.block_tokens);
        if max_blocks > config.blocks {
            return Err(CacheError::CapacityExceeded.into());
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(max_blocks)
            .map_err(|_| TensorError::AllocationFailed)?;
        Ok(BlockKvCache {
            pool: self.clone(),
            blocks,
            capacity,
            start,
            context,
            len: 0,
        })
    }
}

/// One sequence and one layer. No cloning, prefix sharing, eviction or sliding
/// window. Failed appends preserve all committed data and the pool free list.
#[derive(Debug)]
pub struct BlockKvCache {
    pool: KvBlockPool,
    blocks: Vec<usize>,
    capacity: usize,
    start: u32,
    context: u32,
    len: usize,
}
impl BlockKvCache {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }
    pub fn next_position(&self) -> u64 {
        u64::from(self.start) + self.len as u64
    }
    pub fn allocated_blocks(&self) -> usize {
        self.blocks.len()
    }
    /// Logical payload held by this cache, including tail padding. Pool slab
    /// allocator spare capacity is counted only in pool stats, never duplicated.
    pub fn reserved_payload_bytes(&self) -> u64 {
        let config = self.pool.0.config;
        (config.logical_bytes / config.blocks as u64) * self.blocks.len() as u64
    }
    pub fn append(
        &mut self,
        position: u32,
        k: &TensorView<'_, f32>,
        v: &TensorView<'_, f32>,
    ) -> Result<(), BlockCacheError> {
        let config = self.pool.0.config;
        let kd = k.metadata().shape().dimensions();
        let vd = v.metadata().shape().dimensions();
        if kd.len() != 3
            || vd.len() != 3
            || kd[1..] != [config.heads, config.key_width]
            || vd != [kd[0], config.heads, config.value_width]
        {
            return Err(AttentionError::InvalidShape.into());
        }
        if u64::from(position) != self.next_position() {
            return Err(CacheError::PositionMismatch {
                expected: self.next_position() as u32,
                actual: position,
            }
            .into());
        }
        if kd[0] > self.remaining() {
            return Err(CacheError::CapacityExceeded.into());
        }
        crate::finite(k, "k")?;
        crate::finite(v, "v")?;
        let needed = (self.len + kd[0]).div_ceil(config.block_tokens) - self.blocks.len();
        let mut storage = self.pool.lock()?;
        if needed > storage.free.len() {
            return Err(BlockCacheError::Exhausted {
                needed,
                available: storage.free.len(),
            });
        }
        // All validation and allocation finished. Table/free-list capacities
        // were reserved at construction, so no fallible work follows this point.
        for _ in 0..needed {
            self.blocks
                .push(storage.free.pop().expect("checked free blocks"));
        }
        for t in 0..kd[0] {
            let s = self.len + t;
            let slot = self.blocks[s / config.block_tokens] * config.block_tokens
                + s % config.block_tokens;
            for h in 0..config.heads {
                for c in 0..config.key_width {
                    storage.keys.as_mut_slice()[(slot * config.heads + h) * config.key_width + c] =
                        *k.get(&[t, h, c]).unwrap();
                }
                for c in 0..config.value_width {
                    storage.values.as_mut_slice()
                        [(slot * config.heads + h) * config.value_width + c] =
                        *v.get(&[t, h, c]).unwrap();
                }
            }
        }
        self.len += kd[0];
        Ok(())
    }
    /// Copy the committed prefix into caller storage for diagnostics/export.
    /// Both destination shapes and the pool lock validate before either write.
    pub fn copy_committed(
        &self,
        k: &mut TensorViewMut<'_, f32>,
        v: &mut TensorViewMut<'_, f32>,
    ) -> Result<(), BlockCacheError> {
        let config = self.pool.0.config;
        if k.metadata().shape().dimensions() != [self.len, config.heads, config.key_width]
            || v.metadata().shape().dimensions() != [self.len, config.heads, config.value_width]
        {
            return Err(AttentionError::InvalidShape.into());
        }
        let storage = self.pool.lock()?;
        for s in 0..self.len {
            let slot = self.blocks[s / config.block_tokens] * config.block_tokens
                + s % config.block_tokens;
            for h in 0..config.heads {
                for c in 0..config.key_width {
                    *k.get_mut(&[s, h, c]).unwrap() =
                        storage.keys.as_slice()[(slot * config.heads + h) * config.key_width + c];
                }
                for c in 0..config.value_width {
                    *v.get_mut(&[s, h, c]).unwrap() = storage.values.as_slice()
                        [(slot * config.heads + h) * config.value_width + c];
                }
            }
        }
        Ok(())
    }
    /// Direct block reads with the same tiled online softmax as contiguous
    /// attention. Scratch is E + min(committed_tokens, 32) f64s, or zero for
    /// empty queries. No full-prefix copy or attention-score row is allocated.
    pub fn attend(
        &self,
        q: &TensorView<'_, f32>,
        query_start: u32,
        scale: f32,
        scratch: &mut [f64],
        out: &mut TensorViewMut<'_, f32>,
    ) -> Result<(), BlockCacheError> {
        let dimensions = self.pool.0.config;
        let config = CausalConfig::new(scale, query_start, self.start, self.context)?;
        let required = online::workspace_elements(
            config,
            q.metadata().shape(),
            &TensorShape::new(&[self.len, dimensions.heads, dimensions.key_width])?,
            &TensorShape::new(&[self.len, dimensions.heads, dimensions.value_width])?,
            out.metadata().shape(),
        )?;
        if scratch.len() < required {
            return Err(AttentionError::WorkspaceTooSmall {
                required,
                actual: scratch.len(),
            }
            .into());
        }
        crate::finite(q, "q")?;
        let storage = self.pool.lock()?;
        let slot = |s: usize, h: usize| {
            (self.blocks[s / dimensions.block_tokens] * dimensions.block_tokens
                + s % dimensions.block_tokens)
                * dimensions.heads
                + h
        };
        // K/V are finite by append validation and cannot be mutated externally.
        online::compute(
            q,
            online::Source {
                tokens: self.len,
                heads: dimensions.heads,
                value_width: dimensions.value_width,
                key: |s, h, c| storage.keys.as_slice()[slot(s, h) * dimensions.key_width + c],
                value: |s, h, c| storage.values.as_slice()[slot(s, h) * dimensions.value_width + c],
            },
            config,
            scratch,
            out,
        );
        Ok(())
    }
    /// Zero and return blocks to the pool. Slab allocation remains retained.
    pub fn reset(&mut self) -> Result<(), BlockCacheError> {
        let mut storage = self.pool.lock()?;
        release(&mut storage, self.pool.0.config, &mut self.blocks);
        self.len = 0;
        Ok(())
    }
}
fn release(storage: &mut Storage, config: KvBlockConfig, blocks: &mut Vec<usize>) {
    for block in blocks.drain(..) {
        let keys = config.block_tokens * config.heads * config.key_width;
        let values = config.block_tokens * config.heads * config.value_width;
        storage.keys.as_mut_slice()[block * keys..(block + 1) * keys].fill(0.);
        storage.values.as_mut_slice()[block * values..(block + 1) * values].fill(0.);
        storage.free.push(block);
    }
}
impl Drop for BlockKvCache {
    fn drop(&mut self) {
        // Cleanup can recover a poisoned lock; public operations still reject it.
        let mut storage = self
            .pool
            .0
            .storage
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        release(&mut storage, self.pool.0.config, &mut self.blocks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append(cache: &mut BlockKvCache, value: f32) {
        let shape = TensorShape::new(&[1, 1, 1]).unwrap();
        let k = OwnedTensor::from_vec(shape.clone(), vec![value], 4).unwrap();
        let v = OwnedTensor::from_vec(shape, vec![value + 1.], 4).unwrap();
        cache.append(0, &k.view(), &v.view()).unwrap();
    }

    #[test]
    fn reset_and_drop_zero_full_blocks_without_touching_other_owners() {
        let cfg = KvBlockConfig::new(2, 2, 1, 1, 1).unwrap();
        let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
        let mut a = pool.new_cache(2, 0, 2).unwrap();
        let mut b = pool.new_cache(2, 0, 2).unwrap();
        append(&mut a, 11.);
        append(&mut b, 21.);
        {
            let storage = pool.lock().unwrap();
            assert_eq!(storage.keys.as_slice(), &[11., 0., 21., 0.]);
        }
        a.reset().unwrap();
        a.reset().unwrap();
        drop(a);
        {
            let storage = pool.lock().unwrap();
            assert_eq!(storage.keys.as_slice(), &[0., 0., 21., 0.]);
            assert_eq!(storage.values.as_slice(), &[0., 0., 22., 0.]);
            assert_eq!(storage.free, [0]);
        }
        drop(b);
        let storage = pool.lock().unwrap();
        assert_eq!(storage.keys.as_slice(), &[0.; 4]);
        assert_eq!(storage.values.as_slice(), &[0.; 4]);
        assert_eq!(storage.free, [0, 1]);
    }

    #[test]
    fn poisoned_pool_reports_controlled_errors_and_drop_reclaims_owned_blocks() {
        let cfg = KvBlockConfig::new(1, 2, 1, 1, 1).unwrap();
        let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
        let mut cache = pool.new_cache(2, 0, 2).unwrap();
        append(&mut cache, 11.);
        let other = pool.clone();
        assert!(
            std::thread::spawn(move || {
                let _guard = other.0.storage.lock().unwrap();
                panic!("deliberate lock poison");
            })
            .join()
            .is_err()
        );
        assert!(matches!(pool.stats(), Err(BlockCacheError::Poisoned)));
        assert!(matches!(cache.reset(), Err(BlockCacheError::Poisoned)));
        assert_eq!(cache.len(), 1);
        drop(cache);
        let storage = pool.0.storage.lock().unwrap_err().into_inner();
        assert_eq!(storage.free, [0]);
        assert_eq!(storage.keys.as_slice(), &[0.; 2]);
        assert_eq!(storage.values.as_slice(), &[0.; 2]);
    }
}
