//! Bounded append-only FP32 KV ownership for one attention layer.
use crate::{AttentionError, CausalConfig};
use rci_tensor::{DType, OwnedTensor, TensorError, TensorMetadata, TensorShape, TensorView};

#[derive(Debug)]
pub enum CacheError {
    InvalidDimensions,
    CapacityExceeded,
    PositionMismatch { expected: u32, actual: u32 },
    Tensor(TensorError),
    Attention(AttentionError),
}
impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions => write!(
                f,
                "KV cache dimensions/context must be positive and representable"
            ),
            Self::CapacityExceeded => write!(f, "KV cache capacity or position range exceeded"),
            Self::PositionMismatch { expected, actual } => {
                write!(f, "KV append requires position {expected}, got {actual}")
            }
            Self::Tensor(e) => write!(f, "KV tensor: {e}"),
            Self::Attention(e) => write!(f, "KV attention: {e}"),
        }
    }
}
impl std::error::Error for CacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Attention(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TensorError> for CacheError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<AttentionError> for CacheError {
    fn from(e: AttentionError) -> Self {
        Self::Attention(e)
    }
}

/// Validated allocation configuration. Budget covers retained K+V capacities;
/// scratch, query/output storage, metadata and other layers are separate.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheConfig {
    capacity: usize,
    heads: usize,
    key_width: usize,
    value_width: usize,
    start: u32,
    context: u32,
    logical_bytes: u64,
}
impl KvCacheConfig {
    pub fn new(
        capacity: usize,
        heads: usize,
        key_width: usize,
        value_width: usize,
        start: u32,
        context: u32,
    ) -> Result<Self, CacheError> {
        if capacity == 0 || heads == 0 || key_width == 0 || value_width == 0 || context == 0 {
            return Err(CacheError::InvalidDimensions);
        }
        let last = u32::try_from(capacity - 1)
            .ok()
            .and_then(|n| start.checked_add(n))
            .ok_or(CacheError::InvalidDimensions)?;
        if last >= context {
            return Err(CacheError::InvalidDimensions);
        }
        let bytes = |width| -> Result<u64, CacheError> {
            let meta = TensorMetadata::contiguous(
                DType::F32,
                TensorShape::new(&[capacity, heads, width])?,
            )?;
            u64::try_from(meta.logical_byte_len()).map_err(|_| CacheError::InvalidDimensions)
        };
        let logical_bytes = bytes(key_width)?
            .checked_add(bytes(value_width)?)
            .ok_or(CacheError::InvalidDimensions)?;
        Ok(Self {
            capacity,
            heads,
            key_width,
            value_width,
            start,
            context,
            logical_bytes,
        })
    }
    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Allocates K and V once. Append validates the entire chunk before copying,
/// then commits length once. Failed appends preserve all cache state. Reset
/// zeroes backing payload and restores the original starting position without
/// releasing capacity; drop releases it. Not a multi-layer atomic transaction.
#[derive(Debug)]
pub struct KvCache {
    config: KvCacheConfig,
    keys: OwnedTensor<f32>,
    values: OwnedTensor<f32>,
    len: usize,
}
impl KvCache {
    pub fn new(config: KvCacheConfig, max_bytes: u64) -> Result<Self, CacheError> {
        if config.logical_bytes > max_bytes {
            return Err(TensorError::AllocationLimit {
                required: config.logical_bytes,
                limit: max_bytes,
            }
            .into());
        }
        let keys = OwnedTensor::filled(
            TensorShape::new(&[config.capacity, config.heads, config.key_width])?,
            0f32,
            max_bytes,
        )?;
        let values = OwnedTensor::filled(
            TensorShape::new(&[config.capacity, config.heads, config.value_width])?,
            0f32,
            max_bytes - keys.allocation_bytes(),
        )?;
        Ok(Self {
            config,
            keys,
            values,
            len: 0,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn remaining(&self) -> usize {
        self.config.capacity - self.len
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.keys.allocation_bytes() + self.values.allocation_bytes()
    }
    /// u64 so a full cache ending at u32::MAX-1 can report its exclusive end.
    pub fn next_position(&self) -> u64 {
        u64::from(self.config.start) + self.len as u64
    }
    pub fn append(
        &mut self,
        position: u32,
        k: &TensorView<'_, f32>,
        v: &TensorView<'_, f32>,
    ) -> Result<(), CacheError> {
        self.validate_append(position, k, v)?;
        let kd = k.metadata().shape().dimensions();
        for t in 0..kd[0] {
            for h in 0..self.config.heads {
                for c in 0..self.config.key_width {
                    self.keys.as_mut_slice()
                        [((self.len + t) * self.config.heads + h) * self.config.key_width + c] =
                        *k.get(&[t, h, c]).unwrap();
                }
                for c in 0..self.config.value_width {
                    self.values.as_mut_slice()
                        [((self.len + t) * self.config.heads + h) * self.config.value_width + c] =
                        *v.get(&[t, h, c]).unwrap();
                }
            }
        }
        self.len += kd[0];
        Ok(())
    }
    /// Validate a staged append without modifying state; useful for committing
    /// several layer caches only after every layer has passed validation.
    pub fn validate_append(
        &self,
        position: u32,
        k: &TensorView<'_, f32>,
        v: &TensorView<'_, f32>,
    ) -> Result<(), CacheError> {
        let kd = k.metadata().shape().dimensions();
        let vd = v.metadata().shape().dimensions();
        if kd.len() != 3
            || vd.len() != 3
            || kd[1..] != [self.config.heads, self.config.key_width]
            || vd != [kd[0], self.config.heads, self.config.value_width]
        {
            return Err(AttentionError::InvalidShape.into());
        }
        if u64::from(position) != self.next_position() {
            return Err(CacheError::PositionMismatch {
                expected: u32::try_from(self.next_position())
                    .map_err(|_| CacheError::CapacityExceeded)?,
                actual: position,
            });
        }
        if kd[0] > self.remaining() {
            return Err(CacheError::CapacityExceeded);
        }
        crate::finite(k, "k")?;
        crate::finite(v, "v")?;
        Ok(())
    }
    pub fn keys(&self) -> TensorView<'_, f32> {
        self.prefix(&self.keys, self.config.key_width)
    }
    pub fn values(&self) -> TensorView<'_, f32> {
        self.prefix(&self.values, self.config.value_width)
    }
    fn prefix<'a>(&self, tensor: &'a OwnedTensor<f32>, width: usize) -> TensorView<'a, f32> {
        let metadata = TensorMetadata::contiguous(
            DType::F32,
            TensorShape::new(&[self.len, self.config.heads, width]).expect("bounded cache shape"),
        )
        .expect("bounded cache metadata");
        TensorView::new(
            &tensor.as_slice()[..self.len * self.config.heads * width],
            metadata,
        )
        .expect("cache prefix bounds")
    }
    /// Attend any valid query range against committed keys. Does not append or
    /// mutate cache; callers apply RoPE before append/query execution explicitly.
    pub fn attend(
        &self,
        q: &TensorView<'_, f32>,
        query_start: u32,
        scale: f32,
        scratch: &mut [f64],
        out: &mut rci_tensor::TensorViewMut<'_, f32>,
    ) -> Result<(), CacheError> {
        let config = CausalConfig::new(scale, query_start, self.config.start, self.config.context)?;
        self.attend_with_config(q, config, scratch, out)
    }
    /// Apply an explicit causal/sliding mask over committed keys. Key origin
    /// and context must match this cache. No storage is evicted or modified.
    pub fn attend_with_config(
        &self,
        q: &TensorView<'_, f32>,
        config: CausalConfig,
        scratch: &mut [f64],
        out: &mut rci_tensor::TensorViewMut<'_, f32>,
    ) -> Result<(), CacheError> {
        if config.key_start() != self.config.start || config.context_length() != self.config.context
        {
            return Err(AttentionError::InvalidConfig.into());
        }
        crate::causal(q, &self.keys(), &self.values(), config, scratch, out)?;
        Ok(())
    }
    pub fn reset(&mut self) {
        self.keys.as_mut_slice().fill(0.);
        self.values.as_mut_slice().fill(0.);
        self.len = 0;
    }
}
