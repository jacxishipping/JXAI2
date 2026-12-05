//! Explicit pre-norm decoder with FP32 activations and FP32 or compressed weights.
use crate::RopeConfig;
use crate::cancellation::CancellationToken;
use rci_attention::{
    CausalConfig,
    blocks::{
        BlockAppend, BlockCacheError, BlockKvCache, KvBlockConfig, KvBlockPool, KvBlockStats,
    },
    cache::{CacheError, KvCache, KvCacheConfig},
};
use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request, SelectionReport},
    rope::RopePositions,
};
use rci_quant::{OwnedQuantMatrix, QuantError, QuantFormat};
use rci_tensor::{OwnedTensor, TensorError, TensorShape};

#[cfg(test)]
mod checkpoint_trace;
use std::sync::Arc;

#[derive(Debug)]
pub enum DecoderError {
    InvalidConfig,
    InvalidWeights { index: usize },
    ContextExceeded,
    EmptyChunk,
    InvalidChunkSize,
    Cancelled,
    NonFiniteLogits,
    BudgetExceeded,
    Tensor(TensorError),
    Kernel(KernelError),
    Cache(CacheError),
    Quant(QuantError),
    BlockCache(BlockCacheError),
}
impl std::fmt::Display for DecoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => {
                write!(f, "invalid explicit decoder dimensions or RoPE settings")
            }
            Self::InvalidWeights { index } => write!(
                f,
                "decoder weight {index} has an invalid shape or nonfinite value"
            ),
            Self::ContextExceeded => write!(f, "decoder context capacity exceeded"),
            Self::EmptyChunk => write!(f, "incremental decoder requires a nonempty chunk"),
            Self::InvalidChunkSize => write!(f, "prefill chunk size must be nonzero"),
            Self::Cancelled => write!(f, "decoder request cancelled before cache commit"),
            Self::NonFiniteLogits => write!(f, "decoder produced nonfinite logits"),
            Self::BudgetExceeded => write!(f, "decoder payload budget exceeded"),
            Self::Tensor(e) => write!(f, "decoder tensor: {e}"),
            Self::Kernel(e) => write!(f, "decoder kernel: {e}"),
            Self::Cache(e) => write!(f, "decoder cache: {e}"),
            Self::Quant(e) => write!(f, "decoder compressed weight: {e}"),
            Self::BlockCache(e) => write!(f, "decoder block cache: {e}"),
        }
    }
}
impl std::error::Error for DecoderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Kernel(e) => Some(e),
            Self::Cache(e) => Some(e),
            Self::Quant(e) => Some(e),
            Self::BlockCache(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TensorError> for DecoderError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<KernelError> for DecoderError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}
impl From<CacheError> for DecoderError {
    fn from(e: CacheError) -> Self {
        Self::Cache(e)
    }
}
impl From<QuantError> for DecoderError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}
impl From<BlockCacheError> for DecoderError {
    fn from(e: BlockCacheError) -> Self {
        Self::BlockCache(e)
    }
}

/// FP32 projections use `[input,output]`; compressed projections use output-major
/// `[output,input]` rows. Embeddings use `[vocabulary,width]` in both forms.
/// Normalization weights must remain FP32. The historical `Quantized` variant
/// also stores retained BF16 matrices; activations and accumulation remain FP32.
#[derive(Debug)]
pub enum DecoderWeight {
    F32(OwnedTensor<f32>),
    Quantized(OwnedQuantMatrix),
}

/// Explicit graph convention: `[input,output]` projection weights, split/merge
/// heads in contiguous order, pre-norm residual blocks and final untied logits.
#[derive(Debug, Clone, Copy)]
pub struct DecoderConfig {
    pub vocabulary: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub hidden_width: usize,
    pub layers: usize,
    pub context: u32,
    pub epsilon: f32,
    pub rope: RopeConfig,
}
impl DecoderConfig {
    fn widths(&self) -> Result<(usize, usize), DecoderError> {
        if self.vocabulary == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || self.head_width == 0
            || self.hidden_width == 0
            || self.layers == 0
            || self.layers > 4096
            || self.context == 0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || self.rope.rotary_width() > self.head_width
            || self.rope.context_length() < self.context
        {
            return Err(DecoderError::InvalidConfig);
        }
        Ok((
            self.heads
                .checked_mul(self.head_width)
                .ok_or(DecoderError::InvalidConfig)?,
            self.kv_heads
                .checked_mul(self.head_width)
                .ok_or(DecoderError::InvalidConfig)?,
        ))
    }
}
/// Immutable validated weights. Ordering: embedding; nine tensors per block
/// (attn norm,Q,K,V,O,FFN norm,gate,up,down); final norm; output projection.
/// See `DecoderWeight` for the explicit storage orientation of each variant.
#[derive(Debug)]
pub struct DecoderWeights {
    config: DecoderConfig,
    tensors: Vec<DecoderWeight>,
    bytes: u64,
    qkv_biases: Vec<[OwnedTensor<f32>; 3]>,
    output_bias: Option<OwnedTensor<f32>>,
    sliding_window: Option<u32>,
    gemma3: Option<Gemma3State>,
}
/// Explicit Gemma 3 text policy. Width is independent of heads * head_width.
/// Norm vectors supplied to `from_gemma3` are already shifted GGUF multipliers,
/// not the original Hugging Face offsets (which would require adding one).
#[derive(Debug, Clone, Copy)]
pub struct Gemma3Config {
    pub embedding_width: usize,
    pub local_rope: RopeConfig,
    pub sliding_window: u32,
    /// Every Nth layer (one-based) uses full attention and global RoPE.
    pub full_attention_interval: usize,
}
#[derive(Debug)]
pub struct Gemma3LayerNorms {
    pub query: OwnedTensor<f32>,
    pub key: OwnedTensor<f32>,
    pub post_attention: OwnedTensor<f32>,
    pub post_feedforward: OwnedTensor<f32>,
}
#[derive(Debug)]
struct Gemma3State {
    config: Gemma3Config,
    // Q norm, K norm, post-attention norm, post-FFN norm per layer.
    norms: Vec<[DecoderWeight; 4]>,
}
impl DecoderWeights {
    pub fn new(
        config: DecoderConfig,
        tensors: Vec<OwnedTensor<f32>>,
        max_bytes: u64,
    ) -> Result<Self, DecoderError> {
        Self::from_mixed(
            config,
            tensors.into_iter().map(DecoderWeight::F32).collect(),
            max_bytes,
        )
    }
    pub fn from_mixed(
        config: DecoderConfig,
        tensors: Vec<DecoderWeight>,
        max_bytes: u64,
    ) -> Result<Self, DecoderError> {
        let width = config.widths()?.0;
        Self::validate_main(config, tensors, width, max_bytes)
    }
    fn validate_main(
        config: DecoderConfig,
        tensors: Vec<DecoderWeight>,
        width: usize,
        max_bytes: u64,
    ) -> Result<Self, DecoderError> {
        let (query, kv) = config.widths()?;
        if width == 0 {
            return Err(DecoderError::InvalidConfig);
        }
        if tensors.len() != config.layers * 9 + 3 {
            return Err(DecoderError::InvalidWeights {
                index: tensors.len(),
            });
        }
        let mut bytes = 0u64;
        for (index, tensor) in tensors.iter().enumerate() {
            let dims = if index == 0 {
                vec![config.vocabulary, width]
            } else if index == config.layers * 9 + 1 {
                vec![width]
            } else if index == config.layers * 9 + 2 {
                vec![width, config.vocabulary]
            } else {
                match (index - 1) % 9 {
                    0 | 5 => vec![width],
                    1 => vec![width, query],
                    4 => vec![query, width],
                    2 | 3 => vec![width, kv],
                    6 | 7 => vec![width, config.hidden_width],
                    _ => vec![config.hidden_width, width],
                }
            };
            let (valid, allocation) = match tensor {
                DecoderWeight::F32(t) => (
                    t.metadata().shape().dimensions() == dims
                        && t.as_slice().iter().all(|x| x.is_finite()),
                    t.allocation_bytes(),
                ),
                DecoderWeight::Quantized(t) => {
                    let q = t.view();
                    let valid = dims.len() == 2
                        && if index == 0 {
                            q.rows() == dims[0] && q.columns() == dims[1]
                        } else {
                            q.rows() == dims[1] && q.columns() == dims[0]
                        };
                    (valid, t.allocation_bytes())
                }
            };
            if !valid {
                return Err(DecoderError::InvalidWeights { index });
            }
            bytes = bytes
                .checked_add(allocation)
                .filter(|&n| n <= max_bytes)
                .ok_or(DecoderError::BudgetExceeded)?;
        }
        Ok(Self {
            config,
            tensors,
            bytes,
            qkv_biases: Vec::new(),
            output_bias: None,
            sliding_window: None,
            gemma3: None,
        })
    }
    /// Construct a Gemma 3 text decoder: scaled embeddings, headwise Q/K RMS,
    /// hybrid local/global RoPE and masks, post-branch RMS, tanh GeGLU.
    /// Main tensor ordering is unchanged; all norms are finite F32 multipliers.
    pub fn from_gemma3(
        config: DecoderConfig,
        tensors: Vec<DecoderWeight>,
        profile: Gemma3Config,
        norms: Vec<Gemma3LayerNorms>,
        max_bytes: u64,
    ) -> Result<Self, DecoderError> {
        config.widths()?;
        if profile.embedding_width == 0
            || profile.sliding_window == 0
            || profile.full_attention_interval == 0
            || profile.local_rope.rotary_width() != config.head_width
            || config.rope.rotary_width() != config.head_width
            || profile.local_rope.context_length() < config.context
            || profile.local_rope.layout() != crate::RopeLayout::SplitHalf
            || config.rope.layout() != crate::RopeLayout::SplitHalf
            || norms.len() != config.layers
        {
            return Err(DecoderError::InvalidConfig);
        }
        let mut model = Self::validate_main(config, tensors, profile.embedding_width, max_bytes)?;
        let mut retained = Vec::new();
        retained
            .try_reserve_exact(norms.len())
            .map_err(|_| TensorError::AllocationFailed)?;
        let mut index = model.tensors.len();
        for n in norms {
            let values = [n.query, n.key, n.post_attention, n.post_feedforward];
            for (t, size) in values.iter().zip([
                config.head_width,
                config.head_width,
                profile.embedding_width,
                profile.embedding_width,
            ]) {
                if t.metadata().shape().dimensions() != [size]
                    || t.as_slice().iter().any(|v| !v.is_finite())
                {
                    return Err(DecoderError::InvalidWeights { index });
                }
                model.bytes = model
                    .bytes
                    .checked_add(t.allocation_bytes())
                    .filter(|&n| n <= max_bytes)
                    .ok_or(DecoderError::BudgetExceeded)?;
                index += 1;
            }
            retained.push(values.map(DecoderWeight::F32));
        }
        model.gemma3 = Some(Gemma3State {
            config: profile,
            norms: retained,
        });
        Ok(model)
    }
    pub fn embedding_width(&self) -> usize {
        self.gemma3
            .as_ref()
            .map_or(self.config.heads * self.config.head_width, |g| {
                g.config.embedding_width
            })
    }
    pub fn gemma3_config(&self) -> Option<Gemma3Config> {
        self.gemma3.as_ref().map(|g| g.config)
    }
    /// Apply an immutable standard sliding mask to every attention layer.
    /// The current query is included; at most `window` positions are visible.
    /// Cache allocation, absolute RoPE positions and context remain unchanged.
    /// Existing constructors use full causal attention.
    pub fn with_sliding_window(mut self, window: u32) -> Result<Self, DecoderError> {
        if window == 0 || self.gemma3.is_some() {
            return Err(DecoderError::InvalidConfig);
        }
        self.sliding_window = Some(window);
        Ok(self)
    }
    pub fn sliding_window(&self) -> Option<u32> {
        self.sliding_window
    }
    /// Add F32 Q/K/V biases (empty, or one triple per layer), plus an optional
    /// F32 output bias. Bias vectors are immutable and charged by actual capacity.
    /// InvalidWeights indices follow the main tensors, then layer Q/K/V triples,
    /// then the optional output bias. Existing constructors remain bias-free.
    pub fn from_mixed_with_biases(
        config: DecoderConfig,
        tensors: Vec<DecoderWeight>,
        qkv_biases: Vec<[OwnedTensor<f32>; 3]>,
        output_bias: Option<OwnedTensor<f32>>,
        max_bytes: u64,
    ) -> Result<Self, DecoderError> {
        let mut model = Self::from_mixed(config, tensors, max_bytes)?;
        let (width, kv) = config.widths()?;
        if !qkv_biases.is_empty() && qkv_biases.len() != config.layers {
            return Err(DecoderError::InvalidWeights {
                index: model.tensors.len(),
            });
        }
        let mut index = model.tensors.len();
        for biases in &qkv_biases {
            for (bias, expected) in biases.iter().zip([width, kv, kv]) {
                if bias.metadata().shape().dimensions() != [expected]
                    || bias.as_slice().iter().any(|v| !v.is_finite())
                {
                    return Err(DecoderError::InvalidWeights { index });
                }
                model.bytes = model
                    .bytes
                    .checked_add(bias.allocation_bytes())
                    .filter(|&n| n <= max_bytes)
                    .ok_or(DecoderError::BudgetExceeded)?;
                index += 1;
            }
        }
        if let Some(bias) = &output_bias {
            if bias.metadata().shape().dimensions() != [config.vocabulary]
                || bias.as_slice().iter().any(|v| !v.is_finite())
            {
                return Err(DecoderError::InvalidWeights { index });
            }
            model.bytes = model
                .bytes
                .checked_add(bias.allocation_bytes())
                .filter(|&n| n <= max_bytes)
                .ok_or(DecoderError::BudgetExceeded)?;
        }
        model.qkv_biases = qkv_biases;
        model.output_bias = output_bias;
        Ok(model)
    }
    pub fn config(&self) -> DecoderConfig {
        self.config
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.bytes
    }
}

/// One sequence, sharing immutable weights and owning fixed-capacity caches. step()
/// stages every layer's K/V and commits only after finite final logits and all
/// append checks succeed. Any returned error preserves previous length/cache.
/// Optional shared block storage uses all-layer leases and direct staged online
/// attention. WorkerPool can host owned steps; no stochastic sampling.
pub struct IncrementalDecoder {
    weights: Arc<DecoderWeights>,
    caches: Vec<KvCache>,
    blocks: Option<BlockState>,
    len: usize,
    persistent_bytes: u64,
    max_bytes: u64,
    registry: KernelRegistry,
    attention: AttentionBackend,
    quantized_execution: QuantizedExecution,
    quantized_executor: rci_quant::optimized::QuantExecutor,
}
/// Explicit quantized projection policy. Existing constructors remain scalar.
/// SIMD changes reduction rounding; tiled SIMD is experimental. BF16 and
/// exceptional/overflow-risk activations retain scalar fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantizedExecution {
    Scalar,
    Simd,
    TiledSimd,
}
struct BlockState {
    pool: KvBlockPool,
    caches: Vec<BlockKvCache>,
}
/// Explicit opt-in; the reference backend remains the compatibility default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionBackend {
    Reference,
    Online,
}
/// Owns logits independently of decoder state; reports identify executed kernels.
#[derive(Debug)]
pub struct DecodeOutput {
    pub logits: OwnedTensor<f32>,
    pub reports: Vec<SelectionReport>,
    /// Direct scalar compressed operations, outside the FP32 kernel registry.
    pub quantized_reports: Vec<QuantizedReport>,
    /// In-place scalar F32 bias additions outside the kernel registry.
    pub bias_reports: Vec<BiasReport>,
    /// Direct block/staged online attention, outside the tensor-view registry.
    pub block_attention_reports: Vec<BlockAttentionReport>,
    /// Gemma-specific scalar operations outside the kernel registry.
    pub gemma_reports: Vec<GemmaReport>,
    pub start_position: usize,
    pub conservative_payload_bytes: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmaOperation {
    EmbeddingScale,
    GeluGating,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmaReport {
    pub operation: GemmaOperation,
    pub elements: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockAttentionReport {
    pub query_tokens: usize,
    pub key_tokens: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedOperation {
    Embedding,
    Gemm,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedReport {
    pub operation: QuantizedOperation,
    pub format: QuantFormat,
    pub tokens: usize,
    pub rows: usize,
    pub columns: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasOperation {
    Query,
    Key,
    Value,
    Output,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiasReport {
    pub operation: BiasOperation,
    pub tokens: usize,
    pub width: usize,
}
impl IncrementalDecoder {
    /// Choose projection arithmetic before any prefix is committed. Rejected
    /// after a nonempty prefix to avoid silently mixing execution policies.
    /// This policy adds no retained weight packing or worker threads.
    pub fn with_quantized_execution(
        mut self,
        policy: QuantizedExecution,
    ) -> Result<Self, DecoderError> {
        if self.len != 0 {
            return Err(DecoderError::InvalidConfig);
        }
        self.quantized_execution = policy;
        self.quantized_executor = match policy {
            QuantizedExecution::Scalar => rci_quant::optimized::QuantExecutor::scalar(),
            _ => rci_quant::optimized::QuantExecutor::new(),
        };
        Ok(self)
    }
    /// Configured policy, not a claim that every matrix executes native SIMD.
    pub fn quantized_execution(&self) -> QuantizedExecution {
        self.quantized_execution
    }

    pub fn new(weights: DecoderWeights, max_bytes: u64) -> Result<Self, DecoderError> {
        Self::new_with_attention(weights, max_bytes, AttentionBackend::Reference)
    }
    pub fn new_with_attention(
        weights: DecoderWeights,
        max_bytes: u64,
        attention: AttentionBackend,
    ) -> Result<Self, DecoderError> {
        Self::new_shared_with_attention(Arc::new(weights), max_bytes, attention)
    }
    /// Share validated immutable weights while keeping sequence caches private.
    /// Admission conservatively charges the full weight payload to each decoder;
    /// shared allocations must not be counted repeatedly as physical memory.
    pub fn new_shared(weights: Arc<DecoderWeights>, max_bytes: u64) -> Result<Self, DecoderError> {
        Self::new_shared_with_attention(weights, max_bytes, AttentionBackend::Reference)
    }
    pub fn new_shared_with_attention(
        weights: Arc<DecoderWeights>,
        max_bytes: u64,
        attention: AttentionBackend,
    ) -> Result<Self, DecoderError> {
        let cfg = weights.config;
        let capacity = usize::try_from(cfg.context).map_err(|_| DecoderError::InvalidConfig)?;
        let cache_config = KvCacheConfig::new(
            capacity,
            cfg.kv_heads,
            cfg.head_width,
            cfg.head_width,
            0,
            cfg.context,
        )?;
        let planned = cache_config
            .logical_bytes()
            .checked_mul(cfg.layers as u64)
            .and_then(|n| n.checked_add(weights.bytes))
            .filter(|&n| n <= max_bytes)
            .ok_or(DecoderError::BudgetExceeded)?;
        let mut caches = Vec::new();
        let mut bytes = weights.bytes;
        for _ in 0..cfg.layers {
            let cache = KvCache::new(cache_config, max_bytes - bytes)?;
            bytes = bytes
                .checked_add(cache.retained_payload_bytes())
                .filter(|&n| n <= max_bytes)
                .ok_or(DecoderError::BudgetExceeded)?;
            caches.push(cache);
        }
        debug_assert!(bytes >= planned);
        Ok(Self {
            weights,
            caches,
            blocks: None,
            len: 0,
            persistent_bytes: bytes,
            max_bytes,
            quantized_execution: QuantizedExecution::Scalar,
            quantized_executor: rci_quant::optimized::QuantExecutor::scalar(),
            registry: KernelRegistry::new(),
            attention,
        })
    }
    /// Explicit block-backed online attention with a private slab covering all
    /// layers at full context. Actual slab capacity is charged to this decoder.
    pub fn new_with_blocks(
        weights: DecoderWeights,
        max_bytes: u64,
        block_tokens: usize,
    ) -> Result<Self, DecoderError> {
        Self::new_shared_with_blocks(Arc::new(weights), max_bytes, block_tokens)
    }
    /// Share weights with a private, fully charged block slab.
    pub fn new_shared_with_blocks(
        weights: Arc<DecoderWeights>,
        max_bytes: u64,
        block_tokens: usize,
    ) -> Result<Self, DecoderError> {
        if block_tokens == 0 {
            return Err(DecoderError::InvalidConfig);
        }
        let cfg = weights.config;
        let blocks = (cfg.context as usize)
            .div_ceil(block_tokens)
            .checked_mul(cfg.layers)
            .ok_or(DecoderError::InvalidConfig)?;
        let config = KvBlockConfig::new(
            blocks,
            block_tokens,
            cfg.kv_heads,
            cfg.head_width,
            cfg.head_width,
        )?;
        let budget = max_bytes
            .checked_sub(weights.bytes)
            .ok_or(DecoderError::BudgetExceeded)?;
        let pool = KvBlockPool::new(config, budget)?;
        Self::new_shared_with_block_pool(weights, max_bytes, pool)
    }
    /// Shared slab admission is enforced by all-layer leases at each step.
    /// This decoder conservatively charges the *whole* slab plus its own weights;
    /// callers must not sum decoder budgets as distinct shared allocations.
    pub fn new_with_block_pool(
        weights: DecoderWeights,
        max_bytes: u64,
        pool: KvBlockPool,
    ) -> Result<Self, DecoderError> {
        Self::new_shared_with_block_pool(Arc::new(weights), max_bytes, pool)
    }
    /// Share both immutable weights and a lazily acquired block pool. Each
    /// decoder still charges the entire weights and slab conservatively.
    pub fn new_shared_with_block_pool(
        weights: Arc<DecoderWeights>,
        max_bytes: u64,
        pool: KvBlockPool,
    ) -> Result<Self, DecoderError> {
        let cfg = weights.config;
        let config = pool.config();
        if config.heads() != cfg.kv_heads
            || config.key_width() != cfg.head_width
            || config.value_width() != cfg.head_width
        {
            return Err(DecoderError::InvalidConfig);
        }
        let bytes = weights
            .bytes
            .checked_add(pool.stats()?.retained_payload_bytes)
            .filter(|&n| n <= max_bytes)
            .ok_or(DecoderError::BudgetExceeded)?;
        let mut caches = Vec::new();
        caches
            .try_reserve_exact(cfg.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        for _ in 0..cfg.layers {
            caches.push(pool.new_cache(cfg.context as usize, 0, cfg.context)?);
        }
        Ok(Self {
            weights,
            caches: Vec::new(),
            blocks: Some(BlockState { pool, caches }),
            len: 0,
            persistent_bytes: bytes,
            max_bytes,
            quantized_execution: QuantizedExecution::Scalar,
            quantized_executor: rci_quant::optimized::QuantExecutor::scalar(),
            registry: KernelRegistry::new(),
            attention: AttentionBackend::Online,
        })
    }
    /// Clone the ownership handle without copying validated tensor payloads.
    pub fn shared_weights(&self) -> Arc<DecoderWeights> {
        Arc::clone(&self.weights)
    }
    /// Pool admission pins the actual slab owner, independently of cache state.
    pub(crate) fn shared_block_pool(&self) -> Option<KvBlockPool> {
        self.blocks.as_ref().map(|blocks| blocks.pool.clone())
    }
    pub fn config(&self) -> DecoderConfig {
        self.weights.config
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.persistent_bytes
    }
    /// Conservative per-step weight/cache/activation payload admission limit.
    pub fn payload_limit_bytes(&self) -> u64 {
        self.max_bytes
    }
    pub fn layer_cache_len(&self, layer: usize) -> Option<usize> {
        match &self.blocks {
            Some(blocks) => blocks.caches.get(layer).map(BlockKvCache::len),
            None => self.caches.get(layer).map(KvCache::len),
        }
    }
    pub fn block_cache_stats(&self) -> Result<Option<KvBlockStats>, DecoderError> {
        self.blocks
            .as_ref()
            .map(|b| b.pool.stats().map_err(DecoderError::from))
            .transpose()
    }
    /// Clear sequence payload while preserving weights and slab allocation.
    /// Block caches return their blocks for reuse. A poisoned block pool returns
    /// an error without resetting any layer or changing the sequence length.
    pub fn reset(&mut self) -> Result<(), DecoderError> {
        if let Some(blocks) = &mut self.blocks {
            blocks.pool.reset_layers(&mut blocks.caches)?;
        }
        for cache in &mut self.caches {
            cache.reset();
        }
        self.len = 0;
        Ok(())
    }
    pub(crate) fn validate_chunk(&self, ids: &[u32]) -> Result<usize, DecoderError> {
        let cfg = self.weights.config;
        let tokens = ids.len();
        if tokens == 0 {
            return Err(DecoderError::EmptyChunk);
        }
        let end = self
            .len
            .checked_add(tokens)
            .filter(|&n| n <= cfg.context as usize)
            .ok_or(DecoderError::ContextExceeded)?;
        for (index, &id) in ids.iter().enumerate() {
            if usize::try_from(id).map_or(true, |id| id >= cfg.vocabulary) {
                return Err(KernelError::InvalidEmbeddingId {
                    index,
                    id,
                    vocabulary: cfg.vocabulary,
                }
                .into());
            }
        }
        Ok(end)
    }
    pub fn step(&mut self, ids: &[u32]) -> Result<DecodeOutput, DecoderError> {
        self.step_controlled(ids, &mut || false)
    }
    /// Cooperatively cancel at allocation/operator boundaries and immediately
    /// before cache commit. A cancelled step preserves all committed state.
    /// Individual kernels and the final all-layer commit are not interruptible.
    pub fn step_cancellable(
        &mut self,
        ids: &[u32],
        cancellation: &CancellationToken,
    ) -> Result<DecodeOutput, DecoderError> {
        self.step_controlled(ids, &mut || cancellation.is_cancelled())
    }
    pub(crate) fn step_controlled(
        &mut self,
        ids: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<DecodeOutput, DecoderError> {
        let end = self.validate_chunk(ids)?;
        if cancelled() {
            return Err(DecoderError::Cancelled);
        }
        let cfg = self.weights.config;
        let (query_width, kv) = cfg.widths()?;
        let width = self.weights.embedding_width();
        let tokens = ids.len();
        let pool = self.blocks.as_ref().map(|b| b.pool.clone());
        let reservation = match (&pool, &mut self.blocks) {
            (Some(pool), Some(blocks)) => Some(pool.reserve_layers(&mut blocks.caches, tokens)?),
            _ => None,
        };
        let mut block_attention_reports = Vec::new();
        let mut gemma_reports = Vec::new();
        let mut run = Run {
            quantized: match self.quantized_execution {
                QuantizedExecution::Scalar => None,
                policy => Some((
                    &self.quantized_executor,
                    policy == QuantizedExecution::TiledSimd,
                )),
            },
            registry: &self.registry,
            bytes: self.persistent_bytes,
            limit: self.max_bytes,
            reports: Vec::new(),
            quantized_reports: Vec::new(),
            bias_reports: Vec::new(),
            cancelled,
        };
        // Bound scratch separately, counting actual capacity in the same step budget.
        let scratch_elements = match self.attention {
            AttentionBackend::Reference => end,
            AttentionBackend::Online => cfg
                .head_width
                .checked_add(end.min(rci_attention::online::KEY_TILE))
                .ok_or(DecoderError::InvalidConfig)?,
        };
        let mut scratch = OwnedTensor::filled(
            TensorShape::new(&[scratch_elements])?,
            0f64,
            run.remaining(),
        )?;
        run.charge(scratch.allocation_bytes())?;
        let mut residual = run.allocate(&[tokens, width])?;
        match &self.weights.tensors[0] {
            DecoderWeight::F32(table) => run.dispatch(Request::Embedding {
                table: &table.view(),
                ids,
                out: &mut residual.view_mut(),
            })?,
            DecoderWeight::Quantized(table) => {
                run.check_cancelled()?;
                let q = table.view();
                q.embedding(ids, residual.as_mut_slice())?;
                run.record_quantized(QuantizedOperation::Embedding, q, tokens);
            }
        }
        if self.weights.gemma3.is_some() {
            run.check_cancelled()?;
            let scale = (width as f32).sqrt();
            for value in residual.as_mut_slice() {
                *value *= scale;
            }
            gemma_reports.push(GemmaReport {
                operation: GemmaOperation::EmbeddingScale,
                elements: residual.as_slice().len(),
            });
        }
        #[cfg(test)]
        checkpoint_trace::observe("scaled_embedding", &residual);
        let mut staged = Vec::new();
        for layer in 0..cfg.layers {
            let w = 1 + 9 * layer;
            let weights = &self.weights.tensors;
            let norm = run.norm(&residual, &weights[w], cfg.epsilon)?;
            #[cfg(test)]
            if layer == 0 {
                checkpoint_trace::observe("layer0_attention_norm", &norm);
            }
            let mut q = run.gemm(&norm, &weights[w + 1], &[tokens, query_width])?;
            let mut k = run.gemm(&norm, &weights[w + 2], &[tokens, kv])?;
            let mut v = run.gemm(&norm, &weights[w + 3], &[tokens, kv])?;
            if let Some(biases) = self.weights.qkv_biases.get(layer) {
                run.bias(&mut q, &biases[0], BiasOperation::Query)?;
                run.bias(&mut k, &biases[1], BiasOperation::Key)?;
                run.bias(&mut v, &biases[2], BiasOperation::Value)?;
            }
            if let Some(gemma) = &self.weights.gemma3 {
                let q_rows = run.reshape(&q, &[tokens * cfg.heads, cfg.head_width])?;
                let k_rows = run.reshape(&k, &[tokens * cfg.kv_heads, cfg.head_width])?;
                q = run.norm(&q_rows, &gemma.norms[layer][0], cfg.epsilon)?;
                k = run.norm(&k_rows, &gemma.norms[layer][1], cfg.epsilon)?;
            }
            let local = self
                .weights
                .gemma3
                .as_ref()
                .filter(|g| (layer + 1) % g.config.full_attention_interval != 0);
            let rope = local.map_or(cfg.rope, |g| g.config.local_rope);
            let q = run.reshape(&q, &[tokens, cfg.heads, cfg.head_width])?;
            let k = run.reshape(&k, &[tokens, cfg.kv_heads, cfg.head_width])?;
            let v = run.reshape(&v, &[tokens, cfg.kv_heads, cfg.head_width])?;
            let q = run.rope(&q, rope, self.len as u32)?;
            let k = run.rope(&k, rope, self.len as u32)?;
            let mut attended = run.allocate(&[tokens, cfg.heads, cfg.head_width])?;
            let mut config = CausalConfig::new(
                1. / (cfg.head_width as f32).sqrt(),
                self.len as u32,
                0,
                cfg.context,
            )
            .map_err(KernelError::from)?;
            if let Some(window) = local
                .map(|g| g.config.sliding_window)
                .or(self.weights.sliding_window)
            {
                config = config
                    .with_sliding_window(window)
                    .map_err(KernelError::from)?;
            }
            if let Some(reservation) = &reservation {
                run.check_cancelled()?;
                reservation.caches()[layer].attend_staged_with_config(
                    &q.view(),
                    config,
                    &BlockAppend {
                        position: self.len as u32,
                        keys: k.view(),
                        values: v.view(),
                    },
                    scratch.as_mut_slice(),
                    &mut attended.view_mut(),
                )?;
                block_attention_reports.push(BlockAttentionReport {
                    query_tokens: tokens,
                    key_tokens: end,
                    query_heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_width: cfg.head_width,
                });
            } else {
                let full_k = run.concatenate(&self.caches[layer].keys(), &k, end)?;
                let full_v = run.concatenate(&self.caches[layer].values(), &v, end)?;
                let qv = q.view();
                let kv = full_k.view();
                let vv = full_v.view();
                let mut ov = attended.view_mut();
                let request = match self.attention {
                    AttentionBackend::Reference => Request::CausalAttention {
                        q: &qv,
                        k: &kv,
                        v: &vv,
                        config,
                        workspace: scratch.as_mut_slice(),
                        out: &mut ov,
                    },
                    AttentionBackend::Online => Request::OnlineAttention {
                        q: &qv,
                        k: &kv,
                        v: &vv,
                        config,
                        workspace: scratch.as_mut_slice(),
                        out: &mut ov,
                    },
                };
                run.dispatch(request)?;
            }
            let merged = run.reshape(&attended, &[tokens, query_width])?;
            let mut projected = run.gemm(&merged, &weights[w + 4], &[tokens, width])?;
            if let Some(gemma) = &self.weights.gemma3 {
                projected = run.norm(&projected, &gemma.norms[layer][2], cfg.epsilon)?;
            }
            let attention_residual = run.add(&residual, &projected)?;
            let norm = run.norm(&attention_residual, &weights[w + 5], cfg.epsilon)?;
            let gate = run.gemm(&norm, &weights[w + 6], &[tokens, cfg.hidden_width])?;
            let up = run.gemm(&norm, &weights[w + 7], &[tokens, cfg.hidden_width])?;
            let mut gated = run.allocate(&[tokens, cfg.hidden_width])?;
            if self.weights.gemma3.is_some() {
                run.check_cancelled()?;
                // PyTorch/ggml tanh GELU convention, followed by elementwise up.
                for ((out, &x), &u) in gated
                    .as_mut_slice()
                    .iter_mut()
                    .zip(gate.as_slice())
                    .zip(up.as_slice())
                {
                    *out = gelu_tanh(x) * u;
                }
                gemma_reports.push(GemmaReport {
                    operation: GemmaOperation::GeluGating,
                    elements: gated.as_slice().len(),
                });
            } else {
                run.dispatch(Request::SwiGluRows {
                    gate: &gate.view(),
                    up: &up.view(),
                    out: &mut gated.view_mut(),
                })?;
            }
            let mut down = run.gemm(&gated, &weights[w + 8], &[tokens, width])?;
            if let Some(gemma) = &self.weights.gemma3 {
                down = run.norm(&down, &gemma.norms[layer][3], cfg.epsilon)?;
            }
            residual = run.add(&attention_residual, &down)?;
            staged.push((k, v));
        }
        let normalized = run.norm(
            &residual,
            &self.weights.tensors[1 + cfg.layers * 9],
            cfg.epsilon,
        )?;
        let mut logits = run.gemm(
            &normalized,
            &self.weights.tensors[2 + cfg.layers * 9],
            &[tokens, cfg.vocabulary],
        )?;
        if let Some(bias) = &self.weights.output_bias {
            run.bias(&mut logits, bias, BiasOperation::Output)?;
        }
        if logits.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(DecoderError::NonFiniteLogits);
        }
        for (cache, (k, v)) in self.caches.iter().zip(&staged) {
            cache.validate_append(self.len as u32, &k.view(), &v.view())?;
        }
        // No cancellation checks after this boundary: commit all layers or none.
        run.check_cancelled()?;
        if let Some(reservation) = reservation {
            let mut chunks = Vec::new();
            chunks
                .try_reserve_exact(staged.len())
                .map_err(|_| TensorError::AllocationFailed)?;
            chunks.extend(staged.iter().map(|(k, v)| BlockAppend {
                position: self.len as u32,
                keys: k.view(),
                values: v.view(),
            }));
            reservation.commit(&chunks)?;
        } else {
            for (cache, (k, v)) in self.caches.iter_mut().zip(&staged) {
                cache
                    .append(self.len as u32, &k.view(), &v.view())
                    .expect("all staged cache appends validated before commit");
            }
        }
        let start_position = self.len;
        self.len = end;
        Ok(DecodeOutput {
            logits,
            reports: run.reports,
            quantized_reports: run.quantized_reports,
            bias_reports: run.bias_reports,
            block_attention_reports,
            gemma_reports,
            start_position,
            conservative_payload_bytes: run.bytes,
        })
    }
}
fn gelu_tanh(x: f32) -> f32 {
    // The negative-infinity limit is zero, not -inf * 0 = NaN.
    if x == f32::NEG_INFINITY {
        return -0.;
    }
    0.5 * x * (1. + (std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
}
// Deliberately conservative: charges every temporary allocation in a step even
// after it is dropped. This bounds peak capacity without a new reuse planner.
struct Run<'a> {
    quantized: Option<(&'a rci_quant::optimized::QuantExecutor, bool)>,
    registry: &'a KernelRegistry,
    bytes: u64,
    limit: u64,
    reports: Vec<SelectionReport>,
    quantized_reports: Vec<QuantizedReport>,
    bias_reports: Vec<BiasReport>,
    cancelled: &'a mut dyn FnMut() -> bool,
}
impl Run<'_> {
    fn check_cancelled(&mut self) -> Result<(), DecoderError> {
        if (self.cancelled)() {
            Err(DecoderError::Cancelled)
        } else {
            Ok(())
        }
    }
    fn record_quantized(
        &mut self,
        operation: QuantizedOperation,
        q: rci_quant::QuantMatrix<'_>,
        tokens: usize,
    ) {
        self.quantized_reports.push(QuantizedReport {
            operation,
            format: q.format(),
            tokens,
            rows: q.rows(),
            columns: q.columns(),
        });
    }
    fn remaining(&self) -> u64 {
        self.limit - self.bytes
    }
    fn charge(&mut self, n: u64) -> Result<(), DecoderError> {
        self.bytes = self
            .bytes
            .checked_add(n)
            .filter(|&n| n <= self.limit)
            .ok_or(DecoderError::BudgetExceeded)?;
        Ok(())
    }
    fn allocate(&mut self, d: &[usize]) -> Result<OwnedTensor<f32>, DecoderError> {
        self.check_cancelled()?;
        let out = OwnedTensor::filled(TensorShape::new(d)?, 0f32, self.remaining())?;
        self.charge(out.allocation_bytes())?;
        Ok(out)
    }
    fn dispatch(&mut self, request: Request<'_, '_>) -> Result<(), DecoderError> {
        self.check_cancelled()?;
        self.reports.push(self.registry.run(request)?.report);
        Ok(())
    }
    fn gemm(
        &mut self,
        a: &OwnedTensor<f32>,
        b: &DecoderWeight,
        dims: &[usize],
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let mut out = self.allocate(dims)?;
        match b {
            DecoderWeight::F32(b) => self.dispatch(Request::Gemm {
                a: &a.view(),
                b: &b.view(),
                out: &mut out.view_mut(),
            })?,
            DecoderWeight::Quantized(b) => {
                self.check_cancelled()?;
                let q = b.view();
                match self.quantized {
                    None => q.gemm(dims[0], a.as_slice(), out.as_mut_slice())?,
                    Some((executor, false)) => {
                        executor.gemm(&q, dims[0], a.as_slice(), out.as_mut_slice())?
                    }
                    Some((executor, true)) => {
                        executor.gemm_tiled(&q, dims[0], a.as_slice(), out.as_mut_slice())?
                    }
                }
                self.record_quantized(QuantizedOperation::Gemm, q, dims[0]);
            }
        }
        Ok(out)
    }
    fn bias(
        &mut self,
        x: &mut OwnedTensor<f32>,
        bias: &OwnedTensor<f32>,
        operation: BiasOperation,
    ) -> Result<(), DecoderError> {
        self.check_cancelled()?;
        // Both dimensions and finite weight values were validated at ownership
        // construction. Apply after projection, before Q/K reshape and RoPE.
        let width = bias.as_slice().len();
        let tokens = x.as_slice().len() / width;
        for row in x.as_mut_slice().chunks_exact_mut(width) {
            for (value, bias) in row.iter_mut().zip(bias.as_slice()) {
                *value += bias;
            }
        }
        self.bias_reports.push(BiasReport {
            operation,
            tokens,
            width,
        });
        Ok(())
    }
    fn norm(
        &mut self,
        x: &OwnedTensor<f32>,
        weight: &DecoderWeight,
        epsilon: f32,
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let DecoderWeight::F32(weight) = weight else {
            return Err(DecoderError::InvalidConfig);
        };
        let mut out = self.allocate(x.metadata().shape().dimensions())?;
        self.dispatch(Request::RmsNormRows {
            input: &x.view(),
            weight: &weight.view(),
            epsilon,
            out: &mut out.view_mut(),
        })?;
        Ok(out)
    }
    fn reshape(
        &mut self,
        x: &OwnedTensor<f32>,
        dims: &[usize],
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let mut out = self.allocate(dims)?;
        self.dispatch(Request::Reshape {
            input: &x.view(),
            out: &mut out.view_mut(),
        })?;
        Ok(out)
    }
    fn rope(
        &mut self,
        x: &OwnedTensor<f32>,
        config: RopeConfig,
        start: u32,
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let mut out = self.allocate(x.metadata().shape().dimensions())?;
        self.dispatch(Request::Rope {
            input: &x.view(),
            positions: RopePositions::Contiguous { start },
            config,
            out: &mut out.view_mut(),
        })?;
        Ok(out)
    }
    fn add(
        &mut self,
        a: &OwnedTensor<f32>,
        b: &OwnedTensor<f32>,
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let mut out = self.allocate(a.metadata().shape().dimensions())?;
        self.dispatch(Request::AddRows {
            a: &a.view(),
            b: &b.view(),
            out: &mut out.view_mut(),
        })?;
        Ok(out)
    }
    fn concatenate(
        &mut self,
        prefix: &rci_tensor::TensorView<'_, f32>,
        chunk: &OwnedTensor<f32>,
        length: usize,
    ) -> Result<OwnedTensor<f32>, DecoderError> {
        let dims = chunk.metadata().shape().dimensions();
        let mut out = self.allocate(&[length, dims[1], dims[2]])?;
        let prefix = prefix
            .as_contiguous_slice()
            .expect("cache contiguous prefix");
        let (a, b) = out.as_mut_slice().split_at_mut(prefix.len());
        a.copy_from_slice(prefix);
        b.copy_from_slice(chunk.as_slice());
        Ok(out)
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    fn decoder(backend: AttentionBackend) -> IncrementalDecoder {
        decoder_with_storage(backend, false)
    }
    fn decoder_with_storage(backend: AttentionBackend, blocked: bool) -> IncrementalDecoder {
        let config = DecoderConfig {
            vocabulary: 3,
            heads: 2,
            kv_heads: 1,
            head_width: 2,
            hidden_width: 6,
            layers: 2,
            context: 16,
            epsilon: 1e-5,
            rope: RopeConfig::new(2, 10000., 1., 16, crate::RopeLayout::SplitHalf).unwrap(),
        };
        let mut dims = vec![vec![3, 4]];
        for _ in 0..2 {
            dims.extend([
                vec![4],
                vec![4, 4],
                vec![4, 2],
                vec![4, 2],
                vec![4, 4],
                vec![4],
                vec![4, 6],
                vec![4, 6],
                vec![6, 4],
            ]);
        }
        dims.extend([vec![4], vec![4, 3]]);
        let tensors = dims
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let shape = TensorShape::new(d).unwrap();
                let data = (0..shape.elements())
                    .map(|j| {
                        if d.len() == 1 {
                            1.
                        } else {
                            ((i * 3 + j * 7) % 23) as f32 / 64. - 0.125
                        }
                    })
                    .collect();
                OwnedTensor::from_vec(shape, data, 1 << 20).unwrap()
            })
            .collect();
        let weights = DecoderWeights::new(config, tensors, 1 << 20).unwrap();
        if blocked {
            IncrementalDecoder::new_with_blocks(weights, 1 << 20, 2).unwrap()
        } else {
            IncrementalDecoder::new_with_attention(weights, 1 << 20, backend).unwrap()
        }
    }
    fn biased_decoder(backend: AttentionBackend, blocked: bool) -> IncrementalDecoder {
        let plain = decoder_with_storage(backend, blocked);
        let weights = Arc::try_unwrap(plain.weights).unwrap();
        let vector = |n: usize, offset: usize| {
            OwnedTensor::from_vec(
                TensorShape::new(&[n]).unwrap(),
                (0..n).map(|i| (i + offset) as f32 / 32. - 0.2).collect(),
                1 << 20,
            )
            .unwrap()
        };
        let biases = (0..2)
            .map(|i| [vector(4, i), vector(2, i + 1), vector(2, i + 2)])
            .collect();
        let weights = DecoderWeights::from_mixed_with_biases(
            weights.config,
            weights.tensors,
            biases,
            Some(vector(3, 3)),
            1 << 20,
        )
        .unwrap();
        if blocked {
            IncrementalDecoder::new_with_blocks(weights, 1 << 20, 2).unwrap()
        } else {
            IncrementalDecoder::new_with_attention(weights, 1 << 20, backend).unwrap()
        }
    }
    fn gemma_decoder(backend: AttentionBackend, blocked: bool, window: u32) -> IncrementalDecoder {
        let plain = decoder_with_storage(backend, blocked);
        let main = Arc::try_unwrap(plain.weights).unwrap();
        let cfg = main.config;
        let vector = |n, offset: usize| {
            OwnedTensor::from_vec(
                TensorShape::new(&[n]).unwrap(),
                (0..n).map(|i| 0.75 + (i + offset) as f32 / 32.).collect(),
                1 << 20,
            )
            .unwrap()
        };
        let norms = (0..cfg.layers)
            .map(|i| Gemma3LayerNorms {
                query: vector(cfg.head_width, i),
                key: vector(cfg.head_width, i + 1),
                post_attention: vector(4, i + 2),
                post_feedforward: vector(4, i + 3),
            })
            .collect();
        let weights = DecoderWeights::from_gemma3(
            cfg,
            main.tensors,
            Gemma3Config {
                embedding_width: 4,
                local_rope: RopeConfig::new(2, 17., 1., 16, crate::RopeLayout::SplitHalf).unwrap(),
                sliding_window: window,
                full_attention_interval: 2,
            },
            norms,
            1 << 20,
        )
        .unwrap();
        if blocked {
            IncrementalDecoder::new_with_blocks(weights, 1 << 20, 2).unwrap()
        } else {
            IncrementalDecoder::new_with_attention(weights, 1 << 20, backend).unwrap()
        }
    }
    #[test]
    fn gemma_policy_validation_and_gelu_limits() {
        assert_eq!(gelu_tanh(f32::NEG_INFINITY), -0.);
        assert_eq!(gelu_tanh(f32::INFINITY), f32::INFINITY);
        assert!(gelu_tanh(f32::NAN).is_nan());
        for x in [-100., -10., -3., -1., 0., 0.25, 1., 3., 10., 100.] {
            let expected = 0.5
                * x as f64
                * (1.
                    + (std::f64::consts::FRAC_2_PI.sqrt()
                        * (x as f64 + 0.044715 * (x as f64).powi(3)))
                    .tanh());
            assert!((gelu_tanh(x) as f64 - expected).abs() < 2e-6 * (1. + expected.abs()));
        }
        for variant in 0..10 {
            let state = gemma_decoder(AttentionBackend::Reference, false, 2);
            let mut weights = Arc::try_unwrap(state.weights).unwrap();
            let mut gemma = weights.gemma3.take().unwrap();
            let mut budget = 1 << 20;
            match variant {
                0 => gemma.config.embedding_width = 0,
                1 => gemma.config.sliding_window = 0,
                2 => gemma.config.full_attention_interval = 0,
                3 => {
                    gemma.norms.pop();
                }
                4 => {
                    gemma.config.local_rope =
                        RopeConfig::new(2, 17., 1., 1, crate::RopeLayout::SplitHalf).unwrap()
                }
                5 => {
                    gemma.config.local_rope =
                        RopeConfig::new(2, 17., 1., 16, crate::RopeLayout::Interleaved).unwrap()
                }
                6 => {
                    if let DecoderWeight::F32(n) = &mut gemma.norms[0][0] {
                        n.as_mut_slice()[0] = f32::NAN;
                    }
                }
                7 => {
                    gemma.norms[0][0] = DecoderWeight::F32(
                        OwnedTensor::filled(TensorShape::new(&[3]).unwrap(), 1., 1024).unwrap(),
                    )
                }
                8 => budget = weights.bytes - 1,
                _ => {
                    weights.config.rope =
                        RopeConfig::new(2, 17., 1., 16, crate::RopeLayout::Interleaved).unwrap()
                }
            }
            let vector = |v| match v {
                DecoderWeight::F32(t) => t,
                _ => unreachable!(),
            };
            let norms = gemma
                .norms
                .into_iter()
                .map(|[q, k, a, f]| Gemma3LayerNorms {
                    query: vector(q),
                    key: vector(k),
                    post_attention: vector(a),
                    post_feedforward: vector(f),
                })
                .collect();
            assert!(
                DecoderWeights::from_gemma3(
                    weights.config,
                    weights.tensors,
                    gemma.config,
                    norms,
                    budget
                )
                .is_err(),
                "variant {variant}"
            );
        }
    }
    fn snapshot(state: &IncrementalDecoder) -> Vec<Vec<f32>> {
        if let Some(blocks) = &state.blocks {
            let cfg = state.config();
            return blocks
                .caches
                .iter()
                .flat_map(|c| {
                    let shape = TensorShape::new(&[c.len(), cfg.kv_heads, cfg.head_width]).unwrap();
                    let mut k = OwnedTensor::filled(shape.clone(), 0f32, 1 << 20).unwrap();
                    let mut v = OwnedTensor::filled(shape, 0f32, 1 << 20).unwrap();
                    c.copy_committed(&mut k.view_mut(), &mut v.view_mut())
                        .unwrap();
                    [k.as_slice().to_vec(), v.as_slice().to_vec()]
                })
                .collect();
        }
        state
            .caches
            .iter()
            .flat_map(|c| {
                [
                    c.keys().as_contiguous_slice().unwrap().to_vec(),
                    c.values().as_contiguous_slice().unwrap().to_vec(),
                ]
            })
            .collect()
    }
    #[test]
    fn every_decoder_checkpoint_including_precommit_preserves_all_caches_and_allows_retry() {
        for window in [None, Some(1), Some(2)] {
            for (backend, blocked, mode) in [
                (AttentionBackend::Reference, false, 0),
                (AttentionBackend::Online, false, 0),
                (AttentionBackend::Online, true, 0),
                (AttentionBackend::Reference, false, 1),
                (AttentionBackend::Online, false, 1),
                (AttentionBackend::Online, true, 1),
                (AttentionBackend::Reference, false, 2),
                (AttentionBackend::Online, false, 2),
                (AttentionBackend::Online, true, 2),
            ] {
                let make = || {
                    let mut decoder = match mode {
                        1 => biased_decoder(backend, blocked),
                        2 => gemma_decoder(backend, blocked, window.unwrap_or(3)),
                        _ => decoder_with_storage(backend, blocked),
                    };
                    if mode != 2 {
                        Arc::get_mut(&mut decoder.weights).unwrap().sliding_window = window;
                    }
                    decoder
                };
                let mut probe = make();
                probe.step(&[1]).unwrap();
                let mut count = 0;
                let expected = probe
                    .step_controlled(&[2, 0], &mut || {
                        count += 1;
                        false
                    })
                    .unwrap();
                assert!(count > 50);
                let expected_caches = snapshot(&probe);
                for stop in 1..=count {
                    let mut state = make();
                    state.step(&[1]).unwrap();
                    let before = snapshot(&state);
                    let retained = state.retained_payload_bytes();
                    let stats = state.block_cache_stats().unwrap();
                    let mut checks = 0;
                    let error = state
                        .step_controlled(&[2, 0], &mut || {
                            checks += 1;
                            checks == stop
                        })
                        .unwrap_err();
                    assert!(matches!(error, DecoderError::Cancelled));
                    assert_eq!(checks, stop);
                    assert_eq!(state.len(), 1);
                    assert_eq!(state.retained_payload_bytes(), retained);
                    assert_eq!(snapshot(&state), before);
                    assert_eq!(state.block_cache_stats().unwrap(), stats);
                    let retried = state.step(&[2, 0]).unwrap();
                    assert_eq!(retried.logits.as_slice(), expected.logits.as_slice());
                    assert_eq!(snapshot(&state), expected_caches);
                }
            }
        }
    }
    #[test]
    fn late_temporary_budget_failure_returns_all_layer_block_leases_and_allows_retry() {
        for gemma in [false, true] {
            let make = || {
                if gemma {
                    gemma_decoder(AttentionBackend::Online, true, 2)
                } else {
                    decoder_with_storage(AttentionBackend::Online, true)
                }
            };
            let mut oracle = make();
            oracle.step(&[1]).unwrap();
            let expected = oracle.step(&[2, 0]).unwrap();
            let mut state = make();
            state.step(&[1]).unwrap();
            let before = snapshot(&state);
            let stats = state.block_cache_stats().unwrap();
            state.max_bytes = expected.conservative_payload_bytes - 1;
            assert!(state.step(&[2, 0]).is_err());
            assert_eq!(state.len(), 1);
            assert_eq!(snapshot(&state), before);
            assert_eq!(state.block_cache_stats().unwrap(), stats);
            state.max_bytes = 1 << 20;
            assert_eq!(
                state.step(&[2, 0]).unwrap().logits.as_slice(),
                expected.logits.as_slice()
            );
            assert_eq!(snapshot(&state), snapshot(&oracle));
        }
    }
    #[test]
    fn cancellation_during_later_prefill_chunk_reports_committed_prefix_and_suffix_retry() {
        let mut probe = decoder(AttentionBackend::Online);
        let mut first_checks = 0;
        probe
            .step_controlled(&[1, 2], &mut || {
                first_checks += 1;
                false
            })
            .unwrap();
        let mut state = decoder(AttentionBackend::Online);
        let mut count = 0;
        let error = state
            .prefill_controlled(&[1, 2, 0, 1, 2], 2, &mut || {
                count += 1;
                count == first_checks + 10
            })
            .unwrap_err();
        assert_eq!(error.committed_tokens, 2);
        assert!(matches!(error.source, DecoderError::Cancelled));
        assert_eq!(state.len(), 2);
        assert_eq!(snapshot(&state), snapshot(&probe));
        state.prefill_chunked(&[0, 1, 2], 2).unwrap();
        probe.prefill_chunked(&[0, 1, 2], 2).unwrap();
        assert_eq!(snapshot(&state), snapshot(&probe));
        assert_eq!(state.len(), 5);
    }
}
