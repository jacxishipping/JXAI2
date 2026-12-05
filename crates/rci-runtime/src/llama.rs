//! Strict, bounded GGUF adapter for conventional dense Llama decoders.
//! This adapter consumes already converted GGUF Q/K ordering (adjacent RoPE
//! pairs), not original Hugging Face or Meta tensor files. Token IDs only.
use crate::{
    RopeConfig, RopeLayout,
    decoder::{
        DecoderConfig, DecoderError, DecoderWeight, DecoderWeights, Gemma3Config, Gemma3LayerNorms,
    },
};
use rci_gguf::{GgufError, GgufInfo, MetadataValue, ParseLimits, TensorInfo, TensorType};
use rci_quant::{OwnedQuantMatrix, QuantError, QuantFormat};
use rci_tensor::{OwnedTensor, TensorError, TensorShape};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug)]
pub enum LlamaLoadError {
    Gguf(GgufError),
    Io(std::io::Error),
    Metadata(String),
    Unsupported(String),
    Tensor(String),
    BudgetExceeded,
    Storage(TensorError),
    Decoder(DecoderError),
    Quant(QuantError),
}
impl std::fmt::Display for LlamaLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "dense GGUF directory: {e}"),
            Self::Io(e) => write!(f, "dense weight input: {e}"),
            Self::Metadata(key) => write!(f, "missing or invalid dense decoder metadata: {key}"),
            Self::Unsupported(feature) => write!(f, "unsupported dense GGUF feature: {feature}"),
            Self::Tensor(name) => write!(
                f,
                "missing, unexpected, nonfinite or misshaped dense tensor: {name}"
            ),
            Self::BudgetExceeded => write!(f, "dense retained weight payload budget exceeded"),
            Self::Storage(e) => write!(f, "dense weight storage: {e}"),
            Self::Decoder(e) => write!(f, "dense decoder configuration: {e}"),
            Self::Quant(e) => write!(f, "dense retained weight: {e}"),
        }
    }
}
impl std::error::Error for LlamaLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::Storage(e) => Some(e),
            Self::Decoder(e) => Some(e),
            Self::Quant(e) => Some(e),
            _ => None,
        }
    }
}
impl From<GgufError> for LlamaLoadError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}
impl From<std::io::Error> for LlamaLoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<TensorError> for LlamaLoadError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<DecoderError> for LlamaLoadError {
    fn from(e: DecoderError) -> Self {
        Self::Decoder(e)
    }
}

pub struct LlamaLoadOptions {
    pub parse_limits: ParseLimits,
    pub max_weight_bytes: u64,
    /// None uses the GGUF-declared context. A smaller positive context bounds
    /// caches; extension beyond the declared ceiling is unsupported. Metadata
    /// alone does not establish the checkpoint's actual training context.
    pub context_limit: Option<u32>,
}
impl Default for LlamaLoadOptions {
    fn default() -> Self {
        Self {
            parse_limits: ParseLimits::default(),
            max_weight_bytes: 512 * 1024 * 1024,
            context_limit: None,
        }
    }
}
/// Owns weights and vocabulary pieces, not an encoding algorithm.
/// Pieces may contain tokenizer-specific markers and are not decoded text.
pub struct LoadedLlama {
    pub weights: DecoderWeights,
    pub token_pieces: Vec<String>,
    pub bos_token: Option<u32>,
    pub eos_token: Option<u32>,
}
type Result<T> = std::result::Result<T, LlamaLoadError>;
fn integer(info: &GgufInfo, key: &str) -> Result<usize> {
    let value = match info.metadata.get(key) {
        Some(MetadataValue::U32(n)) => u64::from(*n),
        Some(MetadataValue::U64(n)) => *n,
        _ => return Err(LlamaLoadError::Metadata(key.into())),
    };
    usize::try_from(value)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| LlamaLoadError::Metadata(key.into()))
}
fn float(info: &GgufInfo, key: &str, default: Option<f32>) -> Result<f32> {
    let value = match info.metadata.get(key) {
        Some(MetadataValue::F32Bits(n)) => f32::from_bits(*n),
        None if default.is_some() => default.unwrap(),
        _ => return Err(LlamaLoadError::Metadata(key.into())),
    };
    if value.is_finite() && value > 0. {
        Ok(value)
    } else {
        Err(LlamaLoadError::Metadata(key.into()))
    }
}
fn special(info: &GgufInfo, key: &str, vocabulary: usize) -> Result<Option<u32>> {
    match info.metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::U32(id)) if (*id as u64) < vocabulary as u64 => Ok(Some(*id)),
        _ => Err(LlamaLoadError::Metadata(key.into())),
    }
}
struct Mapping {
    name: String,
    shape: Vec<usize>,
    disk: Vec<u64>,
    transpose: bool,
}
impl Mapping {
    fn new(name: String, shape: &[usize], transpose: bool) -> Self {
        let disk = if shape.len() == 1 || transpose {
            shape.iter().map(|&n| n as u64).collect()
        } else {
            shape.iter().rev().map(|&n| n as u64).collect()
        };
        Self {
            name,
            shape: shape.to_vec(),
            disk,
            transpose,
        }
    }
}
/// Parse and validate all metadata, tensor mappings, types and logical weight
/// bytes before reading any payload. Input must be an immutable file snapshot
/// for the duration of this call. Allocations count actual retained capacities;
/// parser metadata and a fixed 4 KiB read buffer are outside the weight budget.
/// Unknown llama.* execution metadata and extra tensors fail closed.
pub fn load_llama_f32<R: Read + Seek>(
    reader: &mut R,
    options: &LlamaLoadOptions,
) -> Result<LoadedLlama> {
    load_arch(reader, options, false, DenseArchitecture::Llama)
}
/// Load FP32 normalization weights and FP32/Q4_0/Q8_0/F16/BF16 matrices. Retained
/// matrices retain their GGUF output-major blocks; no FP32 matrix expansion.
/// Tied output weights are copied in their retained format and budgeted twice.
/// Other tensor types remain explicitly unsupported.
pub fn load_llama<R: Read + Seek>(
    reader: &mut R,
    options: &LlamaLoadOptions,
) -> Result<LoadedLlama> {
    load_arch(reader, options, true, DenseArchitecture::Llama)
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseArchitecture {
    Llama,
    Qwen2,
    MistralSwa(u32),
    Gemma3,
}
impl DenseArchitecture {
    fn name(self) -> &'static str {
        match self {
            Self::Llama | Self::MistralSwa(_) => "llama",
            Self::Qwen2 => "qwen2",
            Self::Gemma3 => "gemma3",
        }
    }
}
pub(crate) fn load_arch<R: Read + Seek>(
    reader: &mut R,
    options: &LlamaLoadOptions,
    compressed: bool,
    architecture: DenseArchitecture,
) -> Result<LoadedLlama> {
    if architecture == DenseArchitecture::MistralSwa(0) {
        return Err(LlamaLoadError::Unsupported(
            "Mistral sliding window must be positive".into(),
        ));
    }
    let mut info = GgufInfo::read(reader, &options.parse_limits)?;
    if !matches!(info.metadata.get("general.architecture"), Some(MetadataValue::String(s)) if s == architecture.name())
    {
        return Err(LlamaLoadError::Unsupported(format!(
            "general.architecture (expected {})",
            architecture.name()
        )));
    }
    let prefix = format!("{}.", architecture.name());
    let metadata_key = |suffix: &str| format!("{prefix}{suffix}");
    const ALLOWED: &[&str] = &[
        "context_length",
        "embedding_length",
        "block_count",
        "feed_forward_length",
        "vocab_size",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon",
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
        "rope.freq_base",
        "rope.scaling.type",
        "rope.scaling.factor",
        "rope.scale_linear",
        "tensor_data_layout",
    ];
    for key in info.metadata.keys() {
        if let Some(suffix) = key.strip_prefix(&prefix) {
            if !(ALLOWED.contains(&suffix)
                || suffix == "attention.sliding_window"
                    && matches!(architecture, DenseArchitecture::MistralSwa(_))
                || architecture == DenseArchitecture::Gemma3
                    && [
                        "attention.sliding_window",
                        "attention.sliding_window_pattern",
                        "rope.freq_base_swa",
                    ]
                    .contains(&suffix))
            {
                return Err(LlamaLoadError::Unsupported(key.clone()));
            }
        }
    }
    if let Some(value) = info.metadata.get(&metadata_key("tensor_data_layout")) {
        if !matches!(value, MetadataValue::String(s) if s == "reference") {
            return Err(LlamaLoadError::Unsupported(metadata_key(
                "tensor_data_layout",
            )));
        }
    }
    if let Some(value) = info.metadata.get(&metadata_key("rope.scaling.type")) {
        if !matches!(value, MetadataValue::String(s) if s == "none") {
            return Err(LlamaLoadError::Unsupported(format!(
                "{} (only none)",
                metadata_key("rope.scaling.type")
            )));
        }
    }
    for key in [
        &metadata_key("rope.scaling.factor"),
        &metadata_key("rope.scale_linear"),
    ] {
        if float(&info, key, Some(1.))? != 1. {
            return Err(LlamaLoadError::Unsupported(key.into()));
        }
    }
    let sliding_window = if let DenseArchitecture::MistralSwa(window) = architecture {
        let key = metadata_key("attention.sliding_window");
        if info.metadata.contains_key(&key) && integer(&info, &key)? != window as usize {
            return Err(LlamaLoadError::Unsupported(
                "Mistral sliding window differs from explicit configuration".into(),
            ));
        }
        Some(window)
    } else {
        None
    };
    let width = integer(&info, &metadata_key("embedding_length"))?;
    let heads = integer(&info, &metadata_key("attention.head_count"))?;
    let kv_heads = if info
        .metadata
        .contains_key(&metadata_key("attention.head_count_kv"))
    {
        integer(&info, &metadata_key("attention.head_count_kv"))?
    } else {
        heads
    };
    let layers = integer(&info, &metadata_key("block_count"))?;
    let hidden = integer(&info, &metadata_key("feed_forward_length"))?;
    // The pinned Gemma3 27B profile scales scores by embedding_width/heads,
    // not head_width. Do not silently apply this adapter's baseline scale.
    if architecture == DenseArchitecture::Gemma3 && layers == 62 {
        return Err(LlamaLoadError::Unsupported(
            "Gemma3 27B non-head-width attention scaling".into(),
        ));
    }
    if (architecture != DenseArchitecture::Gemma3 && width % heads != 0)
        || heads % kv_heads != 0
        || layers > 4096
    {
        return Err(LlamaLoadError::Metadata(
            "head divisibility or block count".into(),
        ));
    }
    let d = if architecture == DenseArchitecture::Gemma3 {
        integer(&info, &metadata_key("attention.key_length"))?
    } else {
        width / heads
    };
    let query = heads.checked_mul(d).ok_or(LlamaLoadError::BudgetExceeded)?;
    let rotary = if matches!(
        architecture,
        DenseArchitecture::Qwen2 | DenseArchitecture::Gemma3
    ) && !info
        .metadata
        .contains_key(&metadata_key("rope.dimension_count"))
    {
        d
    } else {
        integer(&info, &metadata_key("rope.dimension_count"))?
    };
    if rotary != d {
        return Err(LlamaLoadError::Unsupported("partial rotary head".into()));
    }
    for key in [
        &metadata_key("attention.key_length"),
        &metadata_key("attention.value_length"),
    ] {
        if info.metadata.contains_key(key) && integer(&info, key)? != d {
            return Err(LlamaLoadError::Unsupported(key.into()));
        }
    }
    let trained = u32::try_from(integer(&info, &metadata_key("context_length"))?)
        .map_err(|_| LlamaLoadError::Metadata(metadata_key("context_length")))?;
    let context = options.context_limit.unwrap_or(trained);
    if context == 0 || context > trained {
        return Err(LlamaLoadError::Unsupported(
            "context extension or zero context".into(),
        ));
    }
    let tokens = match info.metadata.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array {
            element_type: 8,
            values,
        }) if !values.is_empty()
            && values.iter().all(|v| matches!(v, MetadataValue::String(_))) =>
        {
            values.len()
        }
        _ => return Err(LlamaLoadError::Metadata("tokenizer.ggml.tokens".into())),
    };
    if u32::try_from(tokens).is_err()
        || (info.metadata.contains_key(&metadata_key("vocab_size"))
            && integer(&info, &metadata_key("vocab_size"))? != tokens)
    {
        return Err(LlamaLoadError::Metadata(metadata_key("vocab_size")));
    }
    let bos_token = special(&info, "tokenizer.ggml.bos_token_id", tokens)?;
    let eos_token = special(&info, "tokenizer.ggml.eos_token_id", tokens)?;
    let config = DecoderConfig {
        vocabulary: tokens,
        heads,
        kv_heads,
        head_width: d,
        hidden_width: hidden,
        layers,
        context,
        epsilon: float(
            &info,
            &metadata_key("attention.layer_norm_rms_epsilon"),
            None,
        )?,
        rope: RopeConfig::new(
            rotary,
            float(
                &info,
                &metadata_key("rope.freq_base"),
                if architecture == DenseArchitecture::Gemma3 {
                    None
                } else {
                    Some(10000.)
                },
            )?,
            1.,
            context,
            if matches!(
                architecture,
                DenseArchitecture::Qwen2 | DenseArchitecture::Gemma3
            ) {
                RopeLayout::SplitHalf
            } else {
                RopeLayout::Interleaved
            },
        )
        .map_err(|e| LlamaLoadError::Decoder(DecoderError::Kernel(e)))?,
    };
    let gemma3 = if architecture == DenseArchitecture::Gemma3 {
        let key = metadata_key("attention.sliding_window");
        let sliding_window =
            u32::try_from(integer(&info, &key)?).map_err(|_| LlamaLoadError::Metadata(key))?;
        let pattern = metadata_key("attention.sliding_window_pattern");
        let full_attention_interval = if info.metadata.contains_key(&pattern) {
            integer(&info, &pattern)?
        } else {
            6
        };
        Some(Gemma3Config {
            embedding_width: width,
            local_rope: RopeConfig::new(
                d,
                float(&info, &metadata_key("rope.freq_base_swa"), Some(10000.))?,
                1.,
                context,
                RopeLayout::SplitHalf,
            )
            .map_err(|e| LlamaLoadError::Decoder(DecoderError::Kernel(e)))?,
            sliding_window,
            full_attention_interval,
        })
    } else {
        None
    };
    let kv = kv_heads
        .checked_mul(d)
        .ok_or(LlamaLoadError::BudgetExceeded)?;
    let mut mapping = vec![Mapping::new(
        "token_embd.weight".into(),
        &[tokens, width],
        false,
    )];
    for layer in 0..layers {
        for (name, shape, transpose) in [
            ("attn_norm", vec![width], false),
            ("attn_q", vec![width, query], true),
            ("attn_k", vec![width, kv], true),
            ("attn_v", vec![width, kv], true),
            ("attn_output", vec![query, width], true),
            ("ffn_norm", vec![width], false),
            ("ffn_gate", vec![width, hidden], true),
            ("ffn_up", vec![width, hidden], true),
            ("ffn_down", vec![hidden, width], true),
        ] {
            mapping.push(Mapping::new(
                format!("blk.{layer}.{name}.weight"),
                &shape,
                transpose,
            ));
        }
    }
    mapping.push(Mapping::new("output_norm.weight".into(), &[width], false));
    let tied = !info.tensors.iter().any(|t| t.name == "output.weight");
    mapping.push(Mapping::new(
        if tied {
            "token_embd.weight"
        } else {
            "output.weight"
        }
        .into(),
        &[width, tokens],
        true,
    ));
    let has_output_bias = architecture == DenseArchitecture::Qwen2
        && info.tensors.iter().any(|t| t.name == "output.bias");
    if architecture == DenseArchitecture::Qwen2 {
        for layer in 0..layers {
            for (name, count) in [("q", width), ("k", kv), ("v", kv)] {
                mapping.push(Mapping::new(
                    format!("blk.{layer}.attn_{name}.bias"),
                    &[count],
                    false,
                ));
            }
        }
        if has_output_bias {
            mapping.push(Mapping::new("output.bias".into(), &[tokens], false));
        }
    }
    if gemma3.is_some() {
        for layer in 0..layers {
            for (name, count) in [
                ("attn_q_norm", d),
                ("attn_k_norm", d),
                ("post_attention_norm", width),
                ("post_ffw_norm", width),
            ] {
                mapping.push(Mapping::new(
                    format!("blk.{layer}.{name}.weight"),
                    &[count],
                    false,
                ));
            }
        }
    }
    let directory: BTreeMap<_, _> = info.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let expected_names: BTreeSet<_> = mapping.iter().map(|m| m.name.as_str()).collect();
    for tensor in &info.tensors {
        if !expected_names.contains(tensor.name.as_str()) {
            return Err(LlamaLoadError::Tensor(tensor.name.clone()));
        }
    }
    let mut logical = 0u64;
    for m in &mapping {
        let tensor = directory
            .get(m.name.as_str())
            .ok_or_else(|| LlamaLoadError::Tensor(m.name.clone()))?;
        if tensor.tensor_type != TensorType::F32
            && !(compressed
                && m.shape.len() == 2
                && matches!(
                    tensor.tensor_type,
                    TensorType::Q4_0 | TensorType::Q8_0 | TensorType::F16 | TensorType::BF16
                ))
        {
            return Err(LlamaLoadError::Unsupported(format!(
                "{}: {:?}; expected F32, or Q4_0/Q8_0/F16/BF16 for matrices in dense loader",
                m.name, tensor.tensor_type
            )));
        }
        if tensor.dimensions != m.disk {
            return Err(LlamaLoadError::Tensor(m.name.clone()));
        }
        logical = logical
            .checked_add(tensor.byte_len)
            .filter(|&n| n <= options.max_weight_bytes)
            .ok_or(LlamaLoadError::BudgetExceeded)?;
    }
    let mut tensors = Vec::new();
    let mut retained = 0;
    for m in &mapping {
        let tensor = directory[m.name.as_str()];
        let remaining = options.max_weight_bytes - retained;
        let weight = if tensor.tensor_type == TensorType::F32 {
            let weight = read_weight(reader, tensor, m, remaining)?;
            retained += weight.allocation_bytes();
            DecoderWeight::F32(weight)
        } else {
            if tensor.byte_len > remaining {
                return Err(LlamaLoadError::BudgetExceeded);
            }
            let format = match tensor.tensor_type {
                TensorType::Q4_0 => QuantFormat::Q4_0,
                TensorType::Q8_0 => QuantFormat::Q8_0,
                TensorType::F16 => QuantFormat::F16,
                TensorType::BF16 => QuantFormat::BF16,
                _ => unreachable!("types checked in preflight"),
            };
            let len =
                usize::try_from(tensor.byte_len).map_err(|_| LlamaLoadError::BudgetExceeded)?;
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|_| TensorError::AllocationFailed)?;
            if u64::try_from(data.capacity()).map_err(|_| LlamaLoadError::BudgetExceeded)?
                > remaining
            {
                return Err(LlamaLoadError::BudgetExceeded);
            }
            data.resize(len, 0u8);
            reader.seek(SeekFrom::Start(tensor.file_offset))?;
            reader.read_exact(&mut data)?;
            let (rows, cols) = if m.transpose {
                (m.shape[1], m.shape[0])
            } else {
                (m.shape[0], m.shape[1])
            };
            let weight = OwnedQuantMatrix::from_vec(format, rows, cols, data, remaining)
                .map_err(LlamaLoadError::Quant)?;
            retained += weight.allocation_bytes();
            DecoderWeight::Quantized(weight)
        };
        tensors.push(weight);
    }
    let weights = if let Some(profile) = gemma3 {
        let mut norms = Vec::new();
        norms
            .try_reserve_exact(layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        let mut extra = tensors.drain(config.layers * 9 + 3..);
        let vector = |value| match value {
            DecoderWeight::F32(t) => t,
            _ => unreachable!("preflight requires F32 norms"),
        };
        for _ in 0..layers {
            norms.push(Gemma3LayerNorms {
                query: vector(extra.next().unwrap()),
                key: vector(extra.next().unwrap()),
                post_attention: vector(extra.next().unwrap()),
                post_feedforward: vector(extra.next().unwrap()),
            });
        }
        drop(extra);
        DecoderWeights::from_gemma3(config, tensors, profile, norms, options.max_weight_bytes)?
    } else if architecture == DenseArchitecture::Qwen2 {
        let mut biases = Vec::new();
        biases
            .try_reserve_exact(layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        let mut extra = tensors.drain(config.layers * 9 + 3..);
        let vector = |value| match value {
            DecoderWeight::F32(t) => t,
            _ => unreachable!("preflight requires F32 vectors"),
        };
        for _ in 0..layers {
            biases.push([
                vector(extra.next().unwrap()),
                vector(extra.next().unwrap()),
                vector(extra.next().unwrap()),
            ]);
        }
        let output_bias = if has_output_bias {
            Some(vector(extra.next().unwrap()))
        } else {
            None
        };
        drop(extra);
        DecoderWeights::from_mixed_with_biases(
            config,
            tensors,
            biases,
            output_bias,
            options.max_weight_bytes,
        )?
    } else {
        DecoderWeights::from_mixed(config, tensors, options.max_weight_bytes)?
    };
    let token_pieces = match info.metadata.remove("tokenizer.ggml.tokens").unwrap() {
        MetadataValue::Array { values, .. } => values
            .into_iter()
            .map(|v| match v {
                MetadataValue::String(s) => s,
                _ => unreachable!(),
            })
            .collect(),
        _ => unreachable!(),
    };
    let weights = if let Some(window) = sliding_window {
        weights.with_sliding_window(window)?
    } else {
        weights
    };
    Ok(LoadedLlama {
        weights,
        token_pieces,
        bos_token,
        eos_token,
    })
}
fn read_weight<R: Read + Seek>(
    reader: &mut R,
    tensor: &TensorInfo,
    m: &Mapping,
    budget: u64,
) -> Result<OwnedTensor<f32>> {
    let mut out = OwnedTensor::filled(TensorShape::new(&m.shape)?, 0f32, budget)?;
    reader.seek(SeekFrom::Start(tensor.file_offset))?;
    let mut buffer = [0u8; 4096];
    let elements = out.as_slice().len();
    let mut start = 0;
    while start < elements {
        let count = (elements - start).min(buffer.len() / 4);
        reader.read_exact(&mut buffer[..count * 4])?;
        for j in 0..count {
            let value = f32::from_le_bytes(buffer[j * 4..j * 4 + 4].try_into().unwrap());
            if !value.is_finite() {
                return Err(LlamaLoadError::Tensor(m.name.clone()));
            }
            let index = start + j;
            let target = if m.transpose {
                (index % m.shape[0]) * m.shape[1] + index / m.shape[0]
            } else {
                index
            };
            out.as_mut_slice()[target] = value;
        }
        start += count;
    }
    Ok(out)
}
