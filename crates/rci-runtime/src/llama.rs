//! Strict, bounded GGUF adapter for conventional dense Llama decoders.
//! This adapter consumes already converted GGUF Q/K ordering (adjacent RoPE
//! pairs), not original Hugging Face or Meta tensor files. Token IDs only.
use crate::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderError, DecoderWeight, DecoderWeights},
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
            Self::Gguf(e) => write!(f, "Llama GGUF directory: {e}"),
            Self::Io(e) => write!(f, "Llama weight input: {e}"),
            Self::Metadata(key) => write!(f, "missing or invalid Llama metadata: {key}"),
            Self::Unsupported(feature) => write!(f, "unsupported Llama GGUF feature: {feature}"),
            Self::Tensor(name) => write!(
                f,
                "missing, unexpected, nonfinite or misshaped Llama tensor: {name}"
            ),
            Self::BudgetExceeded => write!(f, "Llama retained weight payload budget exceeded"),
            Self::Storage(e) => write!(f, "Llama weight storage: {e}"),
            Self::Decoder(e) => write!(f, "Llama decoder configuration: {e}"),
            Self::Quant(e) => write!(f, "Llama compressed weight: {e}"),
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
    /// None uses the trained context. A smaller positive context bounds caches;
    /// extension beyond trained context is unsupported.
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
    load(reader, options, false)
}
/// Load FP32 normalization weights and FP32/Q4_0/Q8_0/BF16 matrices. Retained
/// matrices retain their GGUF output-major blocks; no FP32 matrix expansion.
/// Tied output weights are copied in their retained format and budgeted twice.
/// Other tensor types, including F16, remain explicitly unsupported.
pub fn load_llama<R: Read + Seek>(
    reader: &mut R,
    options: &LlamaLoadOptions,
) -> Result<LoadedLlama> {
    load(reader, options, true)
}
fn load<R: Read + Seek>(
    reader: &mut R,
    options: &LlamaLoadOptions,
    compressed: bool,
) -> Result<LoadedLlama> {
    let mut info = GgufInfo::read(reader, &options.parse_limits)?;
    if !matches!(info.metadata.get("general.architecture"), Some(MetadataValue::String(s)) if s == "llama")
    {
        return Err(LlamaLoadError::Unsupported(
            "general.architecture (expected llama)".into(),
        ));
    }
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
        if let Some(suffix) = key.strip_prefix("llama.") {
            if !ALLOWED.contains(&suffix) {
                return Err(LlamaLoadError::Unsupported(key.clone()));
            }
        }
    }
    if let Some(value) = info.metadata.get("llama.tensor_data_layout") {
        if !matches!(value, MetadataValue::String(s) if s == "reference") {
            return Err(LlamaLoadError::Unsupported(
                "llama.tensor_data_layout".into(),
            ));
        }
    }
    if let Some(value) = info.metadata.get("llama.rope.scaling.type") {
        if !matches!(value, MetadataValue::String(s) if s == "none") {
            return Err(LlamaLoadError::Unsupported(
                "llama.rope.scaling.type (only none)".into(),
            ));
        }
    }
    for key in ["llama.rope.scaling.factor", "llama.rope.scale_linear"] {
        if float(&info, key, Some(1.))? != 1. {
            return Err(LlamaLoadError::Unsupported(key.into()));
        }
    }
    let width = integer(&info, "llama.embedding_length")?;
    let heads = integer(&info, "llama.attention.head_count")?;
    let kv_heads = if info.metadata.contains_key("llama.attention.head_count_kv") {
        integer(&info, "llama.attention.head_count_kv")?
    } else {
        heads
    };
    let layers = integer(&info, "llama.block_count")?;
    let hidden = integer(&info, "llama.feed_forward_length")?;
    if width % heads != 0 || heads % kv_heads != 0 || layers > 4096 {
        return Err(LlamaLoadError::Metadata(
            "head divisibility or block count".into(),
        ));
    }
    let d = width / heads;
    let rotary = integer(&info, "llama.rope.dimension_count")?;
    if rotary != d {
        return Err(LlamaLoadError::Unsupported("partial rotary head".into()));
    }
    for key in ["llama.attention.key_length", "llama.attention.value_length"] {
        if info.metadata.contains_key(key) && integer(&info, key)? != d {
            return Err(LlamaLoadError::Unsupported(key.into()));
        }
    }
    let trained = u32::try_from(integer(&info, "llama.context_length")?)
        .map_err(|_| LlamaLoadError::Metadata("llama.context_length".into()))?;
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
        || (info.metadata.contains_key("llama.vocab_size")
            && integer(&info, "llama.vocab_size")? != tokens)
    {
        return Err(LlamaLoadError::Metadata("llama.vocab_size".into()));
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
        epsilon: float(&info, "llama.attention.layer_norm_rms_epsilon", None)?,
        rope: RopeConfig::new(
            rotary,
            float(&info, "llama.rope.freq_base", Some(10000.))?,
            1.,
            context,
            RopeLayout::Interleaved,
        )
        .map_err(|e| LlamaLoadError::Decoder(DecoderError::Kernel(e)))?,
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
            ("attn_q", vec![width, width], true),
            ("attn_k", vec![width, kv], true),
            ("attn_v", vec![width, kv], true),
            ("attn_output", vec![width, width], true),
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
                    TensorType::Q4_0 | TensorType::Q8_0 | TensorType::BF16
                ))
        {
            return Err(LlamaLoadError::Unsupported(format!(
                "{}: {:?}; expected F32, or Q4_0/Q8_0/BF16 for matrices in load_llama",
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
    let weights = DecoderWeights::from_mixed(config, tensors, options.max_weight_bytes)?;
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
