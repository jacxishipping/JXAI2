//! Bounded GGUF metadata adapter for original Llama SentencePiece BPE.
//! Reads the directory only, without reading model tensor payloads. The caller
//! must keep the file immutable when loading weights separately from its vocab.
use rci_gguf::{GgufError, GgufInfo, MetadataValue, ParseLimits};
use rci_tokenizer::{
    EncodeOptions, SentencePieceBpe, SpecialTokens, SpmLimits, SpmToken, SpmTokenKind, TokenId,
    TokenizerError,
};
use std::collections::BTreeMap;
use std::io::{Read, Seek};

#[derive(Debug)]
pub enum SpmLoadError {
    Gguf(GgufError),
    Metadata(String),
    Unsupported(String),
    Tokenizer(TokenizerError),
}
impl std::fmt::Display for SpmLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "tokenizer GGUF: {e}"),
            Self::Metadata(key) => write!(f, "missing or invalid tokenizer metadata: {key}"),
            Self::Unsupported(feature) => write!(f, "unsupported tokenizer feature: {feature}"),
            Self::Tokenizer(e) => write!(f, "tokenizer vocabulary: {e}"),
        }
    }
}
impl std::error::Error for SpmLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf(e) => Some(e),
            Self::Tokenizer(e) => Some(e),
            _ => None,
        }
    }
}
impl From<GgufError> for SpmLoadError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}
impl From<TokenizerError> for SpmLoadError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}
#[derive(Debug, Default)]
pub struct SpmLoadOptions {
    pub parse_limits: ParseLimits,
    pub tokenizer_limits: SpmLimits,
}
#[derive(Debug)]
pub struct LoadedSpmTokenizer {
    pub tokenizer: SentencePieceBpe,
    pub add_bos: bool,
    pub add_eos: bool,
}
impl LoadedSpmTokenizer {
    /// Explicitly apply the GGUF model's special-insertion defaults. The generic
    /// EncodeOptions default itself continues to insert neither BOS nor EOS.
    pub fn encode_options(&self, max_tokens: usize) -> EncodeOptions {
        EncodeOptions {
            add_bos: self.add_bos,
            add_eos: self.add_eos,
            max_tokens,
        }
    }
}
fn bad(key: &str) -> SpmLoadError {
    SpmLoadError::Metadata(key.to_owned())
}
fn boolean(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
    default: bool,
) -> Result<bool, SpmLoadError> {
    match metadata.get(key) {
        None => Ok(default),
        Some(MetadataValue::Bool(v)) => Ok(*v),
        _ => Err(bad(key)),
    }
}
fn special(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
    default: u32,
) -> Result<Option<TokenId>, SpmLoadError> {
    match metadata.get(key) {
        None => Ok(Some(TokenId(default))),
        Some(MetadataValue::U32(v)) => Ok(Some(TokenId(*v))),
        _ => Err(bad(key)),
    }
}
fn array(
    metadata: &mut BTreeMap<String, MetadataValue>,
    key: &str,
    element: u32,
) -> Result<Vec<MetadataValue>, SpmLoadError> {
    match metadata.remove(key) {
        Some(MetadataValue::Array {
            element_type,
            values,
        }) if element_type == element => Ok(values),
        _ => Err(bad(key)),
    }
}
/// Loads tokenizer.ggml.model="llama" with finite float scores, explicit token
/// types, complete byte fallback, and original whitespace/merge behavior.
/// User-defined/unused tokens and alternate normalization/pretokenization fail
/// closed. No chat-template application or parsing of special strings is added.
pub fn load_llama_spm<R: Read + Seek>(
    reader: &mut R,
    options: &SpmLoadOptions,
) -> Result<LoadedSpmTokenizer, SpmLoadError> {
    let mut metadata = GgufInfo::read(reader, &options.parse_limits)?.metadata;
    if !matches!(metadata.get("tokenizer.ggml.model"), Some(MetadataValue::String(s)) if s == "llama")
    {
        return Err(SpmLoadError::Unsupported(
            "expected tokenizer.ggml.model=llama".into(),
        ));
    }
    for key in metadata.keys().filter(|k| k.starts_with("tokenizer.")) {
        if !matches!(
            key.as_str(),
            "tokenizer.ggml.model"
                | "tokenizer.ggml.tokens"
                | "tokenizer.ggml.scores"
                | "tokenizer.ggml.token_type"
                | "tokenizer.ggml.bos_token_id"
                | "tokenizer.ggml.eos_token_id"
                | "tokenizer.ggml.unknown_token_id"
                | "tokenizer.ggml.padding_token_id"
                | "tokenizer.ggml.seperator_token_id"
                | "tokenizer.ggml.separator_token_id"
                | "tokenizer.ggml.add_bos_token"
                | "tokenizer.ggml.add_eos_token"
                | "tokenizer.ggml.add_space_prefix"
                | "tokenizer.ggml.remove_extra_whitespaces"
                | "tokenizer.ggml.clean_spaces"
                | "tokenizer.ggml.pre"
        ) {
            return Err(SpmLoadError::Unsupported(key.clone()));
        }
    }
    for key in [
        "tokenizer.ggml.remove_extra_whitespaces",
        "tokenizer.ggml.clean_spaces",
    ] {
        if boolean(&metadata, key, false)? {
            return Err(SpmLoadError::Unsupported(key.into()));
        }
    }
    if let Some(value) = metadata.get("tokenizer.ggml.pre") {
        if !matches!(value, MetadataValue::String(s) if s == "default") {
            return Err(SpmLoadError::Unsupported("tokenizer.ggml.pre".into()));
        }
    }
    let add_bos = boolean(&metadata, "tokenizer.ggml.add_bos_token", true)?;
    let add_eos = boolean(&metadata, "tokenizer.ggml.add_eos_token", false)?;
    let prefix = boolean(&metadata, "tokenizer.ggml.add_space_prefix", true)?;
    let specials = SpecialTokens {
        bos: special(&metadata, "tokenizer.ggml.bos_token_id", 1)?,
        eos: special(&metadata, "tokenizer.ggml.eos_token_id", 2)?,
        unknown: special(&metadata, "tokenizer.ggml.unknown_token_id", 0)?,
    };
    let pieces = array(&mut metadata, "tokenizer.ggml.tokens", 8)?;
    if pieces.len() > options.tokenizer_limits.max_vocabulary {
        return Err(TokenizerError::ResourceLimit {
            resource: "vocabulary entries",
            required: pieces.len(),
            limit: options.tokenizer_limits.max_vocabulary,
        }
        .into());
    }
    for key in [
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.seperator_token_id",
        "tokenizer.ggml.separator_token_id",
    ] {
        match metadata.get(key) {
            None | Some(MetadataValue::U32(u32::MAX)) => (),
            Some(MetadataValue::U32(id)) if (*id as usize) < pieces.len() => (),
            _ => return Err(bad(key)),
        }
    }
    let scores = array(&mut metadata, "tokenizer.ggml.scores", 6)?;
    let kinds = array(&mut metadata, "tokenizer.ggml.token_type", 5)?;
    if pieces.len() != scores.len() || pieces.len() != kinds.len() {
        return Err(bad("tokenizer arrays must have identical lengths"));
    }
    // Bound retained piece/vector storage before allocating the typed token
    // vector. Parser metadata has its own separate ParseLimits budget.
    let record_bytes = std::mem::size_of::<SpmToken>() + std::mem::size_of::<usize>();
    let mut expected = pieces
        .len()
        .checked_mul(record_bytes)
        .ok_or(TokenizerError::ArithmeticOverflow)?;
    for piece in &pieces {
        let MetadataValue::String(piece) = piece else {
            return Err(bad("tokenizer.ggml.tokens"));
        };
        if piece.len() > options.tokenizer_limits.max_piece_bytes {
            return Err(TokenizerError::ResourceLimit {
                resource: "piece bytes",
                required: piece.len(),
                limit: options.tokenizer_limits.max_piece_bytes,
            }
            .into());
        }
        expected = expected
            .checked_add(piece.capacity())
            .ok_or(TokenizerError::ArithmeticOverflow)?;
    }
    if expected > options.tokenizer_limits.max_vocabulary_bytes {
        return Err(TokenizerError::ResourceLimit {
            resource: "retained vocabulary bytes",
            required: expected,
            limit: options.tokenizer_limits.max_vocabulary_bytes,
        }
        .into());
    }
    let mut tokens = Vec::new();
    tokens
        .try_reserve_exact(pieces.len())
        .map_err(|_| TokenizerError::AllocationFailed)?;
    for ((piece, score), kind) in pieces.into_iter().zip(scores).zip(kinds) {
        let MetadataValue::String(piece) = piece else {
            return Err(bad("tokenizer.ggml.tokens"));
        };
        let MetadataValue::F32Bits(score) = score else {
            return Err(bad("tokenizer.ggml.scores"));
        };
        let kind = match kind {
            MetadataValue::I32(1) => SpmTokenKind::Normal,
            MetadataValue::I32(2) => SpmTokenKind::Unknown,
            MetadataValue::I32(3) => SpmTokenKind::Control,
            MetadataValue::I32(6) => SpmTokenKind::Byte,
            _ => {
                return Err(SpmLoadError::Unsupported(
                    "token type: expected normal/unknown/control/byte".into(),
                ));
            }
        };
        tokens.push(SpmToken {
            piece,
            score: f32::from_bits(score),
            kind,
        });
    }
    let tokenizer = SentencePieceBpe::new(tokens, specials, prefix, options.tokenizer_limits)?;
    if add_bos && specials.bos.is_none() {
        return Err(bad("BOS insertion requested without a BOS ID"));
    }
    if add_eos && specials.eos.is_none() {
        return Err(bad("EOS insertion requested without an EOS ID"));
    }
    Ok(LoadedSpmTokenizer {
        tokenizer,
        add_bos,
        add_eos,
    })
}
