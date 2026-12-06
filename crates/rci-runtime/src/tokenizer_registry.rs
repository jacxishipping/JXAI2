//! Strict tokenizer-profile selection from GGUF metadata.
//!
//! The profile is chosen only from `tokenizer.ggml.model` and
//! `tokenizer.ggml.pre`, never from a file name, architecture or catalogue ID.
//! Byte-level BPE requires `model=gpt2`; the `pre` value selects the pretokenizer
//! rules: `qwen2` ([`TokenizerFamily::Qwen2`]) or `llama-bpe`
//! ([`TokenizerFamily::Llama3`], the GPT-style Llama 3 split regex). Every other
//! value, a missing key or a non-string value is rejected; there is no default,
//! guess or fallback.
use crate::qwen2_tokenizer::{
    self, LoadedByteBpe, QwenTokenizerLoadError, QwenTokenizerLoadOptions,
};
use rci_gguf::{GgufError, GgufInfo, MetadataValue as M};
use rci_tokenizer::Pretokenizer;
use std::collections::BTreeMap;
use std::io::{Read, Seek};

/// A byte-BPE profile selected by exact GGUF metadata values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerFamily {
    /// `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=qwen2`.
    Qwen2,
    /// `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=llama-bpe`.
    Llama3,
}
impl TokenizerFamily {
    /// Exact `tokenizer.ggml.model` value this profile requires.
    pub fn model(self) -> &'static str {
        "gpt2"
    }
    /// Exact `tokenizer.ggml.pre` value this profile requires.
    pub fn pre(self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2",
            Self::Llama3 => "llama-bpe",
        }
    }
    /// Pretokenizer split rules this profile applies before merges.
    pub fn pretokenizer(self) -> Pretokenizer {
        match self {
            Self::Qwen2 => Pretokenizer::Qwen2,
            Self::Llama3 => Pretokenizer::Llama3,
        }
    }
}

/// Typed selection failure. Every variant names the metadata it rejected.
#[derive(Debug)]
pub enum TokenizerRegistryError {
    /// A required metadata key is absent.
    Missing(&'static str),
    /// A required metadata key is present but not a string.
    NotAString(&'static str),
    /// `tokenizer.ggml.model` is not a supported byte-BPE model.
    UnsupportedModel(String),
    /// `tokenizer.ggml.pre` does not select a supported pretokenizer profile.
    UnsupportedPre(String),
    /// The selected profile failed metadata or vocabulary validation.
    Load(QwenTokenizerLoadError),
}
impl std::fmt::Display for TokenizerRegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(key) => write!(f, "tokenizer metadata is missing {key}"),
            Self::NotAString(key) => write!(f, "tokenizer metadata {key} must be a string"),
            Self::UnsupportedModel(model) => {
                write!(f, "unsupported tokenizer.ggml.model {model:?}")
            }
            Self::UnsupportedPre(pre) => {
                write!(f, "unsupported tokenizer.ggml.pre {pre:?}")
            }
            Self::Load(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for TokenizerRegistryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Load(e) => Some(e),
            _ => None,
        }
    }
}
impl From<QwenTokenizerLoadError> for TokenizerRegistryError {
    fn from(e: QwenTokenizerLoadError) -> Self {
        Self::Load(e)
    }
}
impl From<GgufError> for TokenizerRegistryError {
    fn from(e: GgufError) -> Self {
        Self::Load(e.into())
    }
}

fn string<'a>(
    metadata: &'a BTreeMap<String, M>,
    key: &'static str,
) -> Result<&'a str, TokenizerRegistryError> {
    match metadata.get(key) {
        None => Err(TokenizerRegistryError::Missing(key)),
        Some(M::String(s)) => Ok(s),
        Some(_) => Err(TokenizerRegistryError::NotAString(key)),
    }
}

/// Selects the byte-BPE profile from an already parsed metadata directory.
/// Requires exact `model=gpt2` and one of the documented `pre` values.
pub fn select_family(
    metadata: &BTreeMap<String, M>,
) -> Result<TokenizerFamily, TokenizerRegistryError> {
    let model = string(metadata, "tokenizer.ggml.model")?;
    if model != TokenizerFamily::Qwen2.model() {
        return Err(TokenizerRegistryError::UnsupportedModel(model.to_owned()));
    }
    match string(metadata, "tokenizer.ggml.pre")? {
        "qwen2" => Ok(TokenizerFamily::Qwen2),
        "llama-bpe" => Ok(TokenizerFamily::Llama3),
        other => Err(TokenizerRegistryError::UnsupportedPre(other.to_owned())),
    }
}

/// Reads a GGUF directory, selects the profile from its metadata and builds the
/// tokenizer. Tensor payloads are never read; all vocabulary budgets and
/// unsupported tokenizer keys are rejected exactly as in the fixed-profile
/// loaders.
pub fn load_tokenizer<R: Read + Seek>(
    reader: &mut R,
    options: &QwenTokenizerLoadOptions,
) -> Result<LoadedByteBpe, TokenizerRegistryError> {
    let metadata = GgufInfo::read(reader, &options.parse_limits)?.metadata;
    let family = select_family(&metadata)?;
    qwen2_tokenizer::build_byte_bpe(metadata, family, options.tokenizer_limits).map_err(Into::into)
}
