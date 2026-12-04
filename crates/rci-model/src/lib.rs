//! Validated abstract decoder metadata. This is not a model loader or an
//! architecture compatibility claim; no weights or executable model are owned.

#![deny(unsafe_code)]

use rci_tokenizer::{TokenId, TokenizerError, Vocabulary};
pub mod compatibility;
pub use compatibility::{ArchitectureId, ArchitectureRegistry};

/// Untrusted caller configuration; validate through ModelMetadata::new.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderDimensions {
    /// Declared/configured context ceiling, not proof of actual training length.
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub attention_heads: usize,
    pub kv_heads: usize,
}
#[derive(Debug, Clone)]
pub struct ModelMetadata {
    architecture: String,
    dimensions: DecoderDimensions,
    vocabulary: Vocabulary,
    head_dimension: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    InvalidArchitecture,
    InvalidDimensions(&'static str),
    ArithmeticOverflow,
    Tokenizer(TokenizerError),
    UnsupportedArchitecture,
}
impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArchitecture => write!(
                f,
                "architecture identifier must contain 1..=64 lowercase ASCII letters, digits or underscores"
            ),
            Self::InvalidDimensions(reason) => write!(f, "invalid decoder dimensions: {reason}"),
            Self::ArithmeticOverflow => write!(f, "decoder derived dimension overflow"),
            Self::Tokenizer(e) => write!(f, "model tokens: {e}"),
            Self::UnsupportedArchitecture => {
                write!(f, "no registered executable adapter for this architecture")
            }
        }
    }
}
impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Tokenizer(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
impl ModelMetadata {
    /// Validates a conventional decoder dimension contract, not architecture
    /// compatibility. Architectures with different head layouts need adapters.
    pub fn new(
        architecture: &str,
        dimensions: DecoderDimensions,
        vocabulary: Vocabulary,
    ) -> Result<Self, ModelError> {
        if dimensions.attention_heads == 0 {
            return Err(ModelError::InvalidDimensions("dimensions must be positive"));
        }
        if dimensions.embedding_length % dimensions.attention_heads != 0 {
            return Err(ModelError::InvalidDimensions(
                "embedding length must be divisible by attention heads",
            ));
        }
        Self::new_with_head_dimension(
            architecture,
            dimensions,
            dimensions.embedding_length / dimensions.attention_heads,
            vocabulary,
        )
    }
    /// Explicit independent attention width, e.g. Gemma 3's 640 embedding and
    /// four 256-wide heads. This remains metadata, not a validated checkpoint.
    pub fn new_with_head_dimension(
        architecture: &str,
        dimensions: DecoderDimensions,
        head_dimension: usize,
        vocabulary: Vocabulary,
    ) -> Result<Self, ModelError> {
        if architecture.is_empty()
            || architecture.len() > 64
            || !architecture
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(ModelError::InvalidArchitecture);
        }
        let d = dimensions;
        if [
            d.context_length,
            d.embedding_length,
            d.feed_forward_length,
            d.block_count,
            d.attention_heads,
            d.kv_heads,
            head_dimension,
        ]
        .contains(&0)
        {
            return Err(ModelError::InvalidDimensions("dimensions must be positive"));
        }
        if d.kv_heads > d.attention_heads || d.attention_heads % d.kv_heads != 0 {
            return Err(ModelError::InvalidDimensions(
                "KV heads must divide attention heads",
            ));
        }
        let query = d
            .attention_heads
            .checked_mul(head_dimension)
            .ok_or(ModelError::ArithmeticOverflow)?;
        d.kv_heads
            .checked_mul(head_dimension)
            .ok_or(ModelError::ArithmeticOverflow)?;
        // Check basic embedding/projection and per-layer KV element counts.
        // These are representability checks, not a complete memory estimate.
        for (a, b) in [
            (d.embedding_length, vocabulary.size() as usize),
            (d.embedding_length, d.feed_forward_length),
            (d.embedding_length, query),
            (d.context_length, d.kv_heads),
        ] {
            a.checked_mul(b).ok_or(ModelError::ArithmeticOverflow)?;
        }
        d.context_length
            .checked_mul(d.kv_heads)
            .and_then(|n| n.checked_mul(head_dimension))
            .and_then(|n| n.checked_mul(2))
            .ok_or(ModelError::ArithmeticOverflow)?;
        Ok(Self {
            architecture: architecture.into(),
            dimensions,
            vocabulary,
            head_dimension,
        })
    }
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
    pub fn dimensions(&self) -> DecoderDimensions {
        self.dimensions
    }
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    pub fn head_dimension(&self) -> usize {
        self.head_dimension
    }
    pub fn query_embedding_length(&self) -> usize {
        self.head_dimension * self.dimensions.attention_heads
    }
    pub fn kv_embedding_length(&self) -> usize {
        self.head_dimension() * self.dimensions.kv_heads
    }
    /// Input IDs must fit both the vocabulary and this model's context. Empty
    /// sequences are valid at this boundary; execution may impose further rules.
    pub fn validate_tokens(&self, tokens: &[TokenId]) -> Result<(), ModelError> {
        self.vocabulary
            .validate(tokens, self.dimensions.context_length)
            .map_err(ModelError::Tokenizer)
    }
}
