//! Bounded greedy generation over explicit incremental FP32 decoder state.
use crate::decoder::{DecoderError, IncrementalDecoder};
use rci_tensor::OwnedTensor;

#[derive(Debug)]
pub enum GenerationError {
    InvalidLogits,
    InvalidStopToken(u32),
    Decoder(DecoderError),
}
impl std::fmt::Display for GenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLogits => write!(
                f,
                "greedy selection requires nonempty finite logits with u32 token indices"
            ),
            Self::InvalidStopToken(id) => {
                write!(f, "stop token {id} is outside decoder vocabulary")
            }
            Self::Decoder(e) => write!(f, "generation decoder: {e}"),
        }
    }
}
impl std::error::Error for GenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decoder(e) => Some(e),
            _ => None,
        }
    }
}
impl From<DecoderError> for GenerationError {
    fn from(e: DecoderError) -> Self {
        Self::Decoder(e)
    }
}
/// Highest finite logit wins. Equal scores (including signed zero) choose the
/// lowest token ID. Validate the entire row before returning a selection.
pub fn greedy_token(logits: &[f32]) -> Result<u32, GenerationError> {
    if logits.is_empty()
        || u32::try_from(logits.len() - 1).is_err()
        || logits.iter().any(|x| !x.is_finite())
    {
        return Err(GenerationError::InvalidLogits);
    }
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    u32::try_from(best).map_err(|_| GenerationError::InvalidLogits)
}
#[derive(Debug, Clone, Copy)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub stop_token: Option<u32>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    TokenLimit,
    StopToken,
    ContextFull,
}

/// Borrows a single sequence exclusively. Prefills a nonempty prompt, then
/// commits each selected token before returning it, including a stop token.
/// Dropping the generator leaves successfully committed decoder state intact.
/// A failed next_token() preserves selection and counts, allowing retry.
pub struct GreedyGenerator<'a> {
    decoder: &'a mut IncrementalDecoder,
    config: GenerationConfig,
    logits: OwnedTensor<f32>,
    generated: usize,
    stopped: Option<StopReason>,
}
impl<'a> GreedyGenerator<'a> {
    /// Append prompt to existing state; this does not implicitly reset it.
    /// Invalid stop IDs are rejected before prefill mutates decoder state.
    pub fn new(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
    ) -> Result<Self, GenerationError> {
        if let Some(id) = config.stop_token {
            if usize::try_from(id).map_or(true, |id| id >= decoder.config().vocabulary) {
                return Err(GenerationError::InvalidStopToken(id));
            }
        }
        let logits = decoder.step(prompt)?.logits;
        let mut generator = Self {
            decoder,
            config,
            logits,
            generated: 0,
            stopped: None,
        };
        generator.check_limits();
        Ok(generator)
    }
    fn check_limits(&mut self) {
        if self.generated == self.config.max_new_tokens {
            self.stopped = Some(StopReason::TokenLimit);
        } else if self.decoder.len() == self.decoder.config().context as usize {
            self.stopped = Some(StopReason::ContextFull);
        }
    }
    pub fn next_token(&mut self) -> Result<Option<u32>, GenerationError> {
        if self.stopped.is_some() {
            return Ok(None);
        }
        let vocabulary = self.decoder.config().vocabulary;
        let row = &self.logits.as_slice()[self.logits.as_slice().len() - vocabulary..];
        let token = greedy_token(row)?;
        let next = self.decoder.step(&[token])?;
        self.logits = next.logits;
        self.generated += 1;
        if self.config.stop_token == Some(token) {
            self.stopped = Some(StopReason::StopToken);
        } else {
            self.check_limits();
        }
        Ok(Some(token))
    }
    pub fn generated_tokens(&self) -> usize {
        self.generated
    }
    pub fn cached_tokens(&self) -> usize {
        self.decoder.len()
    }
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stopped
    }
}
