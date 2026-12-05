//! Bounded greedy generation over explicit incremental FP32 decoder state.
use crate::cancellation::CancellationToken;
use crate::decoder::{DecoderError, IncrementalDecoder};
use crate::prefill::PrefillError;
use crate::sampling::{Sampler, SamplerConfig, SamplingError};
use crate::stop::StopIds;
use rci_tensor::OwnedTensor;

#[derive(Debug)]
pub enum GenerationError {
    InvalidLogits,
    InvalidStopToken(u32),
    Decoder(DecoderError),
    Prefill(PrefillError),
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
            Self::Prefill(e) => write!(f, "generation {e}"),
        }
    }
}
impl std::error::Error for GenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decoder(e) => Some(e),
            Self::Prefill(e) => Some(e),
            _ => None,
        }
    }
}
impl From<DecoderError> for GenerationError {
    fn from(e: DecoderError) -> Self {
        Self::Decoder(e)
    }
}
impl From<PrefillError> for GenerationError {
    fn from(e: PrefillError) -> Self {
        Self::Prefill(e)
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
    /// The single `GenerationConfig::stop_token` was generated and committed.
    StopToken,
    ContextFull,
    /// One of the IDs attached with `with_stop_ids` was generated and
    /// committed; the payload is the configured ID that matched.
    StopId(u32),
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
    stops: StopIds,
}
impl<'a> GreedyGenerator<'a> {
    /// Append prompt to existing state; this does not implicitly reset it.
    /// Invalid stop IDs are rejected before prefill mutates decoder state.
    pub fn new(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
    ) -> Result<Self, GenerationError> {
        Self::validate_stop(decoder, config)?;
        let logits = decoder.step(prompt)?.logits;
        Ok(Self::from_logits(decoder, config, logits))
    }
    /// Chunked prompt append. Input errors preserve state; execution failures
    /// may commit earlier chunks, reported by GenerationError::Prefill.
    pub fn new_chunked(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        chunk_tokens: usize,
    ) -> Result<Self, GenerationError> {
        Self::validate_stop(decoder, config)?;
        let logits = decoder.prefill_chunked(prompt, chunk_tokens)?.last.logits;
        Ok(Self::from_logits(decoder, config, logits))
    }
    /// Cancellable prompt setup, preserving the decoder on cancelled execution.
    pub fn new_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        cancellation: &CancellationToken,
    ) -> Result<Self, GenerationError> {
        Self::validate_stop(decoder, config)?;
        let logits = decoder.step_cancellable(prompt, cancellation)?.logits;
        Ok(Self::from_logits(decoder, config, logits))
    }
    /// Cancellable chunked setup; errors expose committed prompt progress.
    pub fn new_chunked_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        chunk_tokens: usize,
        cancellation: &CancellationToken,
    ) -> Result<Self, GenerationError> {
        Self::validate_stop(decoder, config)?;
        let logits = decoder
            .prefill_chunked_cancellable(prompt, chunk_tokens, cancellation)?
            .last
            .logits;
        Ok(Self::from_logits(decoder, config, logits))
    }
    fn validate_stop(
        decoder: &IncrementalDecoder,
        config: GenerationConfig,
    ) -> Result<(), GenerationError> {
        if let Some(id) = config.stop_token {
            if usize::try_from(id).map_or(true, |id| id >= decoder.config().vocabulary) {
                return Err(GenerationError::InvalidStopToken(id));
            }
        }
        Ok(())
    }
    fn from_logits(
        decoder: &'a mut IncrementalDecoder,
        config: GenerationConfig,
        logits: OwnedTensor<f32>,
    ) -> Self {
        let mut generator = Self {
            decoder,
            config,
            logits,
            generated: 0,
            stopped: None,
            stops: StopIds::default(),
        };
        generator.check_limits();
        generator
    }
    /// Attach validated extra end-of-generation token IDs. Composes with every
    /// constructor; `GenerationConfig::stop_token` is still checked first.
    pub fn with_stop_ids(mut self, stops: StopIds) -> Self {
        self.stops = stops;
        self
    }
    fn check_limits(&mut self) {
        if self.generated == self.config.max_new_tokens {
            self.stopped = Some(StopReason::TokenLimit);
        } else if self.decoder.len() == self.decoder.config().context as usize {
            self.stopped = Some(StopReason::ContextFull);
        }
    }
    pub fn next_token(&mut self) -> Result<Option<u32>, GenerationError> {
        self.next_controlled(None)
    }
    /// A cancelled token step preserves pending logits, generated count and
    /// committed cache. Retry with a fresh token (or next_token) to resume.
    pub fn next_token_cancellable(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<u32>, GenerationError> {
        self.next_controlled(Some(cancellation))
    }
    fn next_controlled(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<u32>, GenerationError> {
        if self.stopped.is_some() {
            return Ok(None);
        }
        let vocabulary = self.decoder.config().vocabulary;
        let row = &self.logits.as_slice()[self.logits.as_slice().len() - vocabulary..];
        let token = greedy_token(row)?;
        let next = match cancellation {
            Some(cancellation) => self.decoder.step_cancellable(&[token], cancellation)?,
            None => self.decoder.step(&[token])?,
        };
        self.logits = next.logits;
        self.generated += 1;
        if self.config.stop_token == Some(token) {
            self.stopped = Some(StopReason::StopToken);
        } else if let Some(id) = self.stops.matched(token) {
            self.stopped = Some(StopReason::StopId(id));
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

/// Failures of a [`SamplingGenerator`]. Kept separate from [`GenerationError`]
/// so the greedy API remains exhaustively matchable without a new variant.
#[derive(Debug)]
pub enum SamplingGenerationError {
    InvalidStopToken(u32),
    Sampling(SamplingError),
    Decoder(DecoderError),
    Prefill(PrefillError),
}
impl std::fmt::Display for SamplingGenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStopToken(id) => {
                write!(f, "stop token {id} is outside decoder vocabulary")
            }
            Self::Sampling(e) => write!(f, "generation sampling: {e}"),
            Self::Decoder(e) => write!(f, "generation decoder: {e}"),
            Self::Prefill(e) => write!(f, "generation {e}"),
        }
    }
}
impl std::error::Error for SamplingGenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sampling(e) => Some(e),
            Self::Decoder(e) => Some(e),
            Self::Prefill(e) => Some(e),
            Self::InvalidStopToken(_) => None,
        }
    }
}
impl From<SamplingError> for SamplingGenerationError {
    fn from(e: SamplingError) -> Self {
        Self::Sampling(e)
    }
}
impl From<DecoderError> for SamplingGenerationError {
    fn from(e: DecoderError) -> Self {
        Self::Decoder(e)
    }
}
impl From<PrefillError> for SamplingGenerationError {
    fn from(e: PrefillError) -> Self {
        Self::Prefill(e)
    }
}

/// Seeded sampling counterpart of [`GreedyGenerator`]. Lifecycle, stop-token
/// commits, context limits and cancellation semantics are identical; only token
/// selection differs. Prompt tokens are recorded in the sampler's penalty
/// history, and a failed or cancelled step leaves both the decoder and the
/// sampler unchanged so the call can be retried.
pub struct SamplingGenerator<'a> {
    decoder: &'a mut IncrementalDecoder,
    config: GenerationConfig,
    sampler: Sampler,
    logits: OwnedTensor<f32>,
    generated: usize,
    stopped: Option<StopReason>,
    stops: StopIds,
}
impl<'a> SamplingGenerator<'a> {
    pub fn new(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: SamplerConfig,
    ) -> Result<Self, SamplingGenerationError> {
        validate_stop(decoder, config)?;
        let sampler = Sampler::new(sampler)?;
        let logits = decoder.step(prompt)?.logits;
        Ok(Self::from_logits(decoder, config, sampler, prompt, logits))
    }
    /// Chunked prompt append; input errors preserve state and execution
    /// failures expose committed prompt progress through `Prefill`.
    pub fn new_chunked(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: SamplerConfig,
        chunk_tokens: usize,
    ) -> Result<Self, SamplingGenerationError> {
        validate_stop(decoder, config)?;
        let sampler = Sampler::new(sampler)?;
        let logits = decoder.prefill_chunked(prompt, chunk_tokens)?.last.logits;
        Ok(Self::from_logits(decoder, config, sampler, prompt, logits))
    }
    pub fn new_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: SamplerConfig,
        cancellation: &CancellationToken,
    ) -> Result<Self, SamplingGenerationError> {
        validate_stop(decoder, config)?;
        let sampler = Sampler::new(sampler)?;
        let logits = decoder.step_cancellable(prompt, cancellation)?.logits;
        Ok(Self::from_logits(decoder, config, sampler, prompt, logits))
    }
    pub fn new_chunked_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: SamplerConfig,
        chunk_tokens: usize,
        cancellation: &CancellationToken,
    ) -> Result<Self, SamplingGenerationError> {
        validate_stop(decoder, config)?;
        let sampler = Sampler::new(sampler)?;
        let logits = decoder
            .prefill_chunked_cancellable(prompt, chunk_tokens, cancellation)?
            .last
            .logits;
        Ok(Self::from_logits(decoder, config, sampler, prompt, logits))
    }
    fn from_logits(
        decoder: &'a mut IncrementalDecoder,
        config: GenerationConfig,
        mut sampler: Sampler,
        prompt: &[u32],
        logits: OwnedTensor<f32>,
    ) -> Self {
        for &token in prompt {
            sampler.observe(token);
        }
        let mut generator = Self {
            decoder,
            config,
            sampler,
            logits,
            generated: 0,
            stopped: None,
            stops: StopIds::default(),
        };
        generator.check_limits();
        generator
    }
    /// Attach validated extra end-of-generation token IDs. Composes with every
    /// constructor; `GenerationConfig::stop_token` is still checked first.
    pub fn with_stop_ids(mut self, stops: StopIds) -> Self {
        self.stops = stops;
        self
    }
    fn check_limits(&mut self) {
        if self.generated == self.config.max_new_tokens {
            self.stopped = Some(StopReason::TokenLimit);
        } else if self.decoder.len() == self.decoder.config().context as usize {
            self.stopped = Some(StopReason::ContextFull);
        }
    }
    pub fn next_token(&mut self) -> Result<Option<u32>, SamplingGenerationError> {
        self.next_controlled(None)
    }
    pub fn next_token_cancellable(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<u32>, SamplingGenerationError> {
        self.next_controlled(Some(cancellation))
    }
    fn next_controlled(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<u32>, SamplingGenerationError> {
        if self.stopped.is_some() {
            return Ok(None);
        }
        let vocabulary = self.decoder.config().vocabulary;
        let row = &self.logits.as_slice()[self.logits.as_slice().len() - vocabulary..];
        // Work on a clone so a failed or cancelled decoder step cannot leave the
        // penalty history ahead of the committed sequence.
        let mut sampler = self.sampler.clone();
        let token = sampler.sample(row)?;
        let next = match cancellation {
            Some(cancellation) => self.decoder.step_cancellable(&[token], cancellation)?,
            None => self.decoder.step(&[token])?,
        };
        self.sampler = sampler;
        self.logits = next.logits;
        self.generated += 1;
        if self.config.stop_token == Some(token) {
            self.stopped = Some(StopReason::StopToken);
        } else if let Some(id) = self.stops.matched(token) {
            self.stopped = Some(StopReason::StopId(id));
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
    /// Read-only sampler state, including penalty history of prompt and
    /// generated tokens.
    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }
}
fn validate_stop(
    decoder: &IncrementalDecoder,
    config: GenerationConfig,
) -> Result<(), SamplingGenerationError> {
    if let Some(id) = config.stop_token {
        if usize::try_from(id).map_or(true, |id| id >= decoder.config().vocabulary) {
            return Err(SamplingGenerationError::InvalidStopToken(id));
        }
    }
    Ok(())
}
