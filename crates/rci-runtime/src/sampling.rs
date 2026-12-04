//! Seeded temperature/top-k/top-p sampling. Existing greedy APIs are unchanged.
//!
//! Filtering orders equal logits by ascending token ID. Top-k precedes top-p;
//! top-p includes the token crossing the cumulative threshold and renormalizes.
//! Temperature zero selects greedily without consuming random state. SplitMix64
//! and its upper 53 bits specify the random stream; floating-point transcendental
//! rounding can still differ between platforms. Decoder failures and cancellation
//! do not consume a draw. Scratch is O(vocabulary), bounded by max_vocabulary.
use crate::cancellation::CancellationToken;
use crate::decoder::{DecoderError, IncrementalDecoder};
use crate::generation::{GenerationConfig, StopReason};
use crate::prefill::PrefillError;
use rci_tensor::OwnedTensor;

/// Explicit sampling controls. Zero top_k disables top-k filtering.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub max_vocabulary: usize,
}
impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            max_vocabulary: 1_048_576,
        }
    }
}
#[derive(Debug)]
pub enum SamplingError {
    InvalidConfig,
    InvalidLogits,
    VocabularyLimit,
    AllocationFailed,
    InvalidStopToken(u32),
    Decoder(DecoderError),
    Prefill(PrefillError),
}
impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decoder(e) => write!(f, "sampling decoder: {e}"),
            Self::Prefill(e) => write!(f, "sampling prefill: {e}"),
            _ => write!(f, "sampling: {self:?}"),
        }
    }
}
impl std::error::Error for SamplingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decoder(e) => Some(e),
            Self::Prefill(e) => Some(e),
            _ => None,
        }
    }
}
impl From<DecoderError> for SamplingError {
    fn from(e: DecoderError) -> Self {
        Self::Decoder(e)
    }
}
impl From<PrefillError> for SamplingError {
    fn from(e: PrefillError) -> Self {
        Self::Prefill(e)
    }
}
/// Cloneable random state, advanced only after a successful selection.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplingConfig,
    state: u64,
}
impl Sampler {
    pub fn new(config: SamplingConfig, seed: u64) -> Result<Self, SamplingError> {
        if !config.temperature.is_finite()
            || config.temperature < 0.0
            || !config.top_p.is_finite()
            || config.top_p <= 0.0
            || config.top_p > 1.0
            || config.max_vocabulary == 0
        {
            return Err(SamplingError::InvalidConfig);
        }
        Ok(Self {
            config,
            state: seed,
        })
    }
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, SamplingError> {
        if logits.is_empty()
            || u32::try_from(logits.len() - 1).is_err()
            || logits.iter().any(|x| !x.is_finite())
        {
            return Err(SamplingError::InvalidLogits);
        }
        if logits.len() > self.config.max_vocabulary {
            return Err(SamplingError::VocabularyLimit);
        }
        if self.config.temperature == 0.0 {
            return crate::generation::greedy_token(logits)
                .map_err(|_| SamplingError::InvalidLogits);
        }
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(logits.len())
            .map_err(|_| SamplingError::AllocationFailed)?;
        candidates.extend(
            logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, f64::from(v))),
        );
        candidates.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        if self.config.top_k > 0 {
            candidates.truncate(self.config.top_k);
        }
        let max = candidates[0].1;
        for (_, weight) in &mut candidates {
            *weight = ((*weight - max) / self.config.temperature).exp();
        }
        let total: f64 = candidates.iter().map(|x| x.1).sum();
        let mut mass = 0.0;
        let mut keep = 0;
        for (_, weight) in &candidates {
            mass += weight;
            keep += 1;
            if mass >= total * self.config.top_p {
                break;
            }
        }
        candidates.truncate(keep);
        let state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let threshold = ((z >> 11) as f64) * (1.0 / 9007199254740992.0) * mass;
        let mut cumulative = 0.0;
        let mut token = candidates.last().unwrap().0;
        for (id, weight) in candidates {
            cumulative += weight;
            if threshold < cumulative {
                token = id;
                break;
            }
        }
        self.state = state;
        Ok(token)
    }
}

/// Exclusive decoder generation. Random state commits with the selected token,
/// including a stop token. Prompt constructors append to existing decoder state.
pub struct SamplingGenerator<'a> {
    decoder: &'a mut IncrementalDecoder,
    config: GenerationConfig,
    sampler: Sampler,
    logits: OwnedTensor<f32>,
    generated: usize,
    stopped: Option<StopReason>,
}
impl<'a> SamplingGenerator<'a> {
    /// Append prompt to existing state; this does not implicitly reset it.
    /// Invalid stop IDs are rejected before prefill mutates decoder state.
    pub fn new(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: Sampler,
    ) -> Result<Self, SamplingError> {
        if decoder.config().vocabulary > sampler.config.max_vocabulary {
            return Err(SamplingError::VocabularyLimit);
        }
        Self::validate_stop(decoder, config)?;
        let logits = decoder.step(prompt)?.logits;
        Ok(Self::from_logits(decoder, config, sampler, logits))
    }
    /// Chunked prompt append. Input errors preserve state; execution failures
    /// may commit earlier chunks, reported by SamplingError::Prefill.
    pub fn new_chunked(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: Sampler,
        chunk_tokens: usize,
    ) -> Result<Self, SamplingError> {
        if decoder.config().vocabulary > sampler.config.max_vocabulary {
            return Err(SamplingError::VocabularyLimit);
        }
        Self::validate_stop(decoder, config)?;
        let logits = decoder.prefill_chunked(prompt, chunk_tokens)?.last.logits;
        Ok(Self::from_logits(decoder, config, sampler, logits))
    }
    /// Cancellable prompt setup, preserving the decoder on cancelled execution.
    pub fn new_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: Sampler,
        cancellation: &CancellationToken,
    ) -> Result<Self, SamplingError> {
        if decoder.config().vocabulary > sampler.config.max_vocabulary {
            return Err(SamplingError::VocabularyLimit);
        }
        Self::validate_stop(decoder, config)?;
        let logits = decoder.step_cancellable(prompt, cancellation)?.logits;
        Ok(Self::from_logits(decoder, config, sampler, logits))
    }
    /// Cancellable chunked setup; errors expose committed prompt progress.
    pub fn new_chunked_cancellable(
        decoder: &'a mut IncrementalDecoder,
        prompt: &[u32],
        config: GenerationConfig,
        sampler: Sampler,
        chunk_tokens: usize,
        cancellation: &CancellationToken,
    ) -> Result<Self, SamplingError> {
        if decoder.config().vocabulary > sampler.config.max_vocabulary {
            return Err(SamplingError::VocabularyLimit);
        }
        Self::validate_stop(decoder, config)?;
        let logits = decoder
            .prefill_chunked_cancellable(prompt, chunk_tokens, cancellation)?
            .last
            .logits;
        Ok(Self::from_logits(decoder, config, sampler, logits))
    }
    fn validate_stop(
        decoder: &IncrementalDecoder,
        config: GenerationConfig,
    ) -> Result<(), SamplingError> {
        if let Some(id) = config.stop_token {
            if usize::try_from(id).map_or(true, |id| id >= decoder.config().vocabulary) {
                return Err(SamplingError::InvalidStopToken(id));
            }
        }
        Ok(())
    }
    fn from_logits(
        decoder: &'a mut IncrementalDecoder,
        config: GenerationConfig,
        sampler: Sampler,
        logits: OwnedTensor<f32>,
    ) -> Self {
        let mut generator = Self {
            decoder,
            config,
            sampler,
            logits,
            generated: 0,
            stopped: None,
        };
        generator.check_limits();
        generator
    }
    fn check_limits(&mut self) {
        if self.generated == self.config.max_new_tokens {
            self.stopped = Some(StopReason::TokenLimit);
        } else if self.decoder.len() == self.decoder.config().context as usize {
            self.stopped = Some(StopReason::ContextFull);
        }
    }
    pub fn next_token(&mut self) -> Result<Option<u32>, SamplingError> {
        self.next_controlled(None)
    }
    /// A cancelled token step preserves pending logits, generated count and
    /// committed cache. Retry with a fresh token (or next_token) to resume.
    pub fn next_token_cancellable(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<u32>, SamplingError> {
        self.next_controlled(Some(cancellation))
    }
    fn next_controlled(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<u32>, SamplingError> {
        if self.stopped.is_some() {
            return Ok(None);
        }
        let vocabulary = self.decoder.config().vocabulary;
        let row = &self.logits.as_slice()[self.logits.as_slice().len() - vocabulary..];
        let mut pending_sampler = self.sampler.clone();
        let token = pending_sampler.sample(row)?;
        let next = match cancellation {
            Some(cancellation) => self.decoder.step_cancellable(&[token], cancellation)?,
            None => self.decoder.step(&[token])?,
        };
        self.sampler = pending_sampler;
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
