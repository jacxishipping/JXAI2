//! Bounded chunked prefill, with explicit partial progress on execution failure.
use crate::cancellation::CancellationToken;
use crate::decoder::{DecodeOutput, DecoderError, IncrementalDecoder};

#[derive(Debug)]
pub struct PrefillError {
    /// Number of this prompt's tokens committed before the failure. Retrying
    /// `prompt[committed_tokens..]` appends the remaining suffix to this state.
    pub committed_tokens: usize,
    pub source: DecoderError,
}
impl std::fmt::Display for PrefillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prefill failed after {} committed prompt tokens: {}",
            self.committed_tokens, self.source
        )
    }
}
impl std::error::Error for PrefillError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
#[derive(Debug)]
pub struct PrefillOutput {
    /// Only the final chunk's logits and selection reports are retained.
    pub last: DecodeOutput,
    pub start_position: usize,
    pub processed_tokens: usize,
    pub chunks: usize,
    /// Maximum conservative step payload across all chunks, not their sum.
    pub max_step_payload_bytes: u64,
}
impl IncrementalDecoder {
    /// Append a prompt in chunks of at most `chunk_tokens`. Validate the entire
    /// prompt's IDs/context and nonzero chunk size before any state mutation.
    /// Each successful chunk commits independently. Execution failure reports
    /// partial progress; it does not roll back earlier chunks or existing state.
    /// Earlier outputs drop before the next step, so only one chunk's logits
    /// are retained. The final row predicts the next token after the whole prompt.
    pub fn prefill_chunked(
        &mut self,
        prompt: &[u32],
        chunk_tokens: usize,
    ) -> Result<PrefillOutput, PrefillError> {
        self.prefill_controlled(prompt, chunk_tokens, &mut || false)
    }
    /// Cancel inside each chunk at decoder checkpoints. Earlier chunks remain
    /// committed and are counted in PrefillError::committed_tokens.
    pub fn prefill_chunked_cancellable(
        &mut self,
        prompt: &[u32],
        chunk_tokens: usize,
        cancellation: &CancellationToken,
    ) -> Result<PrefillOutput, PrefillError> {
        self.prefill_controlled(prompt, chunk_tokens, &mut || cancellation.is_cancelled())
    }
    pub(crate) fn prefill_controlled(
        &mut self,
        prompt: &[u32],
        chunk_tokens: usize,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutput, PrefillError> {
        if chunk_tokens == 0 {
            return Err(PrefillError {
                committed_tokens: 0,
                source: DecoderError::InvalidChunkSize,
            });
        }
        self.validate_chunk(prompt).map_err(|source| PrefillError {
            committed_tokens: 0,
            source,
        })?;
        let start_position = self.len();
        let mut committed_tokens = 0;
        let mut chunks = 0;
        let mut maximum = 0;
        let mut last = None;
        for chunk in prompt.chunks(chunk_tokens) {
            drop(last.take());
            let output = self
                .step_controlled(chunk, cancelled)
                .map_err(|source| PrefillError {
                    committed_tokens,
                    source,
                })?;
            committed_tokens += chunk.len();
            chunks += 1;
            maximum = maximum.max(output.conservative_payload_bytes);
            last = Some(output);
        }
        Ok(PrefillOutput {
            last: last.expect("validated nonempty prompt"),
            start_position,
            processed_tokens: committed_tokens,
            chunks,
            max_step_payload_bytes: maximum,
        })
    }
}
