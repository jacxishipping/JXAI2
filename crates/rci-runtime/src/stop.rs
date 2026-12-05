//! Stop conditions for generation: several end-of-generation token IDs and
//! tokenizer-agnostic stop strings.
//!
//! Token-ID stops are attached to a generator with
//! [`GreedyGenerator::with_stop_ids`](crate::generation::GreedyGenerator::with_stop_ids)
//! or
//! [`SamplingGenerator::with_stop_ids`](crate::generation::SamplingGenerator::with_stop_ids).
//! They behave like the single `GenerationConfig::stop_token`: the matching
//! token is committed and reported through
//! [`StopReason::StopId`](crate::generation::StopReason::StopId) before any
//! further step is refused.
//!
//! Stop strings cannot be matched on token IDs, because a stop string may span
//! several tokens and may not align with token boundaries. [`TextStopMatcher`]
//! therefore works on decoded text: the caller decodes each generated token and
//! feeds the new text to [`TextStopMatcher::push`]. The matcher holds back the
//! longest suffix that is still a prefix of some stop string, so a marker split
//! across chunks is still detected, and it never emits text it later has to
//! retract.
//!
//! Remaining limits: matching is exact, byte-for-byte and case-sensitive; it
//! performs no Unicode normalization or whitespace folding. Sequences are
//! matched as literal text, so a caller that wants to stop on a special token's
//! rendered form should use stop IDs instead.

use std::fmt;

/// Invalid stop configuration, detected before any decoder state is touched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopError {
    /// A stop ID was validated against a decoder reporting zero vocabulary.
    EmptyVocabulary,
    /// Token ID is outside `0..vocabulary`.
    InvalidId(u32),
    /// The same token ID was listed twice.
    DuplicateId(u32),
    /// A stop string was empty.
    EmptySequence,
    /// The same stop string was listed twice.
    DuplicateSequence(String),
}
impl fmt::Display for StopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "stop IDs require a nonzero decoder vocabulary"),
            Self::InvalidId(id) => write!(f, "stop token {id} is outside decoder vocabulary"),
            Self::DuplicateId(id) => write!(f, "stop token {id} is listed twice"),
            Self::EmptySequence => write!(f, "stop strings must not be empty"),
            Self::DuplicateSequence(s) => write!(f, "stop string {s:?} is listed twice"),
        }
    }
}
impl std::error::Error for StopError {}

/// Validated set of end-of-generation token IDs.
///
/// Order is preserved for reporting and duplicates are rejected, so every
/// match maps to exactly one configured ID.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StopIds {
    ids: Vec<u32>,
}
impl StopIds {
    /// Validate `ids` against the decoder vocabulary `0..vocabulary`.
    pub fn new<I: IntoIterator<Item = u32>>(ids: I, vocabulary: u32) -> Result<Self, StopError> {
        if vocabulary == 0 {
            return Err(StopError::EmptyVocabulary);
        }
        let mut validated = Vec::new();
        for id in ids {
            if id >= vocabulary {
                return Err(StopError::InvalidId(id));
            }
            if validated.contains(&id) {
                return Err(StopError::DuplicateId(id));
            }
            validated.push(id);
        }
        Ok(Self { ids: validated })
    }
    /// Configured IDs in the order they were supplied.
    pub fn as_slice(&self) -> &[u32] {
        &self.ids
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    /// Returns the configured ID equal to `token`, if any.
    pub fn matched(&self, token: u32) -> Option<u32> {
        self.ids.iter().copied().find(|&id| id == token)
    }
}

/// One step of [`TextStopMatcher::push`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopEvent {
    /// Text that can be emitted; no stop string starts inside it.
    Continue(String),
    /// A stop string was found. `text` is the part of the stream before it and
    /// excludes the matched sequence; `sequence` indexes the configured list.
    Matched { sequence: usize, text: String },
    /// The matcher already stopped; later pushes produce no text.
    Finished,
}

/// Incremental exact matcher for stop strings over decoded text.
#[derive(Debug, Clone)]
pub struct TextStopMatcher {
    sequences: Vec<String>,
    pending: String,
    stopped: bool,
}
impl TextStopMatcher {
    /// Validate and configure stop strings. Empty and duplicate strings are
    /// rejected so a match always identifies exactly one sequence.
    pub fn new<I, S>(sequences: I) -> Result<Self, StopError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut validated: Vec<String> = Vec::new();
        for sequence in sequences {
            let sequence = sequence.into();
            if sequence.is_empty() {
                return Err(StopError::EmptySequence);
            }
            if validated.contains(&sequence) {
                return Err(StopError::DuplicateSequence(sequence));
            }
            validated.push(sequence);
        }
        Ok(Self {
            sequences: validated,
            pending: String::new(),
            stopped: false,
        })
    }
    /// Configured stop strings in the order they were supplied.
    pub fn sequences(&self) -> &[String] {
        &self.sequences
    }
    /// Text held back because it may begin a stop string.
    pub fn pending(&self) -> &str {
        &self.pending
    }
    /// Whether a stop string has already been matched.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
    /// Feed newly decoded text.
    ///
    /// The earliest match wins; ties at the same start position prefer the
    /// longest sequence, then the lowest configured index. A prefix of a stop
    /// string at the end of the stream is held back until it can be resolved
    /// by a later push or by [`Self::finish`].
    pub fn push(&mut self, text: &str) -> StopEvent {
        if self.stopped {
            return StopEvent::Finished;
        }
        self.pending.push_str(text);
        let mut best: Option<(usize, usize, usize)> = None; // start, len, index
        for (index, sequence) in self.sequences.iter().enumerate() {
            let Some(start) = self.pending.find(sequence.as_str()) else {
                continue;
            };
            let candidate = (start, sequence.len(), index);
            best = match best {
                None => Some(candidate),
                Some(current) if candidate.0 < current.0 => Some(candidate),
                Some(current) if candidate.0 == current.0 && candidate.1 > current.1 => {
                    Some(candidate)
                }
                Some(current) if candidate.0 == current.0 && candidate.1 == current.1 => {
                    // Keep the lowest configured index for identical text.
                    if candidate.2 < current.2 {
                        Some(candidate)
                    } else {
                        Some(current)
                    }
                }
                current => current,
            };
        }
        if let Some((start, _, index)) = best {
            let emitted = self.pending[..start].to_owned();
            self.pending.clear();
            self.stopped = true;
            return StopEvent::Matched {
                sequence: index,
                text: emitted,
            };
        }
        // Hold back the longest suffix that is a proper prefix of some
        // sequence; everything before it is safe to emit.
        let mut hold = 0;
        for (start, _) in self.pending.char_indices() {
            let suffix = &self.pending[start..];
            if self
                .sequences
                .iter()
                .any(|sequence| sequence.len() > suffix.len() && sequence.starts_with(suffix))
            {
                hold = self.pending.len() - start;
                break;
            }
        }
        let keep_from = self.pending.len() - hold;
        let emitted = self.pending[..keep_from].to_owned();
        self.pending.drain(..keep_from);
        StopEvent::Continue(emitted)
    }
    /// End of stream: release any held-back text. No further stop can match.
    pub fn finish(&mut self) -> String {
        self.stopped = true;
        std::mem::take(&mut self.pending)
    }
}
