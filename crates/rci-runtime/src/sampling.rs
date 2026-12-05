//! Seeded, deterministic token sampling policies over explicit finite-logit rows.
//!
//! The sampler is independent of model execution: callers pass the next-token
//! logits and receive a token ID. Selection order is fixed (descending modified
//! probability, then ascending token ID), so a given seed and logit sequence
//! always produces the same token sequence on every platform.
//!
//! Supported policies: temperature, top-k, nucleus (top-p), min-p and
//! repetition/frequency/presence penalties over a bounded recent-token window.
//! `temperature = 0` is exactly greedy selection after penalties are applied.
//! Remaining limits: penalty history is per-sampler and bounded by
//! `penalty_window`; no logit bias, typical sampling, mirostat or tokenizer-aware
//! stop strings are implemented yet.

use std::fmt;

/// Sampling policy. Defaults are greedy-equivalent apart from `temperature`,
/// which defaults to 1.0 and therefore enables stochastic selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    /// Nonnegative finite scale applied to logits before softmax. `0.0` selects
    /// the highest modified logit (lowest token ID on ties) without sampling.
    pub temperature: f32,
    /// Keep at most this many highest-probability tokens. `0` disables top-k.
    pub top_k: usize,
    /// Keep the smallest descending prefix whose mass reaches this fraction.
    /// `1.0` disables nucleus filtering. Must be in `(0, 1]`.
    pub top_p: f32,
    /// Drop tokens with probability below `min_p * max_probability`. Must be in
    /// `[0, 1)`; `0.0` disables the filter.
    pub min_p: f32,
    /// Divisor/multiplier applied to already-seen logits (sign-preserving
    /// llama-style repetition penalty). `1.0` disables it. Must be positive.
    pub repetition_penalty: f32,
    /// Subtracted once per occurrence of a token in the penalty window.
    pub frequency_penalty: f32,
    /// Subtracted once for every token that appears in the penalty window.
    pub presence_penalty: f32,
    /// Number of most recent tokens considered by the penalties. Must be
    /// positive; older tokens are evicted.
    pub penalty_window: usize,
    /// Deterministic generator seed. Identical seeds and logit sequences produce
    /// identical token sequences.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_window: 64,
            seed: 0,
        }
    }
}

impl SamplerConfig {
    fn validate(self) -> Result<(), SamplingError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingError::InvalidConfig(
                "temperature must be finite and nonnegative",
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplingError::InvalidConfig(
                "top_p must be finite and in (0, 1]",
            ));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p >= 1.0 {
            return Err(SamplingError::InvalidConfig(
                "min_p must be finite and in [0, 1)",
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplingError::InvalidConfig(
                "repetition_penalty must be finite and positive",
            ));
        }
        if !self.frequency_penalty.is_finite() {
            return Err(SamplingError::InvalidConfig(
                "frequency_penalty must be finite",
            ));
        }
        if !self.presence_penalty.is_finite() {
            return Err(SamplingError::InvalidConfig(
                "presence_penalty must be finite",
            ));
        }
        if self.penalty_window == 0 {
            return Err(SamplingError::InvalidConfig(
                "penalty_window must be positive",
            ));
        }
        Ok(())
    }
}

/// Sampling failures. Logit rows are validated in full before any selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamplingError {
    /// Empty row, more than `u32::MAX + 1` entries, or a nonfinite logit.
    InvalidLogits,
    /// A configuration field is outside its documented domain.
    InvalidConfig(&'static str),
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLogits => write!(
                f,
                "sampling requires nonempty finite logits with u32 token indices"
            ),
            Self::InvalidConfig(reason) => write!(f, "invalid sampler configuration: {reason}"),
        }
    }
}

impl std::error::Error for SamplingError {}

/// Deterministic SplitMix64 generator. Implemented locally to keep the mandatory
/// dependency set empty, as the project dependency policy requires.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `[0, 1)` using the top 53 bits.
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Stateful sampler owning a seeded generator and bounded penalty history.
///
/// Sampling allocates one `Vec<f32>` and one `Vec<f64>` of the vocabulary size
/// per call, plus a candidate index list when top-k, top-p or min-p is active.
/// This is explicit O(vocabulary) caller-visible scratch, not retained state.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: SplitMix64,
    history: Vec<u32>,
}

impl Sampler {
    /// Validate the policy and initialize deterministic state from `config.seed`.
    pub fn new(config: SamplerConfig) -> Result<Self, SamplingError> {
        config.validate()?;
        Ok(Self {
            config,
            rng: SplitMix64::new(config.seed),
            history: Vec::new(),
        })
    }

    pub fn config(&self) -> SamplerConfig {
        self.config
    }

    /// Recent tokens in application order, oldest first, bounded by
    /// `penalty_window`.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Drop penalty history and restart the deterministic sequence from the
    /// configured seed. The policy itself is unchanged.
    pub fn reset(&mut self) {
        self.rng = SplitMix64::new(self.config.seed);
        self.history.clear();
    }

    /// Record a token that influenced this sequence but was not chosen here
    /// (for example prompt tokens) so penalties include it. Tokens outside the
    /// sampled vocabulary are ignored when logits are shorter than the token ID.
    pub fn observe(&mut self, token: u32) {
        let window = self.config.penalty_window;
        if self.history.len() == window {
            self.history.remove(0);
        }
        self.history.push(token);
    }

    /// Select one token from a finite logit row and record it in the penalty
    /// history. The row length is the vocabulary; a `usize`-to-`u32` overflow is
    /// rejected as `InvalidLogits`.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, SamplingError> {
        if logits.is_empty()
            || u32::try_from(logits.len() - 1).is_err()
            || logits.iter().any(|value| !value.is_finite())
        {
            return Err(SamplingError::InvalidLogits);
        }
        let mut adjusted = logits.to_vec();
        self.apply_penalties(&mut adjusted);

        let token = if self.config.temperature == 0.0 {
            argmax(&adjusted)
        } else {
            let probabilities = softmax(&adjusted, self.config.temperature);
            let candidates = filter(&probabilities, self.config);
            draw(&candidates, &mut self.rng)
        };
        self.observe(token);
        Ok(token)
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        if self.config.repetition_penalty == 1.0
            && self.config.frequency_penalty == 0.0
            && self.config.presence_penalty == 0.0
        {
            return;
        }
        // At most `penalty_window` entries, so a small linear deduplication is
        // cheaper than allocating a hash map on every sampled token.
        let mut counts: Vec<(usize, usize)> = Vec::new();
        for &token in &self.history {
            let token = token as usize;
            if token >= logits.len() {
                continue;
            }
            match counts.iter_mut().find(|entry| entry.0 == token) {
                Some(entry) => entry.1 += 1,
                None => counts.push((token, 1)),
            }
        }
        let penalty = self.config.repetition_penalty;
        for (token, count) in counts {
            let logit = &mut logits[token];
            if penalty != 1.0 {
                *logit = if *logit > 0.0 {
                    *logit / penalty
                } else {
                    *logit * penalty
                };
            }
            *logit -= self.config.frequency_penalty * count as f32;
            *logit -= self.config.presence_penalty;
        }
    }
}

/// Lowest-ID winner, matching the project's documented greedy tie-break.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for index in 1..logits.len() {
        if logits[index] > logits[best] {
            best = index;
        }
    }
    // Length was validated by the caller.
    best as u32
}

/// Max-subtracted softmax in f64. The maximum element always contributes
/// `exp(0) = 1`, so the returned masses sum to at least one and never underflow
/// to an empty distribution.
fn softmax(logits: &[f32], temperature: f32) -> Vec<f64> {
    let inverse = 1.0 / f64::from(temperature);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits
        .iter()
        .map(|&logit| ((f64::from(logit) - f64::from(max)) * inverse).exp())
        .collect()
}

/// Apply top-k, top-p and min-p in that order, returning `(token, mass)` pairs.
/// Filtering always retains at least one candidate.
fn filter(probabilities: &[f64], config: SamplerConfig) -> Vec<(u32, f64)> {
    let filtered = config.top_k > 0 || config.top_p < 1.0 || config.min_p > 0.0;
    if !filtered {
        return probabilities
            .iter()
            .enumerate()
            .map(|(token, &mass)| (token as u32, mass))
            .collect();
    }
    let mut order: Vec<u32> = (0..probabilities.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        probabilities[b as usize]
            .total_cmp(&probabilities[a as usize])
            .then(a.cmp(&b))
    });
    if config.top_k > 0 {
        order.truncate(config.top_k);
    }
    if config.top_p < 1.0 {
        let total: f64 = order
            .iter()
            .map(|&token| probabilities[token as usize])
            .sum();
        let threshold = f64::from(config.top_p) * total;
        let mut cumulative = 0.0;
        let mut keep = 1;
        for (position, &token) in order.iter().enumerate() {
            cumulative += probabilities[token as usize];
            keep = position + 1;
            if cumulative >= threshold {
                break;
            }
        }
        order.truncate(keep);
    }
    if config.min_p > 0.0 {
        let peak = probabilities[order[0] as usize];
        let threshold = f64::from(config.min_p) * peak;
        let mut keep = 1;
        for (position, &token) in order.iter().enumerate() {
            if probabilities[token as usize] >= threshold {
                keep = position + 1;
            } else {
                break;
            }
        }
        order.truncate(keep);
    }
    order
        .into_iter()
        .map(|token| (token, probabilities[token as usize]))
        .collect()
}

/// Draw proportionally from the pre-filtered masses using the seeded generator.
/// A uniformly distributed draw over the surviving mass keeps the mapping stable
/// regardless of candidate ordering.
fn draw(candidates: &[(u32, f64)], rng: &mut SplitMix64) -> u32 {
    let total: f64 = candidates.iter().map(|&(_, mass)| mass).sum();
    let target = rng.next_unit() * total;
    let mut cumulative = 0.0;
    for &(token, mass) in candidates {
        cumulative += mass;
        if target < cumulative {
            return token;
        }
    }
    // Floating-point accumulation can leave `target` fractionally below `total`.
    candidates
        .last()
        .map(|&(token, _)| token)
        .expect("filtering retains at least one candidate")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> SamplerConfig {
        SamplerConfig::default()
    }

    #[test]
    fn configuration_domains_are_enforced() {
        for bad in [
            SamplerConfig {
                temperature: -1.0,
                ..config()
            },
            SamplerConfig {
                temperature: f32::NAN,
                ..config()
            },
            SamplerConfig {
                top_p: 0.0,
                ..config()
            },
            SamplerConfig {
                top_p: 1.5,
                ..config()
            },
            SamplerConfig {
                min_p: 1.0,
                ..config()
            },
            SamplerConfig {
                min_p: -0.1,
                ..config()
            },
            SamplerConfig {
                repetition_penalty: 0.0,
                ..config()
            },
            SamplerConfig {
                frequency_penalty: f32::INFINITY,
                ..config()
            },
            SamplerConfig {
                penalty_window: 0,
                ..config()
            },
        ] {
            assert!(matches!(
                Sampler::new(bad),
                Err(SamplingError::InvalidConfig(_))
            ));
        }
        assert!(Sampler::new(config()).is_ok());
        assert!(
            Sampler::new(SamplerConfig {
                temperature: 0.0,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
                repetition_penalty: 1.1,
                frequency_penalty: 0.2,
                presence_penalty: 0.1,
                penalty_window: 8,
                seed: u64::MAX,
            })
            .is_ok()
        );
    }

    #[test]
    fn zero_temperature_is_greedy_with_lowest_id_ties() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            seed: 7,
            ..config()
        })
        .unwrap();
        assert_eq!(sampler.sample(&[1., 3., 3., 2.]).unwrap(), 1);
        assert_eq!(sampler.sample(&[-0., 0.]).unwrap(), 0);
        assert_eq!(sampler.sample(&[-4., -2., -3.]).unwrap(), 1);
    }

    #[test]
    fn top_k_one_matches_greedy_and_single_candidate_is_deterministic() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 2.5,
            top_k: 1,
            seed: 11,
            ..config()
        })
        .unwrap();
        for _ in 0..64 {
            assert_eq!(sampler.sample(&[0.5, -1.0, 4.0, 2.0]).unwrap(), 2);
        }
    }

    #[test]
    fn identical_seeds_reproduce_and_distinct_seeds_diverge() {
        let draw = |seed: u64| {
            let mut sampler = Sampler::new(SamplerConfig { seed, ..config() }).unwrap();
            let logits = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
            (0..128)
                .map(|_| sampler.sample(&logits).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }

    #[test]
    fn empirical_frequencies_track_softmax_probabilities() {
        let mut sampler = Sampler::new(SamplerConfig {
            seed: 12345,
            ..config()
        })
        .unwrap();
        // ln(0.7) and ln(0.3), so the policy is 70/30.
        let logits = [(0.7f64).ln() as f32, (0.3f64).ln() as f32];
        let mut ones = 0usize;
        let draws = 20_000;
        for _ in 0..draws {
            if sampler.sample(&logits).unwrap() == 0 {
                ones += 1;
            }
        }
        let fraction = ones as f64 / draws as f64;
        assert!(
            (fraction - 0.7).abs() < 0.02,
            "observed {fraction} for a 0.7 policy"
        );
    }

    #[test]
    fn nucleus_filtering_keeps_the_documented_prefix() {
        // Equal logits: uniform mass over four tokens, so top_p = 0.5 keeps two.
        let probabilities = softmax(&[0., 0., 0., 0.], 1.0);
        let kept = filter(
            &probabilities,
            SamplerConfig {
                top_p: 0.5,
                ..config()
            },
        );
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].0, 0);
        assert_eq!(kept[1].0, 1);
        // A skimming policy never returns an empty distribution.
        let kept = filter(
            &probabilities,
            SamplerConfig {
                top_p: 0.01,
                ..config()
            },
        );
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, 0);
    }

    #[test]
    fn min_p_and_top_k_combine_on_descending_mass() {
        let probabilities = softmax(&[5., 3., 1., 0.], 1.0);
        let kept = filter(
            &probabilities,
            SamplerConfig {
                top_k: 3,
                min_p: 0.5,
                ..config()
            },
        );
        // Only the peak exceeds half of its own mass by the min-p rule.
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, 0);
        let kept = filter(
            &probabilities,
            SamplerConfig {
                top_k: 2,
                ..config()
            },
        );
        assert_eq!(kept.iter().map(|entry| entry.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn repetition_penalty_is_sign_preserving() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..config()
        })
        .unwrap();
        sampler.observe(1);
        // Token 1's positive logit is divided by the penalty: 1.0 -> 0.5.
        assert_eq!(sampler.sample(&[0.9, 1.0]).unwrap(), 0);
        // Negative logits are multiplied, making them more negative.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 4.0,
            ..config()
        })
        .unwrap();
        sampler.observe(0);
        assert_eq!(sampler.sample(&[-1.0, -2.0]).unwrap(), 1);
    }

    #[test]
    fn frequency_and_presence_penalties_use_bounded_history() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 1.5,
            ..config()
        })
        .unwrap();
        sampler.observe(1);
        sampler.observe(1);
        // 1.0 - 2 * 1.5 = -2.0, so token 0 wins.
        assert_eq!(sampler.sample(&[0.0, 1.0]).unwrap(), 0);

        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            presence_penalty: 1.0,
            penalty_window: 2,
            ..config()
        })
        .unwrap();
        sampler.observe(1);
        // 1.0 - 1.0 = 0.0, below token 0's 0.5, so the penalized token loses.
        assert_eq!(sampler.sample(&[0.5, 1.0]).unwrap(), 0);

        // History is bounded; observing past the window evicts the oldest entry.
        let mut sampler = Sampler::new(SamplerConfig {
            penalty_window: 3,
            ..config()
        })
        .unwrap();
        for token in 0..5 {
            sampler.observe(token);
        }
        assert_eq!(sampler.history(), &[2, 3, 4]);
    }

    #[test]
    fn history_is_bounded_and_reset_restores_the_seed_sequence() {
        let config = SamplerConfig {
            penalty_window: 3,
            seed: 5,
            ..config()
        };
        let mut sampler = Sampler::new(config).unwrap();
        for token in 0..10 {
            sampler.observe(token);
        }
        assert_eq!(sampler.history(), &[7, 8, 9]);
        let first: Vec<u32> = (0..8)
            .map(|_| sampler.sample(&[0., 0., 0.]).unwrap())
            .collect();
        sampler.reset();
        assert!(sampler.history().is_empty());
        let second: Vec<u32> = (0..8)
            .map(|_| sampler.sample(&[0., 0., 0.]).unwrap())
            .collect();
        assert_eq!(first, second);
    }

    #[test]
    fn invalid_logit_rows_are_rejected_before_selection() {
        let mut sampler = Sampler::new(config()).unwrap();
        for row in [
            vec![],
            vec![1., f32::NAN],
            vec![f32::INFINITY, 0.],
            vec![0., f32::NEG_INFINITY],
        ] {
            assert_eq!(sampler.sample(&row), Err(SamplingError::InvalidLogits));
            assert!(sampler.history().is_empty());
        }
    }
}
