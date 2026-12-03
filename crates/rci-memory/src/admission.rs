use crate::{MemoryError, enforce_limit};

/// Caller-provided byte estimates; this is not a model-size inference algorithm.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryPlan {
    pub weights: u64,
    pub workspace: u64,
    pub kv_cache: u64,
    pub activations: u64,
    pub overhead: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryEstimate {
    base_bytes: u64,
    safety_margin_bytes: u64,
    required_bytes: u64,
}
impl MemoryEstimate {
    /// Safety margin in basis points (1000 = 10%), rounded up to a full byte.
    pub fn new(plan: MemoryPlan, margin_basis_points: u32) -> Result<Self, MemoryError> {
        if margin_basis_points > 10_000 {
            return Err(MemoryError::InvalidSafetyMargin);
        }
        let base_bytes = [
            plan.weights,
            plan.workspace,
            plan.kv_cache,
            plan.activations,
            plan.overhead,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or(MemoryError::ArithmeticOverflow)?;
        let safety_margin_bytes =
            (u128::from(base_bytes) * u128::from(margin_basis_points)).div_ceil(10_000) as u64;
        let required_bytes = base_bytes
            .checked_add(safety_margin_bytes)
            .ok_or(MemoryError::ArithmeticOverflow)?;
        Ok(Self {
            base_bytes,
            safety_margin_bytes,
            required_bytes,
        })
    }
    pub fn base_bytes(self) -> u64 {
        self.base_bytes
    }
    pub fn safety_margin_bytes(self) -> u64 {
        self.safety_margin_bytes
    }
    pub fn required_bytes(self) -> u64 {
        self.required_bytes
    }
    /// Check against the smaller supplied budget. Neither budget reserves memory.
    /// Pass container-aware available bytes when relevant, not host RAM alone.
    pub fn admit(
        self,
        configured_limit: Option<u64>,
        available_bytes: Option<u64>,
    ) -> Result<Admission, MemoryError> {
        let budget_bytes = match (configured_limit, available_bytes) {
            (Some(a), Some(b)) => a.min(b),
            (Some(n), None) | (None, Some(n)) => n,
            (None, None) => return Err(MemoryError::UnknownBudget),
        };
        enforce_limit(self.required_bytes, budget_bytes)?;
        Ok(Admission {
            estimated_bytes: self.required_bytes,
            budget_bytes,
        })
    }
}

/// A successful estimate check, not an allocation reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    pub estimated_bytes: u64,
    pub budget_bytes: u64,
}
