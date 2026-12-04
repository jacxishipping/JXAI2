//! Bounded storage foundations, aligned scratch bytes and memory estimates.
//!
//! File mapping requires a caller-enforced immutable file lifetime. Safe owned
//! reads are available when that contract cannot be established. Estimates are
//! advisory checks, not reservations or guarantees of allocation success.
//!
//! ```
//! use rci_memory::{AlignedWorkspace, MemoryEstimate, MemoryPlan};
//!
//! let estimate = MemoryEstimate::new(MemoryPlan {
//!     workspace: 4096 + 63, ..MemoryPlan::default()
//! }, 1000)?;
//! estimate.admit(Some(8192), None)?;
//! let mut workspace = AlignedWorkspace::new(4096, 64, 8192)?;
//! let mut arena = workspace.arena();
//! let first = arena.allocate(128, 64)?;
//! let second = arena.allocate(128, 64)?;
//! first.fill(1);
//! second.fill(2);
//! assert_eq!(first[0], 1);
//! # Ok::<(), rci_memory::MemoryError>(())
//! ```

#![deny(unsafe_code)]

mod admission;
#[allow(unsafe_code)]
mod mapping;
mod metrics;
pub mod numa;
mod workspace;

pub use admission::{Admission, MemoryEstimate, MemoryPlan};
pub use mapping::{MappedFile, OwnedFile};
pub use metrics::MemoryMetrics;
pub use workspace::{AlignedWorkspace, Arena};

#[derive(Debug)]
pub enum MemoryError {
    Io(std::io::Error),
    InvalidAlignment(usize),
    ArithmeticOverflow,
    LimitExceeded { required: u64, limit: u64 },
    AllocationFailed,
    InvalidRange,
    NotRegularFile,
    InvalidSafetyMargin,
    UnknownBudget,
}
impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "memory storage I/O: {e}"),
            Self::InvalidAlignment(n) => write!(f, "alignment {n} must be a nonzero power of two"),
            Self::ArithmeticOverflow => write!(f, "memory size or offset overflow"),
            Self::LimitExceeded { required, limit } => {
                write!(f, "memory request {required} bytes exceeds limit {limit}")
            }
            Self::AllocationFailed => write!(f, "memory allocation failed"),
            Self::InvalidRange => write!(f, "memory range is reversed or out of bounds"),
            Self::NotRegularFile => write!(f, "model storage requires a regular file"),
            Self::InvalidSafetyMargin => {
                write!(f, "safety margin must be between 0 and 10000 basis points")
            }
            Self::UnknownBudget => write!(
                f,
                "memory admission requires an explicit or observed budget"
            ),
        }
    }
}
impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}
impl From<std::io::Error> for MemoryError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub(crate) fn enforce_limit(required: u64, limit: u64) -> Result<(), MemoryError> {
    if required > limit {
        return Err(MemoryError::LimitExceeded { required, limit });
    }
    Ok(())
}
