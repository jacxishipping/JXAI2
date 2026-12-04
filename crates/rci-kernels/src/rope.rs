//! Explicit rotary-position parameters for FP32 reference kernels.
use crate::KernelError;
use rci_tensor::TensorShape;
use serde::Serialize;

/// Pairing within the first rotary-width channels; trailing channels are copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeLayout {
    /// Pair channels (0,1), (2,3), ... .
    Interleaved,
    /// Pair channels (0,R/2), (1,R/2+1), ... within rotary width R.
    SplitHalf,
}

/// Validated fixed parameters. Angles are position/position_scale times
/// base^(-2*pair/rotary_width). No checkpoint-specific frequency scaling is implied.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RopeConfig {
    rotary_width: usize,
    base: f32,
    position_scale: f32,
    context_length: u32,
    layout: RopeLayout,
}
impl RopeConfig {
    pub fn new(
        rotary_width: usize,
        base: f32,
        position_scale: f32,
        context_length: u32,
        layout: RopeLayout,
    ) -> Result<Self, KernelError> {
        if rotary_width == 0 || rotary_width % 2 != 0 {
            return Err(KernelError::InvalidRopeConfig(
                "rotary width must be positive and even",
            ));
        }
        if !base.is_finite() || base <= 1.0 {
            return Err(KernelError::InvalidRopeConfig(
                "base must be finite and greater than one",
            ));
        }
        if !position_scale.is_finite() || position_scale <= 0.0 {
            return Err(KernelError::InvalidRopeConfig(
                "position scale must be finite and positive",
            ));
        }
        if context_length == 0 {
            return Err(KernelError::InvalidRopeConfig(
                "context length must be positive",
            ));
        }
        Ok(Self {
            rotary_width,
            base,
            position_scale,
            context_length,
            layout,
        })
    }
    pub fn rotary_width(&self) -> usize {
        self.rotary_width
    }
    pub fn base(&self) -> f32 {
        self.base
    }
    pub fn position_scale(&self) -> f32 {
        self.position_scale
    }
    pub fn context_length(&self) -> u32 {
        self.context_length
    }
    pub fn layout(&self) -> RopeLayout {
        self.layout
    }

    /// Validate rank, rotary width and every position, including for empty heads.
    /// Returns [tokens, heads, head_width] without allocating or reading payloads.
    pub fn validate(
        &self,
        shape: &TensorShape,
        positions: RopePositions<'_>,
    ) -> Result<[usize; 3], KernelError> {
        let dims = shape.dimensions();
        if dims.len() != 3 {
            return Err(KernelError::InvalidRank {
                operand: "input",
                expected: 3,
                actual: dims.len(),
            });
        }
        if self.rotary_width > dims[2] {
            return Err(KernelError::InvalidRopeConfig(
                "rotary width exceeds head width",
            ));
        }
        positions.validate(dims[0], self.context_length)?;
        Ok([dims[0], dims[1], dims[2]])
    }
}

/// Integer positions, independent of token IDs. Explicit positions may repeat or
/// be nonmonotonic. Contiguous positions advance by one from start, without allocation.
#[derive(Debug, Clone, Copy)]
pub enum RopePositions<'a> {
    Explicit(&'a [u32]),
    Contiguous { start: u32 },
}
impl RopePositions<'_> {
    fn validate(self, tokens: usize, context: u32) -> Result<(), KernelError> {
        match self {
            Self::Explicit(values) => {
                if values.len() != tokens {
                    return Err(KernelError::ShapeMismatch {
                        operation: "rope positions",
                    });
                }
                for (index, &position) in values.iter().enumerate() {
                    if position >= context {
                        return Err(KernelError::InvalidRopePosition {
                            index,
                            position,
                            context,
                        });
                    }
                }
            }
            Self::Contiguous { start } => {
                // Even an empty range must have a valid starting position.
                if start >= context {
                    return Err(KernelError::InvalidRopePosition {
                        index: 0,
                        position: start,
                        context,
                    });
                }
                if tokens > 0 {
                    let offset =
                        u32::try_from(tokens - 1).map_err(|_| KernelError::RopePositionOverflow)?;
                    let last = start
                        .checked_add(offset)
                        .ok_or(KernelError::RopePositionOverflow)?;
                    if last >= context {
                        return Err(KernelError::InvalidRopePosition {
                            index: tokens - 1,
                            position: last,
                            context,
                        });
                    }
                }
            }
        }
        Ok(())
    }
    pub(crate) fn at(self, index: usize) -> u32 {
        match self {
            Self::Explicit(values) => values[index],
            Self::Contiguous { start } => {
                start + u32::try_from(index).expect("validated position offset")
            }
        }
    }
}
