//! Checked little-endian GGML Q4_0/Q8_0, F16 and BF16 retained storage and compute.
//! Weight bytes remain compressed; compute decodes individual blocks without
//! full matrix expansion, allocation, SIMD, threads or activation quantization.
//! F16 is a direct two-byte half-precision read, not a quantized block format.
#![deny(unsafe_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Retained weight format. BF16 is a floating-point format, not block quantization.
pub enum QuantFormat {
    Q4_0,
    Q8_0,
    F16,
    BF16,
}
impl QuantFormat {
    pub const fn gguf_type_id(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::BF16 => 30,
        }
    }
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
        }
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::F16 | Self::BF16 => 2,
        }
    }
    /// Unpacked scalar formats store one value per block; their rows may have any
    /// positive width, unlike the 32-element quantized block formats.
    const fn is_unpacked(self) -> bool {
        matches!(self, Self::F16 | Self::BF16)
    }
    pub fn from_gguf_type_id(id: u32) -> Result<Self, QuantError> {
        match id {
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::BF16),
            _ => Err(QuantError::UnsupportedType(id)),
        }
    }
    /// Every row must contain complete blocks; no ceil or padded reinterpretation.
    pub fn row_bytes(self, columns: usize) -> Result<usize, QuantError> {
        if columns % self.block_elements() != 0 {
            return Err(QuantError::BlockWidth);
        }
        (columns / self.block_elements())
            .checked_mul(self.block_bytes())
            .ok_or(QuantError::Overflow)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    UnsupportedType(u32),
    BlockWidth,
    Overflow,
    Length { expected: usize, actual: usize },
    NonFiniteScale { block: usize },
    NonFiniteWeight { element: usize },
    Index,
    BudgetExceeded,
}
impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedType(id) => write!(
                f,
                "unsupported GGUF quantization type {id}; expected F16 (1), Q4_0 (2), Q8_0 (8) or BF16 (30)"
            ),
            Self::BlockWidth => write!(f, "quantized row width must be a multiple of 32"),
            Self::Overflow => write!(f, "quantized tensor size overflow"),
            Self::Length { expected, actual } => {
                write!(f, "quantized buffer length {actual}; expected {expected}")
            }
            Self::NonFiniteScale { block } => {
                write!(f, "nonfinite FP16 scale in quantized block {block}")
            }
            Self::NonFiniteWeight { element } => {
                write!(f, "nonfinite BF16 weight at element {element}")
            }
            Self::Index => write!(f, "quantized row index outside matrix"),
            Self::BudgetExceeded => write!(f, "compressed weight payload budget exceeded"),
        }
    }
}
impl std::error::Error for QuantError {}
fn exact(actual: usize, expected: usize) -> Result<(), QuantError> {
    if actual == expected {
        Ok(())
    } else {
        Err(QuantError::Length { expected, actual })
    }
}
/// Widen an IEEE BF16 encoding exactly, including signed zero and NaN payloads.
/// Matrix constructors separately reject nonfinite weights.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
fn bf16(bytes: &[u8]) -> f32 {
    bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}
fn f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}
/// Widen an IEEE FP16 encoding to FP32 exactly, including signed zero, subnormal
/// values, infinities and NaN payloads. This is also the exact conversion used
/// for the FP16 block scales of Q4_0 and Q8_0.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    if exponent == 0 {
        let magnitude = f32::from(fraction) * (1. / 16777216.);
        f32::from_bits(sign | magnitude.to_bits())
    } else {
        let exponent = if exponent == 31 {
            255
        } else {
            u32::from(exponent) + 112
        };
        f32::from_bits(sign | (exponent << 23) | (u32::from(fraction) << 13))
    }
}
fn scale(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[0], block[1]]))
}
fn decode(format: QuantFormat, block: &[u8], out: &mut [f32; 32]) {
    match format {
        QuantFormat::F16 => out[0] = f16(block),
        QuantFormat::BF16 => out[0] = bf16(block),
        QuantFormat::Q4_0 => {
            let d = scale(block);
            for j in 0..16 {
                out[j] = f32::from(i16::from(block[2 + j] & 15) - 8) * d;
                out[j + 16] = f32::from(i16::from(block[2 + j] >> 4) - 8) * d;
            }
        }
        QuantFormat::Q8_0 => {
            let d = scale(block);
            for j in 0..32 {
                out[j] = f32::from(i8::from_ne_bytes([block[2 + j]])) * d;
            }
        }
    }
}
/// Owns compressed output-major rows without a decoded matrix allocation.
/// The payload budget counts the vector's actual capacity, including spare bytes.
/// Collection metadata and allocator bookkeeping are outside this payload budget.
#[derive(Debug)]
pub struct OwnedQuantMatrix {
    format: QuantFormat,
    rows: usize,
    columns: usize,
    row_bytes: usize,
    data: Vec<u8>,
}
impl OwnedQuantMatrix {
    /// Validate existing storage and take exclusive ownership without copying it.
    /// The caller is responsible for budgeting its allocation before this call.
    pub fn from_vec(
        format: QuantFormat,
        rows: usize,
        columns: usize,
        data: Vec<u8>,
        max_bytes: u64,
    ) -> Result<Self, QuantError> {
        let allocation_bytes = u64::try_from(data.capacity()).map_err(|_| QuantError::Overflow)?;
        if allocation_bytes > max_bytes {
            return Err(QuantError::BudgetExceeded);
        }
        let view = QuantMatrix::new(format, rows, columns, &data)?;
        let row_bytes = view.row_bytes;
        Ok(Self {
            format,
            rows,
            columns,
            row_bytes,
            data,
        })
    }
    /// Immutable views need not rescan scales: payload mutation is not exposed.
    pub fn view(&self) -> QuantMatrix<'_> {
        QuantMatrix {
            format: self.format,
            rows: self.rows,
            columns: self.columns,
            row_bytes: self.row_bytes,
            data: &self.data,
        }
    }
    pub fn allocation_bytes(&self) -> u64 {
        // Construction verified that this capacity fits u64; it never changes.
        self.data.capacity() as u64
    }
}
/// Immutable validated output-major rows. In GGUF, dimensions are `[columns,rows]`.
/// Dimensions may be zero; lengths must match exactly and every block's FP16
/// scale must be finite. Signed and subnormal scales are supported. BF16 rows
/// may have any width; every stored BF16 value must be finite.
#[derive(Debug, Clone, Copy)]
pub struct QuantMatrix<'a> {
    format: QuantFormat,
    rows: usize,
    columns: usize,
    row_bytes: usize,
    data: &'a [u8],
}
impl<'a> QuantMatrix<'a> {
    pub fn new(
        format: QuantFormat,
        rows: usize,
        columns: usize,
        data: &'a [u8],
    ) -> Result<Self, QuantError> {
        rows.checked_mul(columns).ok_or(QuantError::Overflow)?;
        let row_bytes = format.row_bytes(columns)?;
        exact(
            data.len(),
            rows.checked_mul(row_bytes).ok_or(QuantError::Overflow)?,
        )?;
        for (index, block) in data.chunks_exact(format.block_bytes()).enumerate() {
            if format.is_unpacked() {
                let value = match format {
                    QuantFormat::F16 => f16(block),
                    _ => bf16(block),
                };
                if !value.is_finite() {
                    return Err(QuantError::NonFiniteWeight { element: index });
                }
            } else if !scale(block).is_finite() {
                return Err(QuantError::NonFiniteScale { block: index });
            }
        }
        Ok(Self {
            format,
            rows,
            columns,
            row_bytes,
            data,
        })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn format(&self) -> QuantFormat {
        self.format
    }
    pub fn bytes(&self) -> &'a [u8] {
        self.data
    }
    /// Decode one row into caller storage, validating all arguments before writes.
    pub fn decode_row(&self, row: usize, out: &mut [f32]) -> Result<(), QuantError> {
        if row >= self.rows {
            return Err(QuantError::Index);
        }
        exact(out.len(), self.columns)?;
        let data = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        if self.format.is_unpacked() {
            for (bytes, value) in data.chunks_exact(2).zip(out) {
                *value = match self.format {
                    QuantFormat::F16 => f16(bytes),
                    _ => bf16(bytes),
                };
            }
            return Ok(());
        }
        for (block, output) in data
            .chunks_exact(self.format.block_bytes())
            .zip(out.chunks_exact_mut(32))
        {
            let mut values = [0.; 32];
            decode(self.format, block, &mut values);
            output.copy_from_slice(&values);
        }
        Ok(())
    }
    /// Decode embedding rows into `output[tokens,columns]`. Validates the entire
    /// token sequence before any output writes, including late invalid IDs.
    pub fn embedding(&self, tokens: &[u32], output: &mut [f32]) -> Result<(), QuantError> {
        exact(
            output.len(),
            tokens
                .len()
                .checked_mul(self.columns)
                .ok_or(QuantError::Overflow)?,
        )?;
        for &token in tokens {
            let row = usize::try_from(token).map_err(|_| QuantError::Index)?;
            if row >= self.rows {
                return Err(QuantError::Index);
            }
        }
        for (index, &token) in tokens.iter().enumerate() {
            self.decode_row(
                token as usize,
                &mut output[index * self.columns..(index + 1) * self.columns],
            )?;
        }
        Ok(())
    }
    /// Dot a compressed row with FP32 activations. Increasing column order,
    /// separate multiplication/addition, FP32 accumulation; IEEE propagation.
    pub fn dot_row(&self, row: usize, input: &[f32]) -> Result<f32, QuantError> {
        if row >= self.rows {
            return Err(QuantError::Index);
        }
        exact(input.len(), self.columns)?;
        Ok(self.dot_valid(row, input))
    }
    fn dot_valid(&self, row: usize, input: &[f32]) -> f32 {
        let data = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        let mut sum = 0f32;
        if self.format.is_unpacked() {
            for (bytes, activation) in data.chunks_exact(2).zip(input) {
                let weight = match self.format {
                    QuantFormat::F16 => f16(bytes),
                    _ => bf16(bytes),
                };
                sum += weight * activation;
            }
            return sum;
        }
        for (block, activation) in data
            .chunks_exact(self.format.block_bytes())
            .zip(input.chunks_exact(32))
        {
            let mut values = [0.; 32];
            decode(self.format, block, &mut values);
            for j in 0..32 {
                sum += values[j] * activation[j];
            }
        }
        sum
    }
    /// Overwrite `y[rows] = weights[rows,columns] * x[columns]`. No allocation.
    pub fn gemv(&self, input: &[f32], output: &mut [f32]) -> Result<(), QuantError> {
        exact(input.len(), self.columns)?;
        exact(output.len(), self.rows)?;
        for (row, value) in output.iter_mut().enumerate() {
            *value = self.dot_valid(row, input);
        }
        Ok(())
    }
    /// Overwrite `output[tokens,rows] = activations[tokens,columns] * weights^T`.
    /// Payload remains compressed; at most 32 decoded FP32 values on the stack.
    /// All dimension/length arithmetic validates before writes. No implicit padding.
    pub fn gemm(&self, tokens: usize, input: &[f32], output: &mut [f32]) -> Result<(), QuantError> {
        exact(
            input.len(),
            tokens
                .checked_mul(self.columns)
                .ok_or(QuantError::Overflow)?,
        )?;
        exact(
            output.len(),
            tokens.checked_mul(self.rows).ok_or(QuantError::Overflow)?,
        )?;
        if tokens == 0 || self.rows == 0 {
            return Ok(());
        }
        for t in 0..tokens {
            for row in 0..self.rows {
                output[t * self.rows + row] =
                    self.dot_valid(row, &input[t * self.columns..(t + 1) * self.columns]);
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_special_values_and_boundaries() {
        for (bits, value) in [
            (0, 0.),
            (0x8000, -0.),
            (1, 1. / 16777216.),
            (0x3ff, 1023. / 16777216.),
            (0x400, 1. / 16384.),
            (0x3c00, 1.),
            (0xc000, -2.),
            (0x7bff, 65504.),
        ] {
            assert_eq!(f16_to_f32(bits).to_bits(), f32::to_bits(value));
        }
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7fff).is_nan());
    }
}
