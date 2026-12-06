//! Checked little-endian GGML Q4_0/Q8_0, F16/BF16 and K-quant (Q2_K–Q6_K)
//! retained storage and compute. Weight bytes remain compressed; compute decodes
//! one stored block at a time without full matrix expansion, allocation, SIMD,
//! threads or activation quantization. F16 is a direct two-byte half-precision
//! read, not a quantized block format. K-quant super-block layouts follow the
//! pinned ggml revision recorded in `tests/fixtures/provenance.json`; see
//! `docs/K_QUANTS.md`.
#![deny(unsafe_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Retained weight format. BF16 is a floating-point format, not block quantization.
pub enum QuantFormat {
    Q4_0,
    Q8_0,
    F16,
    BF16,
    /// 2-bit K-quant: 16 sub-blocks of 16 values with 4-bit scales and mins.
    Q2K,
    /// 3-bit K-quant: 16 sub-blocks of 16 values with 6-bit signed scales.
    Q3K,
    /// 4-bit K-quant: 8 sub-blocks of 32 values with 6-bit scales and mins.
    Q4K,
    /// 5-bit K-quant: 8 sub-blocks of 32 values with 6-bit scales and mins.
    Q5K,
    /// 6-bit K-quant: 16 sub-blocks of 16 values with 8-bit signed scales.
    Q6K,
}
impl QuantFormat {
    pub const fn gguf_type_id(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::BF16 => 30,
        }
    }
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::F16 | Self::BF16 => 2,
        }
    }
    /// Byte offsets of the FP16 scale/min fields that must be finite. Unpacked
    /// formats carry their value in every slot and are validated element-wise.
    const fn scale_offsets(self) -> &'static [usize] {
        match self {
            Self::F16 | Self::BF16 => &[],
            Self::Q4_0 | Self::Q8_0 => &[0],
            Self::Q2K => &[80, 82],
            Self::Q3K => &[108],
            Self::Q4K | Self::Q5K => &[0, 2],
            Self::Q6K => &[208],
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
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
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
                "unsupported GGUF quantization type {id}; expected F16 (1), Q4_0 (2), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14) or BF16 (30)"
            ),
            Self::BlockWidth => {
                write!(f, "quantized row width must be a multiple of block size")
            }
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
    half(block, 0)
}
fn half(block: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[offset], block[offset + 1]]))
}
/// Largest decoded block any retained format stores (a K-quant super-block).
const MAX_BLOCK_ELEMENTS: usize = 256;
/// Split the 6-bit packed scale/min pair of Q4_K/Q5_K sub-block `j` (0..8).
fn scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}
/// Decode exactly `format.block_elements()` values from one stored block.
/// Arithmetic order reproduces the pinned ggml dequantizers, including the
/// separate scale multiply and min subtraction of the K-quant formats.
fn decode(format: QuantFormat, block: &[u8], out: &mut [f32; MAX_BLOCK_ELEMENTS]) {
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
        // scales[16], qs[64], d, dmin. Two 128-value halves; each 16-value
        // sub-block has a 4-bit scale and a 4-bit min in one scale byte.
        QuantFormat::Q2K => {
            let d = half(block, 80);
            let min = half(block, 82);
            let scales = &block[0..16];
            let qs = &block[16..80];
            let mut is = 0;
            let mut y = 0;
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * f32::from(sc & 0xF);
                    let ml = min * f32::from(sc >> 4);
                    for byte in &q[..16] {
                        out[y] = dl * f32::from((byte >> shift) & 3) - ml;
                        y += 1;
                    }
                    let sc = scales[is];
                    is += 1;
                    let dl = d * f32::from(sc & 0xF);
                    let ml = min * f32::from(sc >> 4);
                    for byte in &q[16..32] {
                        out[y] = dl * f32::from((byte >> shift) & 3) - ml;
                        y += 1;
                    }
                    shift += 2;
                }
            }
        }
        // hmask[32], qs[64], scales[12], d. The 12 packed bytes carry sixteen
        // 6-bit scales; the high bit of every 2-bit quant lives in hmask.
        QuantFormat::Q3K => {
            let d = half(block, 108);
            let hmask = &block[0..32];
            let qs = &block[32..96];
            let packed = &block[96..108];
            const MASK1: u32 = 0x0303_0303;
            const MASK2: u32 = 0x0f0f_0f0f;
            let u0 = u32::from_le_bytes(packed[0..4].try_into().expect("four bytes"));
            let u1 = u32::from_le_bytes(packed[4..8].try_into().expect("four bytes"));
            let u2 = u32::from_le_bytes(packed[8..12].try_into().expect("four bytes"));
            let words = [
                (u0 & MASK2) | (((u2) & MASK1) << 4),
                (u1 & MASK2) | (((u2 >> 2) & MASK1) << 4),
                ((u0 >> 4) & MASK2) | (((u2 >> 4) & MASK1) << 4),
                ((u1 >> 4) & MASK2) | (((u2 >> 6) & MASK1) << 4),
            ];
            let mut scales = [0i8; 16];
            for (index, word) in words.iter().enumerate() {
                for (byte, value) in word.to_le_bytes().iter().enumerate() {
                    scales[index * 4 + byte] = *value as i8;
                }
            }
            let mut is = 0;
            let mut m = 1u8;
            let mut y = 0;
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    let dl = d * f32::from(i16::from(scales[is]) - 32);
                    is += 1;
                    for l in 0..16 {
                        let high = if hmask[l] & m != 0 { 0 } else { 4 };
                        let value = i16::from((q[l] >> shift) & 3) - high;
                        out[y] = dl * f32::from(value);
                        y += 1;
                    }
                    let dl = d * f32::from(i16::from(scales[is]) - 32);
                    is += 1;
                    for l in 0..16 {
                        let high = if hmask[l + 16] & m != 0 { 0 } else { 4 };
                        let value = i16::from((q[l + 16] >> shift) & 3) - high;
                        out[y] = dl * f32::from(value);
                        y += 1;
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        // d, dmin, scales[12], qs[128]: eight 32-value sub-blocks.
        QuantFormat::Q4K => {
            let d = half(block, 0);
            let min = half(block, 2);
            let scales = &block[4..16];
            let qs = &block[16..144];
            let mut is = 0;
            let mut q = 0;
            let mut y = 0;
            for _ in 0..4 {
                let (sc, m) = scale_min_k4(is, scales);
                let d1 = d * f32::from(sc);
                let m1 = min * f32::from(m);
                let (sc, m) = scale_min_k4(is + 1, scales);
                let d2 = d * f32::from(sc);
                let m2 = min * f32::from(m);
                for l in 0..32 {
                    out[y] = d1 * f32::from(qs[q + l] & 0xF) - m1;
                    y += 1;
                }
                for l in 0..32 {
                    out[y] = d2 * f32::from(qs[q + l] >> 4) - m2;
                    y += 1;
                }
                q += 32;
                is += 2;
            }
        }
        // d, dmin, scales[12], qh[32], qs[128]: Q4_K plus one high bit.
        QuantFormat::Q5K => {
            let d = half(block, 0);
            let min = half(block, 2);
            let scales = &block[4..16];
            let qh = &block[16..48];
            let ql = &block[48..176];
            let mut is = 0;
            let mut q = 0;
            let mut y = 0;
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for _ in 0..4 {
                let (sc, m) = scale_min_k4(is, scales);
                let d1 = d * f32::from(sc);
                let m1 = min * f32::from(m);
                let (sc, m) = scale_min_k4(is + 1, scales);
                let d2 = d * f32::from(sc);
                let m2 = min * f32::from(m);
                for l in 0..32 {
                    let high = if qh[l] & u1 != 0 { 16 } else { 0 };
                    out[y] = d1 * f32::from((ql[q + l] & 0xF) + high) - m1;
                    y += 1;
                }
                for l in 0..32 {
                    let high = if qh[l] & u2 != 0 { 16 } else { 0 };
                    out[y] = d2 * f32::from((ql[q + l] >> 4) + high) - m2;
                    y += 1;
                }
                q += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        // ql[128], qh[64], int8 scales[16], d. Two 128-value halves interleave
        // four 32-value groups per iteration.
        QuantFormat::Q6K => {
            let d = half(block, 208);
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = &block[192..208];
            let mut y = 0;
            let mut ql_off = 0;
            let mut qh_off = 0;
            let mut sc_off = 0;
            for _ in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = i32::from((ql[ql_off + l] & 0xF) | (((qh[qh_off + l]) & 3) << 4)) - 32;
                    let q2 =
                        i32::from((ql[ql_off + 32 + l] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4))
                            - 32;
                    let q3 =
                        i32::from((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32;
                    let q4 =
                        i32::from((ql[ql_off + 32 + l] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4))
                            - 32;
                    let s = |index: usize| f32::from(i16::from(scales[sc_off + index] as i8));
                    out[y + l] = d * s(is) * (q1 as f32);
                    out[y + 32 + l] = d * s(is + 2) * (q2 as f32);
                    out[y + 64 + l] = d * s(is + 4) * (q3 as f32);
                    out[y + 96 + l] = d * s(is + 6) * (q4 as f32);
                }
                y += 128;
                ql_off += 64;
                qh_off += 32;
                sc_off += 8;
            }
        }
    }
    debug_assert!(format.block_elements() <= MAX_BLOCK_ELEMENTS);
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
            } else if format
                .scale_offsets()
                .iter()
                .any(|&offset| !half(block, offset).is_finite())
            {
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
        let elements = self.format.block_elements();
        for (block, output) in data
            .chunks_exact(self.format.block_bytes())
            .zip(out.chunks_exact_mut(elements))
        {
            let mut values = [0.; MAX_BLOCK_ELEMENTS];
            decode(self.format, block, &mut values);
            output.copy_from_slice(&values[..elements]);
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
        let elements = self.format.block_elements();
        for (block, activation) in data
            .chunks_exact(self.format.block_bytes())
            .zip(input.chunks_exact(elements))
        {
            let mut values = [0.; MAX_BLOCK_ELEMENTS];
            decode(self.format, block, &mut values);
            for j in 0..elements {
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
    /// Payload remains compressed; at most one decoded block (256 values for
    /// K-quant super-blocks) on the stack.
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
