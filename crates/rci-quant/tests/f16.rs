use rci_quant::{OwnedQuantMatrix, QuantError, QuantFormat, QuantMatrix, f16_to_f32};
const FORMAT: QuantFormat = QuantFormat::F16;
fn data() -> (Vec<u8>, Vec<f32>) {
    // Hand-built patterns: +1.0, -1.0, 2.0, 0.0, 1.5, -0.25, 0.5, -4.0,
    // 0.333251953125, 65504.0, 2^-24, -2.0, 0.75, 3.0, -0.0.
    let bits: [u16; 15] = [
        0x3c00, 0xbc00, 0x4000, 0x0000, 0x3e00, 0xb400, 0x3800, 0xc400, 0x3555, 0x7bff, 0x0001,
        0xc000, 0x3a00, 0x4200, 0x8000,
    ];
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.into_iter().map(f16_to_f32).collect(),
    )
}
#[test]
fn f16_is_a_direct_half_width_scalar_format() {
    assert_eq!(FORMAT.gguf_type_id(), 1);
    assert_eq!(QuantFormat::from_gguf_type_id(1), Ok(FORMAT));
    assert_eq!(FORMAT.block_elements(), 1);
    assert_eq!(FORMAT.block_bytes(), 2);
    // Unpacked formats allow arbitrary widths, unlike 32-element Q4/Q8 blocks.
    assert_eq!(FORMAT.row_bytes(3), Ok(6));
    assert_eq!(FORMAT.row_bytes(1), Ok(2));
    assert_eq!(FORMAT.row_bytes(0), Ok(0));
    assert_eq!(FORMAT.row_bytes(usize::MAX), Err(QuantError::Overflow));
    for unsupported in [0, 3, 6, 9] {
        assert_eq!(
            QuantFormat::from_gguf_type_id(unsupported),
            Err(QuantError::UnsupportedType(unsupported))
        );
    }
    assert!(
        QuantError::UnsupportedType(9)
            .to_string()
            .contains("F16 (1)")
    );
}
#[test]
fn known_bit_patterns_widen_to_exact_f32_values() {
    for (bits, value) in [
        (0x0000, 0.0f32),
        (0x8000, -0.0),
        (0x3c00, 1.0),
        (0xbc00, -1.0),
        (0xc000, -2.0),
        (0x4000, 2.0),
        (0x4200, 3.0),
        (0x3bff, 0.999_511_7),
        (0x3555, 0.333_251_95),
        (0x0001, 5.9604645e-8),
        (0x03ff, 6.097555e-5),
        (0x0400, 6.1035156e-5),
        (0x7bff, 65504.0),
    ] {
        assert_eq!(f16_to_f32(bits).to_bits(), value.to_bits(), "{bits:04x}");
    }
    // The subnormal boundary is exactly `1023 * 2^-24` and `2^-14`.
    assert_eq!(
        f16_to_f32(0x03ff).to_bits(),
        ((1023f32) / 16_777_216.0).to_bits()
    );
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!(f16_to_f32(0x7fff).is_nan());
    assert!(f16_to_f32(0xfe00).is_nan());
}
#[test]
fn every_positive_finite_encoding_increases_monotonically() {
    let mut previous = f16_to_f32(0);
    assert_eq!(previous, 0.0);
    for bits in 1..0x7c00u16 {
        let value = f16_to_f32(bits);
        assert!(value.is_finite(), "{bits:04x}");
        assert!(
            value > previous,
            "{bits:04x} decoded to {value}, not above {previous}"
        );
        previous = value;
    }
    assert_eq!(previous, 65504.0);
}
#[test]
fn odd_width_rows_decode_and_compute_exactly() {
    let (bytes, expanded) = data();
    let matrix = QuantMatrix::new(FORMAT, 3, 5, &bytes).unwrap();
    assert_eq!(matrix.format(), FORMAT);
    assert_eq!((matrix.rows(), matrix.columns()), (3, 5));
    assert_eq!(matrix.bytes(), bytes.as_slice());
    for row in 0..3 {
        let mut out = [99.; 5];
        matrix.decode_row(row, &mut out).unwrap();
        for col in 0..5 {
            assert_eq!(out[col].to_bits(), expanded[row * 5 + col].to_bits());
        }
    }
    let input: Vec<f32> = (0..20).map(|i| (i as f32 - 9.5) / 8.).collect();
    let mut output = [99.; 12];
    matrix.gemm(4, &input, &mut output).unwrap();
    for t in 0..4 {
        let x = &input[t * 5..t * 5 + 5];
        let mut gemv = [99.; 3];
        matrix.gemv(x, &mut gemv).unwrap();
        for row in 0..3 {
            let mut expected = 0f32;
            for col in 0..5 {
                expected += expanded[row * 5 + col] * x[col];
            }
            assert_eq!(output[t * 3 + row].to_bits(), expected.to_bits());
            assert_eq!(gemv[row].to_bits(), expected.to_bits());
            assert_eq!(
                matrix.dot_row(row, x).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }
    let mut embeddings = [99.; 15];
    matrix.embedding(&[2, 0, 2], &mut embeddings).unwrap();
    for (t, row) in [2usize, 0, 2].into_iter().enumerate() {
        for col in 0..5 {
            assert_eq!(
                embeddings[t * 5 + col].to_bits(),
                expanded[row * 5 + col].to_bits()
            );
        }
    }
    // Stored values and inputs stay finite, so IEEE propagation is unchanged.
    assert!(matrix.dot_row(0, &[f32::NAN; 5]).unwrap().is_nan());
}
#[test]
fn corrupt_payloads_shapes_and_indices_fail_before_writing() {
    let (bytes, _) = data();
    let matrix = QuantMatrix::new(FORMAT, 3, 5, &bytes).unwrap();
    let mut out = [99.; 15];
    assert!(matches!(
        matrix.decode_row(3, &mut out[..5]),
        Err(QuantError::Index)
    ));
    assert!(matches!(
        matrix.decode_row(0, &mut out[..4]),
        Err(QuantError::Length { .. })
    ));
    assert!(matrix.embedding(&[0, 2, 3], &mut out).is_err());
    assert!(matrix.embedding(&[0, 2], &mut out).is_err());
    assert!(matrix.gemv(&[0.; 4], &mut out[..3]).is_err());
    assert!(matrix.gemv(&[0.; 5], &mut out[..2]).is_err());
    assert!(matrix.gemm(2, &[0.; 10], &mut out[..5]).is_err());
    assert!(matrix.gemm(usize::MAX, &[], &mut out).is_err());
    assert_eq!(out, [99.; 15]);
    // Odd byte, short and long payloads are rejected exactly.
    assert!(QuantMatrix::new(FORMAT, 3, 5, &bytes[..29]).is_err());
    let mut long = bytes.clone();
    long.push(0);
    assert!(matches!(
        QuantMatrix::new(FORMAT, 3, 5, &long),
        Err(QuantError::Length { .. })
    ));
    assert!(matches!(
        QuantMatrix::new(FORMAT, usize::MAX, 2, &[]),
        Err(QuantError::Overflow)
    ));
}
#[test]
fn nonfinite_encodings_are_rejected_at_their_element_index() {
    for (bits, element) in [(0x7c00u16, 0usize), (0xfc00, 1), (0x7e00, 2), (0xfe01, 3)] {
        let mut payload = vec![0u8; 10 * 2];
        let offset = element * 2;
        payload[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        assert!(matches!(
            QuantMatrix::new(FORMAT, 2, 5, &payload),
            Err(QuantError::NonFiniteWeight { element: found }) if found == element
        ));
    }
}
#[test]
fn empty_shapes_budgets_and_row_strides_are_explicit() {
    let zero = QuantMatrix::new(FORMAT, 3, 0, &[]).unwrap();
    let mut out = [99.; 6];
    zero.gemm(2, &[], &mut out).unwrap();
    assert_eq!(out, [0.; 6]);
    zero.decode_row(2, &mut []).unwrap();
    zero.embedding(&[2, 0], &mut []).unwrap();
    assert!(zero.embedding(&[3], &mut []).is_err());
    QuantMatrix::new(FORMAT, 0, 5, &[])
        .unwrap()
        .gemm(2, &[0.; 10], &mut [])
        .unwrap();
    let (bytes, _) = data();
    // A row offset in the middle of the payload decodes the expected values.
    let padded: Vec<u8> = bytes[10..]
        .iter()
        .copied()
        .chain(bytes[..10].iter().copied())
        .collect();
    let shifted = QuantMatrix::new(FORMAT, 3, 5, &padded).unwrap();
    let mut row = [99.; 5];
    shifted.decode_row(2, &mut row).unwrap();
    assert_eq!(row[0].to_bits(), f16_to_f32(0x3c00).to_bits());
    let mut allocated = Vec::with_capacity(100);
    allocated.extend_from_slice(&bytes);
    let pointer = allocated.as_ptr();
    let capacity = allocated.capacity() as u64;
    let owned = OwnedQuantMatrix::from_vec(FORMAT, 3, 5, allocated, capacity).unwrap();
    assert_eq!(owned.view().bytes().as_ptr(), pointer);
    assert_eq!(owned.allocation_bytes(), capacity);
    let mut allocated = Vec::with_capacity(100);
    allocated.extend(bytes);
    assert!(matches!(
        OwnedQuantMatrix::from_vec(FORMAT, 3, 5, allocated, 29),
        Err(QuantError::BudgetExceeded)
    ));
}
