use rci_quant::{OwnedQuantMatrix, QuantError, QuantFormat, QuantMatrix, bf16_to_f32};
const FORMAT: QuantFormat = QuantFormat::BF16;
const REFERENCE: &[u8] = include_bytes!("fixtures/bf16.decoded.bin");
fn reference(bits: u16) -> f32 {
    let offset = usize::from(bits) * 4;
    f32::from_le_bytes(REFERENCE[offset..offset + 4].try_into().unwrap())
}
#[test]
fn all_encodings_match_pinned_c_reference_bit_for_bit() {
    assert_eq!(REFERENCE.len(), 65536 * 4);
    for bits in 0..=u16::MAX {
        assert_eq!(
            bf16_to_f32(bits).to_bits(),
            reference(bits).to_bits(),
            "{bits:04x}"
        );
    }
    assert_eq!(FORMAT.gguf_type_id(), 30);
    assert_eq!(QuantFormat::from_gguf_type_id(30), Ok(FORMAT));
    assert_eq!(FORMAT.block_elements(), 1);
    assert_eq!(FORMAT.block_bytes(), 2);
    assert_eq!(FORMAT.row_bytes(3), Ok(6));
    assert_eq!(FORMAT.row_bytes(usize::MAX), Err(QuantError::Overflow));
}
#[test]
fn every_finite_encoding_is_accepted_and_every_nonfinite_encoding_is_rejected() {
    let mut finite = 0;
    for bits in 0..=u16::MAX {
        let data = bits.to_le_bytes();
        let result = QuantMatrix::new(FORMAT, 1, 1, &data);
        if reference(bits).is_finite() {
            let matrix = result.unwrap();
            let mut out = [1.];
            matrix.decode_row(0, &mut out).unwrap();
            assert_eq!(out[0].to_bits(), reference(bits).to_bits());
            finite += 1;
        } else {
            assert!(matches!(
                result,
                Err(QuantError::NonFiniteWeight { element: 0 })
            ));
        }
    }
    assert_eq!(finite, 65280);
}
fn data() -> (Vec<u8>, Vec<f32>) {
    let bits: [u16; 15] = [
        0x3f80, 0xbf00, 0x0001, 0x8000, 0x4000, 0x3e80, 0x8080, 0xc040, 0x3f01, 0x0000, 0x3d12,
        0xbeab, 0x3f7f, 0x3c80, 0x4080,
    ];
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.into_iter().map(reference).collect(),
    )
}
#[test]
fn odd_width_fused_compute_and_repeated_embeddings_match_reference() {
    let (bytes, expanded) = data();
    let matrix = QuantMatrix::new(FORMAT, 3, 5, &bytes).unwrap();
    let input: Vec<f32> = (0..20).map(|i| (i as f32 - 11.) / 16.).collect();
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
    for (t, row) in [2, 0, 2].into_iter().enumerate() {
        for col in 0..5 {
            assert_eq!(
                embeddings[t * 5 + col].to_bits(),
                expanded[row * 5 + col].to_bits()
            );
        }
    }
    assert!(matrix.dot_row(0, &[f32::NAN; 5]).unwrap().is_nan());
}
#[test]
fn invalid_lengths_indices_overflow_and_late_tokens_do_not_write_outputs() {
    let (bytes, _) = data();
    let matrix = QuantMatrix::new(FORMAT, 3, 5, &bytes).unwrap();
    let mut out = [99.; 15];
    assert!(matrix.decode_row(3, &mut out[..5]).is_err());
    assert!(matrix.decode_row(0, &mut out[..4]).is_err());
    assert!(matrix.embedding(&[0, 2, 3], &mut out).is_err());
    assert!(matrix.embedding(&[0, 2], &mut out).is_err());
    assert!(matrix.gemv(&[0.; 4], &mut out[..3]).is_err());
    assert!(matrix.gemv(&[0.; 5], &mut out[..2]).is_err());
    assert!(matrix.gemm(2, &[0.; 10], &mut out[..5]).is_err());
    assert!(matrix.gemm(usize::MAX, &[], &mut out).is_err());
    assert_eq!(out, [99.; 15]);
    assert!(QuantMatrix::new(FORMAT, 3, 5, &bytes[..29]).is_err());
    assert!(QuantMatrix::new(FORMAT, usize::MAX, 2, &[]).is_err());
    let mut invalid = bytes;
    invalid[28..].copy_from_slice(&0xff81u16.to_le_bytes());
    assert!(matches!(
        QuantMatrix::new(FORMAT, 3, 5, &invalid),
        Err(QuantError::NonFiniteWeight { element: 14 })
    ));
}
#[test]
fn empty_shapes_and_owned_allocation_budget_are_explicit() {
    let matrix = QuantMatrix::new(FORMAT, 3, 0, &[]).unwrap();
    let mut out = [99.; 6];
    matrix.gemm(2, &[], &mut out).unwrap();
    assert_eq!(out, [0.; 6]);
    matrix.decode_row(2, &mut []).unwrap();
    matrix.embedding(&[2, 0], &mut []).unwrap();
    assert!(matrix.embedding(&[3], &mut []).is_err());
    QuantMatrix::new(FORMAT, 0, 5, &[])
        .unwrap()
        .gemm(2, &[0.; 10], &mut [])
        .unwrap();
    let (bytes, _) = data();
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
        OwnedQuantMatrix::from_vec(FORMAT, 3, 5, allocated, 30),
        Err(QuantError::BudgetExceeded)
    ));
}
