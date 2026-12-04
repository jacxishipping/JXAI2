use rci_quant::{QuantError, QuantFormat, QuantMatrix};
fn fixtures() -> [(QuantFormat, &'static [u8], &'static [u8]); 2] {
    [
        (
            QuantFormat::Q4_0,
            include_bytes!("fixtures/q4_0.blocks.bin"),
            include_bytes!("fixtures/q4_0.decoded.bin"),
        ),
        (
            QuantFormat::Q8_0,
            include_bytes!("fixtures/q8_0.blocks.bin"),
            include_bytes!("fixtures/q8_0.decoded.bin"),
        ),
    ]
}
#[test]
fn decoding_is_bit_exact_with_pinned_c_reference_including_signed_subnormal_scales() {
    for (format, bytes, reference) in fixtures() {
        let matrix = QuantMatrix::new(format, 4, 64, bytes).unwrap();
        assert_eq!(matrix.bytes().as_ptr(), bytes.as_ptr());
        for row in 0..4 {
            let mut output = [0.; 64];
            matrix.decode_row(row, &mut output).unwrap();
            for (i, value) in output.into_iter().enumerate() {
                let offset = (row * 64 + i) * 4;
                assert_eq!(
                    value.to_bits(),
                    u32::from_le_bytes(reference[offset..offset + 4].try_into().unwrap()),
                    "{format:?} row {row} index {i}"
                );
            }
        }
    }
}
#[test]
fn fused_dot_gemv_and_gemm_match_expanded_reference_without_owning_expansion() {
    for (format, bytes, reference) in fixtures() {
        let matrix = QuantMatrix::new(format, 4, 64, bytes).unwrap();
        let expanded: Vec<f32> = reference
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let inputs: Vec<f32> = (0..5 * 64)
            .map(|i| ((i * 7 % 31) as f32 - 15.) / 64.)
            .collect();
        let mut output = vec![99.; 20];
        matrix.gemm(5, &inputs, &mut output).unwrap();
        for t in 0..5 {
            let mut gemv = [99.; 4];
            matrix
                .gemv(&inputs[t * 64..(t + 1) * 64], &mut gemv)
                .unwrap();
            for row in 0..4 {
                let mut expected = 0f32;
                for k in 0..64 {
                    expected += inputs[t * 64 + k] * expanded[row * 64 + k];
                }
                assert_eq!(output[t * 4 + row], expected);
                assert_eq!(gemv[row], expected);
                assert_eq!(
                    matrix.dot_row(row, &inputs[t * 64..(t + 1) * 64]).unwrap(),
                    expected
                );
            }
        }
    }
}
#[test]
fn malformed_storage_and_nonfinite_scales_reject_during_construction() {
    for (format, bytes, _) in fixtures() {
        assert!(matches!(
            QuantMatrix::new(format, 4, 63, bytes),
            Err(QuantError::BlockWidth)
        ));
        assert!(matches!(
            QuantMatrix::new(format, 4, 64, &bytes[..bytes.len() - 1]),
            Err(QuantError::Length { .. })
        ));
        for scale in [0x7c00u16, 0xfc00, 0x7fff, 0x7c01] {
            let mut invalid = bytes.to_vec();
            let index = 3 * format.block_bytes();
            invalid[index..index + 2].copy_from_slice(&scale.to_le_bytes());
            assert!(matches!(
                QuantMatrix::new(format, 4, 64, &invalid),
                Err(QuantError::NonFiniteScale { block: 3 })
            ));
        }
        assert!(matches!(
            QuantMatrix::new(format, usize::MAX, 32, &[]),
            Err(QuantError::Overflow)
        ));
        assert!(matches!(
            QuantMatrix::new(format, usize::MAX / 32, 32, &[]),
            Err(QuantError::Length { .. }) | Err(QuantError::Overflow)
        ));
    }
    assert!(matches!(
        QuantFormat::from_gguf_type_id(3),
        Err(QuantError::UnsupportedType(3))
    ));
}
#[test]
fn invalid_compute_arguments_leave_caller_outputs_unchanged() {
    for (format, bytes, _) in fixtures() {
        let matrix = QuantMatrix::new(format, 4, 64, bytes).unwrap();
        let mut output = [99.; 64];
        assert!(matrix.decode_row(4, &mut output).is_err());
        assert_eq!(output, [99.; 64]);
        assert!(matrix.decode_row(0, &mut output[..63]).is_err());
        assert_eq!(output, [99.; 64]);
        assert!(matrix.gemv(&[0.; 63], &mut output[..4]).is_err());
        assert_eq!(output, [99.; 64]);
        assert!(matrix.gemv(&[0.; 64], &mut output[..3]).is_err());
        assert_eq!(output, [99.; 64]);
        assert!(matrix.gemm(2, &[0.; 128], &mut output[..7]).is_err());
        assert_eq!(output, [99.; 64]);
        assert!(matrix.gemm(usize::MAX, &[], &mut output).is_err());
        assert_eq!(output, [99.; 64]);
    }
}
#[test]
fn empty_dimensions_and_zero_reductions_have_explicit_behavior() {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        assert_eq!(format.block_elements(), 32);
        assert_eq!(
            QuantFormat::from_gguf_type_id(format.gguf_type_id()).unwrap(),
            format
        );
        let matrix = QuantMatrix::new(format, 3, 0, &[]).unwrap();
        let mut out = [99.; 6];
        matrix.gemm(2, &[], &mut out).unwrap();
        assert_eq!(out, [0.; 6]);
        let mut out = [99.; 3];
        matrix.gemv(&[], &mut out).unwrap();
        assert_eq!(out, [0.; 3]);
        matrix.decode_row(2, &mut []).unwrap();
        assert_eq!(matrix.dot_row(1, &[]).unwrap(), 0.);
        QuantMatrix::new(format, 0, 64, &[])
            .unwrap()
            .gemm(5, &[0.; 320], &mut [])
            .unwrap();
    }
}
