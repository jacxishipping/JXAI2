use rci_quant::{
    QuantError, QuantFormat, QuantMatrix,
    optimized::{QuantBackend, QuantExecutor},
};
fn fixtures() -> [(QuantFormat, &'static [u8]); 2] {
    [
        (
            QuantFormat::Q4_0,
            include_bytes!("fixtures/q4_0.blocks.bin"),
        ),
        (
            QuantFormat::Q8_0,
            include_bytes!("fixtures/q8_0.blocks.bin"),
        ),
    ]
}
#[test]
fn lane_compute_matches_scalar_with_documented_tolerance() {
    for (format, bytes) in fixtures() {
        let matrix = QuantMatrix::new(format, 4, 64, bytes).unwrap();
        for executor in [QuantExecutor::new(), QuantExecutor::scalar()] {
            for seed in 0..20 {
                let input: Vec<_> = (0..5 * 64)
                    .map(|i| ((i * 13 + seed * 7) % 101) as f32 / 17. - 3.)
                    .collect();
                let mut expected = [0.; 20];
                let mut actual = [99.; 20];
                matrix.gemm(5, &input, &mut expected).unwrap();
                executor.gemm(&matrix, 5, &input, &mut actual).unwrap();
                let mut tiled = [0.; 20];
                executor.gemm_tiled(&matrix, 5, &input, &mut tiled).unwrap();
                assert_eq!(actual.map(f32::to_bits), tiled.map(f32::to_bits));
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() <= 2e-5 * b.abs().max(1.), "{a} != {b}");
                }
                let mut gemv = [0.; 4];
                executor.gemv(&matrix, &input[..64], &mut gemv).unwrap();
                for (row, &b) in expected.iter().take(4).enumerate() {
                    let a = executor.dot_row(&matrix, row, &input[..64]).unwrap();
                    assert!((a - b).abs() <= 2e-5 * b.abs().max(1.));
                    assert!((gemv[row] - b).abs() <= 2e-5 * b.abs().max(1.));
                }
            }
            for value in [0., -0., f32::MAX, f32::INFINITY, f32::NAN] {
                for row in 0..4 {
                    let input = [value; 64];
                    let a = executor.dot_row(&matrix, row, &input).unwrap();
                    let b = matrix.dot_row(row, &input).unwrap();
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                }
            }
        }
    }
}
#[test]
fn validation_precedes_writes_and_zero_reductions_are_valid() {
    let executor = QuantExecutor::new();
    let bytes = include_bytes!("fixtures/q4_0.blocks.bin");
    let matrix = QuantMatrix::new(QuantFormat::Q4_0, 4, 64, bytes).unwrap();
    let mut out = [99.; 4];
    assert!(executor.gemv(&matrix, &[0.; 63], &mut out).is_err());
    assert_eq!(out, [99.; 4]);
    assert!(executor.gemm(&matrix, usize::MAX, &[], &mut out).is_err());
    assert_eq!(out, [99.; 4]);
    assert!(matches!(
        executor.dot_row(&matrix, 4, &[0.; 64]),
        Err(QuantError::Index)
    ));
    executor.gemm(&matrix, 0, &[], &mut []).unwrap();
    let zero = QuantMatrix::new(QuantFormat::Q4_0, 4, 0, &[]).unwrap();
    executor.gemv(&zero, &[], &mut out).unwrap();
    executor.gemm_tiled(&zero, 4, &[], &mut [99.; 16]).unwrap();
    assert_eq!(out, [0.; 4]);
    for tokens in [0, 1, 3, 4, 5, 8, 9] {
        let input = vec![0.125; tokens * 64];
        let mut expected = vec![0.; tokens * 4];
        let mut actual = expected.clone();
        executor
            .gemm(&matrix, tokens, &input, &mut expected)
            .unwrap();
        executor
            .gemm_tiled(&matrix, tokens, &input, &mut actual)
            .unwrap();
        assert_eq!(actual, expected);
        if tokens > 0 {
            let mut exceptional = input.clone();
            exceptional[0] = f32::MAX;
            executor
                .gemm(&matrix, tokens, &exceptional, &mut expected)
                .unwrap();
            executor
                .gemm_tiled(&matrix, tokens, &exceptional, &mut actual)
                .unwrap();
            for (a, b) in actual.iter().zip(&expected) {
                assert!(
                    a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= 2e-5 * b.abs().max(1.)
                );
            }
        }
    }
    assert!(
        executor
            .gemm_tiled(&matrix, 4, &[0.; 255], &mut [99.; 16])
            .is_err()
    );
    let bf16 = QuantMatrix::new(QuantFormat::BF16, 1, 1, &[128, 63]).unwrap();
    assert_eq!(executor.backend(&bf16), QuantBackend::Scalar);
    assert_eq!(executor.dot_row(&bf16, 0, &[3.]).unwrap(), 3.);
}
