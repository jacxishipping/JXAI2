//! Bit-exact K-quant parity against the pinned ggml dequantizers.
//!
//! `tests/fixtures/provenance.json` pins ggml revision
//! `59b716523f1ba73be12a9f0f51eb4c072b7fa523` and the library hash that produced
//! these blocks. Each fixture holds four super-blocks with scale/min pairs
//! covering zero, positive, negative and subnormal halves.
use rci_quant::{QuantError, QuantFormat, QuantMatrix};

fn fixtures() -> [(QuantFormat, &'static [u8], &'static [u8]); 5] {
    [
        (
            QuantFormat::Q2K,
            include_bytes!("fixtures/q2_k.blocks.bin"),
            include_bytes!("fixtures/q2_k.decoded.bin"),
        ),
        (
            QuantFormat::Q3K,
            include_bytes!("fixtures/q3_k.blocks.bin"),
            include_bytes!("fixtures/q3_k.decoded.bin"),
        ),
        (
            QuantFormat::Q4K,
            include_bytes!("fixtures/q4_k.blocks.bin"),
            include_bytes!("fixtures/q4_k.decoded.bin"),
        ),
        (
            QuantFormat::Q5K,
            include_bytes!("fixtures/q5_k.blocks.bin"),
            include_bytes!("fixtures/q5_k.decoded.bin"),
        ),
        (
            QuantFormat::Q6K,
            include_bytes!("fixtures/q6_k.blocks.bin"),
            include_bytes!("fixtures/q6_k.decoded.bin"),
        ),
    ]
}

fn expanded(reference: &[u8]) -> Vec<f32> {
    reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn descriptors_match_the_gguf_type_table() {
    for (id, format, bytes) in [
        (10, QuantFormat::Q2K, 84),
        (11, QuantFormat::Q3K, 110),
        (12, QuantFormat::Q4K, 144),
        (13, QuantFormat::Q5K, 176),
        (14, QuantFormat::Q6K, 210),
    ] {
        assert_eq!(QuantFormat::from_gguf_type_id(id), Ok(format));
        assert_eq!(format.gguf_type_id(), id);
        assert_eq!(format.block_elements(), 256);
        assert_eq!(format.block_bytes(), bytes);
        // A 256-element row is exactly one super-block; 128 is not admissible.
        assert_eq!(format.row_bytes(256).unwrap(), bytes);
        assert_eq!(format.row_bytes(2560).unwrap(), bytes * 10);
        assert!(matches!(format.row_bytes(128), Err(QuantError::BlockWidth)));
    }
}

#[test]
fn decoding_is_bit_exact_with_the_pinned_c_reference() {
    for (format, blocks, reference) in fixtures() {
        let expected = expanded(reference);
        assert_eq!(expected.len(), 4 * 256);
        // One row of four super-blocks, then the same bytes as four rows of one.
        for (rows, columns) in [(1, 1024), (4, 256)] {
            let matrix = QuantMatrix::new(format, rows, columns, blocks).unwrap();
            let mut output = vec![f32::NAN; rows * columns];
            for row in 0..rows {
                matrix
                    .decode_row(row, &mut output[row * columns..(row + 1) * columns])
                    .unwrap();
            }
            for (index, value) in output.into_iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    expected[index].to_bits(),
                    "{format:?} {rows}x{columns} element {index}"
                );
            }
        }
    }
}

#[test]
fn fused_dot_gemv_and_gemm_match_the_expanded_reference() {
    for (format, blocks, reference) in fixtures() {
        let matrix = QuantMatrix::new(format, 4, 256, blocks).unwrap();
        let expected = expanded(reference);
        let inputs: Vec<f32> = (0..3 * 256)
            .map(|i| ((i * 11 % 37) as f32 - 18.) / 32.)
            .collect();
        let mut output = vec![f32::NAN; 12];
        matrix.gemm(3, &inputs, &mut output).unwrap();
        for t in 0..3 {
            let mut gemv = [f32::NAN; 4];
            matrix
                .gemv(&inputs[t * 256..(t + 1) * 256], &mut gemv)
                .unwrap();
            for row in 0..4 {
                let mut expected_value = 0f32;
                for k in 0..256 {
                    expected_value += inputs[t * 256 + k] * expected[row * 256 + k];
                }
                assert_eq!(output[t * 4 + row], expected_value, "{format:?}");
                assert_eq!(gemv[row], expected_value, "{format:?}");
                assert_eq!(
                    matrix
                        .dot_row(row, &inputs[t * 256..(t + 1) * 256])
                        .unwrap(),
                    expected_value,
                    "{format:?}"
                );
            }
        }
        // Embedding rows reuse the same decode path without expansion.
        let mut embedded = [f32::NAN; 2 * 256];
        matrix.embedding(&[3, 1], &mut embedded).unwrap();
        assert_eq!(&embedded[..256], &expected[3 * 256..]);
        assert_eq!(&embedded[256..], &expected[256..2 * 256]);
    }
}

#[test]
fn nonfinite_superblock_scales_and_mins_reject_during_construction() {
    for (format, blocks, _) in fixtures() {
        let offsets: &[usize] = match format {
            QuantFormat::Q2K => &[80, 82],
            QuantFormat::Q3K => &[108],
            QuantFormat::Q4K | QuantFormat::Q5K => &[0, 2],
            QuantFormat::Q6K => &[208],
            _ => unreachable!(),
        };
        for &offset in offsets {
            for scale in [0x7c00u16, 0xfc00, 0x7fff] {
                let mut invalid = blocks.to_vec();
                let index = 2 * format.block_bytes() + offset;
                invalid[index..index + 2].copy_from_slice(&scale.to_le_bytes());
                assert!(
                    matches!(
                        QuantMatrix::new(format, 4, 256, &invalid),
                        Err(QuantError::NonFiniteScale { block: 2 })
                    ),
                    "{format:?} offset {offset} scale {scale:#06x}"
                );
            }
        }
        assert!(matches!(
            QuantMatrix::new(format, 4, 256, &blocks[..blocks.len() - 1]),
            Err(QuantError::Length { .. })
        ));
        assert!(matches!(
            QuantMatrix::new(format, 4, 256, &[]),
            Err(QuantError::Length { .. })
        ));
        let matrix = QuantMatrix::new(format, 4, 256, blocks).unwrap();
        let mut out = [99.; 4];
        assert!(matrix.decode_row(4, &mut out).is_err());
        assert_eq!(out, [99.; 4]);
        assert!(matrix.gemv(&[0.; 255], &mut out).is_err());
        assert_eq!(out, [99.; 4]);
    }
}

#[test]
fn unsupported_ids_are_still_rejected() {
    for id in [3u32, 9, 15, 16, 20, 29, 31, 40] {
        assert!(matches!(
            QuantFormat::from_gguf_type_id(id),
            Err(QuantError::UnsupportedType(_))
        ));
    }
}
