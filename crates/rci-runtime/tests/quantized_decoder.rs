#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_quant::{OwnedQuantMatrix, QuantFormat, QuantMatrix};
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{
        DecoderConfig, DecoderError, DecoderWeight, DecoderWeights, IncrementalDecoder,
        QuantizedOperation,
    },
};
use rci_tensor::{OwnedTensor, TensorShape};
const BUDGET: u64 = 8 * 1024 * 1024;
fn config() -> DecoderConfig {
    DecoderConfig {
        vocabulary: 7,
        heads: 8,
        kv_heads: 4,
        head_width: 4,
        hidden_width: 64,
        layers: 2,
        context: 32,
        epsilon: 1e-5,
        rope: RopeConfig::new(4, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    }
}
fn weights(format: QuantFormat, mixed: bool) -> (DecoderWeights, DecoderWeights) {
    let cfg = config();
    let fixture = transformer::fixture(8, 4, 4, 64, 2, vec![1]).unwrap();
    let mut compressed = Vec::new();
    let mut expanded = Vec::new();
    for (index, tensor) in fixture.inputs.into_iter().enumerate() {
        let dims = tensor.metadata().shape().dimensions().to_vec();
        if dims.len() == 1 || (mixed && index % 3 == 0) {
            expanded.push(
                OwnedTensor::from_vec(
                    TensorShape::new(&dims).unwrap(),
                    tensor.as_slice().to_vec(),
                    BUDGET,
                )
                .unwrap(),
            );
            compressed.push(DecoderWeight::F32(tensor));
            continue;
        }
        let (rows, cols) = if index == 0 {
            (dims[0], dims[1])
        } else {
            (dims[1], dims[0])
        };
        let mut bytes = vec![0; rows * format.row_bytes(cols).unwrap()];
        if format == QuantFormat::BF16 {
            for row in 0..rows {
                for col in 0..cols {
                    let offset = if index == 0 {
                        row * cols + col
                    } else {
                        col * rows + row
                    };
                    let bits = (tensor.as_slice()[offset].to_bits() >> 16) as u16;
                    let target = (row * cols + col) * 2;
                    bytes[target..target + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        } else {
            for (block_index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
                block[..2].copy_from_slice(&0x2400u16.to_le_bytes()); // exact scale 1/64
                for (i, code) in block[2..].iter_mut().enumerate() {
                    *code = match format {
                        QuantFormat::BF16 => unreachable!("Q4/Q8 fixture"),
                        QuantFormat::Q4_0 => ((i + block_index * 3 + index) % 256) as u8,
                        QuantFormat::Q8_0 => {
                            ((i as i32 * 7 + block_index as i32 + index as i32) % 23 - 11) as i8
                                as u8
                        }
                    };
                }
            }
        }
        let q = QuantMatrix::new(format, rows, cols, &bytes).unwrap();
        let mut data = vec![0.; rows * cols];
        let mut row = vec![0.; cols];
        for r in 0..rows {
            q.decode_row(r, &mut row).unwrap();
            for (c, &value) in row.iter().enumerate() {
                let offset = if index == 0 {
                    r * cols + c
                } else {
                    c * rows + r
                };
                data[offset] = value;
            }
        }
        expanded
            .push(OwnedTensor::from_vec(TensorShape::new(&dims).unwrap(), data, BUDGET).unwrap());
        compressed.push(DecoderWeight::Quantized(
            OwnedQuantMatrix::from_vec(format, rows, cols, bytes, BUDGET).unwrap(),
        ));
    }
    (
        DecoderWeights::from_mixed(cfg, compressed, BUDGET).unwrap(),
        DecoderWeights::new(cfg, expanded, BUDGET).unwrap(),
    )
}
#[test]
fn compressed_embeddings_and_all_projections_match_expanded_decoder_across_chunks() {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0, QuantFormat::BF16] {
        for mixed in [false, true] {
            for chunks in [vec![5], vec![1; 5], vec![2, 3]] {
                let (compressed, expanded) = weights(format, mixed);
                assert!(compressed.retained_payload_bytes() < expanded.retained_payload_bytes());
                let retained = compressed.retained_payload_bytes();
                let mut actual = IncrementalDecoder::new(compressed, BUDGET).unwrap();
                let mut expected = IncrementalDecoder::new(expanded, BUDGET).unwrap();
                let ids = [1, 4, 2, 6, 0];
                let mut offset = 0;
                for chunk in chunks {
                    let a = actual.step(&ids[offset..offset + chunk]).unwrap();
                    let b = expected.step(&ids[offset..offset + chunk]).unwrap();
                    assert_eq!(a.reports.len() + a.quantized_reports.len(), b.reports.len());
                    assert!(b.quantized_reports.is_empty());
                    assert!(!a.quantized_reports.is_empty());
                    assert!(
                        a.quantized_reports
                            .iter()
                            .all(|r| r.format == format && r.tokens == chunk)
                    );
                    if !mixed {
                        assert_eq!(a.quantized_reports.len(), 16);
                        assert_eq!(
                            a.quantized_reports[0].operation,
                            QuantizedOperation::Embedding
                        );
                    }
                    for (a, b) in a.logits.as_slice().iter().zip(b.logits.as_slice()) {
                        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{a} != {b}");
                    }
                    offset += chunk;
                }
                assert!(actual.retained_payload_bytes() >= retained);
                assert!(actual.step(&[2, 7]).is_err());
                assert_eq!(actual.len(), 5);
                actual.reset().unwrap();
                expected.reset().unwrap();
                assert_eq!(
                    actual.step(&ids).unwrap().logits.as_slice(),
                    expected.step(&ids).unwrap().logits.as_slice()
                );
            }
        }
    }
}
#[test]
fn compressed_payload_admission_is_enforced_before_cache_allocation() {
    let (weights, _) = weights(QuantFormat::Q4_0, false);
    let payload = weights.retained_payload_bytes();
    assert!(matches!(
        IncrementalDecoder::new(weights, payload - 1),
        Err(DecoderError::BudgetExceeded)
    ));
}

#[test]
fn compressed_weights_execute_with_block_staging_and_identify_both_direct_paths() {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0, QuantFormat::BF16] {
        for mixed in [false, true] {
            let (compressed, expanded) = weights(format, mixed);
            let mut actual = IncrementalDecoder::new_with_blocks(compressed, BUDGET, 3).unwrap();
            let mut expected = IncrementalDecoder::new_with_attention(
                expanded,
                BUDGET,
                rci_runtime::decoder::AttentionBackend::Online,
            )
            .unwrap();
            for ids in [&[1, 4][..], &[2, 6, 0][..]] {
                let a = actual.step(ids).unwrap();
                let b = expected.step(ids).unwrap();
                assert_eq!(
                    a.reports.len() + a.quantized_reports.len() + a.block_attention_reports.len(),
                    b.reports.len()
                );
                assert_eq!(a.block_attention_reports.len(), 2);
                assert!(!a.quantized_reports.is_empty());
                for (a, b) in a.logits.as_slice().iter().zip(b.logits.as_slice()) {
                    assert!((a - b).abs() <= 3e-5 * (1. + b.abs()));
                }
            }
            assert_eq!(
                actual.block_cache_stats().unwrap().unwrap().reserved_blocks,
                0
            );
        }
    }
}

#[test]
fn compressed_weight_payload_is_shared_between_independent_decoders() {
    use std::sync::Arc;
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0, QuantFormat::BF16] {
        for mixed in [false, true] {
            let (compressed, _) = weights(format, mixed);
            let shared = Arc::new(compressed);
            let mut first = IncrementalDecoder::new_shared(shared.clone(), BUDGET).unwrap();
            let mut second =
                IncrementalDecoder::new_shared_with_blocks(shared.clone(), BUDGET, 3).unwrap();
            assert!(Arc::ptr_eq(
                &first.shared_weights(),
                &second.shared_weights()
            ));
            assert_eq!(Arc::strong_count(&shared), 3);
            let expected = first.step(&[1, 4, 2]).unwrap();
            let actual = second.step(&[1, 4, 2]).unwrap();
            for (a, b) in actual
                .logits
                .as_slice()
                .iter()
                .zip(expected.logits.as_slice())
            {
                assert!((a - b).abs() <= 3e-5 * (1. + b.abs()));
            }
            first.reset().unwrap();
            drop(first);
            drop(shared);
            assert_eq!(second.len(), 3);
            assert!(!second.step(&[6]).unwrap().quantized_reports.is_empty());
        }
    }
}

#[test]
fn explicit_quantized_policies_preserve_default_and_match_scalar_sequences() {
    use rci_runtime::decoder::QuantizedExecution;
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0, QuantFormat::BF16] {
        for policy in [QuantizedExecution::Simd, QuantizedExecution::TiledSimd] {
            let (compressed, _) = weights(format, true);
            let shared = std::sync::Arc::new(compressed);
            let mut reference = IncrementalDecoder::new_shared(shared.clone(), BUDGET).unwrap();
            assert_eq!(reference.quantized_execution(), QuantizedExecution::Scalar);
            let mut actual = IncrementalDecoder::new_shared(shared, BUDGET)
                .unwrap()
                .with_quantized_execution(policy)
                .unwrap();
            assert_eq!(actual.quantized_execution(), policy);
            for ids in [&[1, 2, 3, 4, 5][..], &[2][..], &[3, 4, 1][..]] {
                let a = actual.step(ids).unwrap();
                let b = reference.step(ids).unwrap();
                for (a, b) in a.logits.as_slice().iter().zip(b.logits.as_slice()) {
                    assert!(
                        (a - b).abs() <= 2e-4 * b.abs().max(1.),
                        "{format:?} {policy:?}: {a} != {b}"
                    );
                }
                assert_eq!(actual.len(), reference.len());
            }
            assert!(
                actual
                    .with_quantized_execution(QuantizedExecution::Scalar)
                    .is_err()
            );
        }
    }
}
