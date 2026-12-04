#[path = "support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2])?;
    let expected = fixture
        .plan
        .execute_with_tokens(&fixture.inputs, &fixture.tokens, &KernelRegistry::new())?
        .output(1)
        .unwrap()
        .as_slice()
        .to_vec();
    let cfg = DecoderConfig {
        vocabulary: 7,
        heads: 2,
        kv_heads: 1,
        head_width: 2,
        hidden_width: 6,
        layers: 2,
        context: 32,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., 32, RopeLayout::SplitHalf)?,
    };
    let budget = 1024 * 1024;
    let weights = DecoderWeights::new(cfg, fixture.inputs, budget)?;
    let mut decoder = IncrementalDecoder::new(weights, budget)?;
    let mut logits = Vec::new();
    for ids in [&[1][..], &[4, 2][..]] {
        let output = decoder.step(ids)?;
        println!(
            "Chunk at {}: logits {:?}, conservative payload {} bytes",
            output.start_position,
            output.logits.metadata().shape().dimensions(),
            output.conservative_payload_bytes
        );
        logits.extend_from_slice(output.logits.as_slice());
    }
    assert_eq!(logits, expected);
    println!(
        "Full-sequence parity; cached tokens: {}; persistent payload: {} bytes",
        decoder.len(),
        decoder.retained_payload_bytes()
    );
    decoder.reset()?;
    assert!(decoder.is_empty());
    let mut generation = GreedyGenerator::new(
        &mut decoder,
        &[1, 4, 2],
        GenerationConfig {
            max_new_tokens: 6,
            stop_token: None,
        },
    )?;
    let mut generated = Vec::new();
    while let Some(token) = generation.next_token()? {
        generated.push(token);
    }
    println!(
        "Synthetic greedy IDs: {:?}; stop: {:?}; cached tokens: {}",
        generated,
        generation.stop_reason(),
        generation.cached_tokens()
    );
    Ok(())
}
