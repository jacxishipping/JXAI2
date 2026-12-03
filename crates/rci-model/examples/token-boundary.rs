use rci_model::{ArchitectureRegistry, DecoderDimensions, ModelMetadata};
use rci_tokenizer::{ByteTokenizer, EncodeOptions, Tokenizer};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tokenizer = ByteTokenizer::default();
    let metadata = ModelMetadata::new(
        "synthetic_decoder",
        DecoderDimensions {
            context_length: 128,
            embedding_length: 32,
            feed_forward_length: 64,
            block_count: 3,
            attention_heads: 4,
            kv_heads: 2,
        },
        tokenizer.vocabulary().clone(),
    )?;
    let ids = tokenizer.encode(
        "hello 🌍",
        EncodeOptions {
            add_bos: true,
            add_eos: true,
            max_tokens: 128,
        },
    )?;
    metadata.validate_tokens(&ids)?;
    println!(
        "validated {} synthetic byte IDs; head dimension {}, KV width {}",
        ids.len(),
        metadata.head_dimension(),
        metadata.kv_embedding_length()
    );
    println!(
        "execution support: {}",
        ArchitectureRegistry
            .require_execution_support(&metadata)
            .unwrap_err()
    );
    Ok(())
}
