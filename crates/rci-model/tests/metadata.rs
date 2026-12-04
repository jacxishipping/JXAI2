use rci_model::{ArchitectureRegistry, DecoderDimensions, ModelError, ModelMetadata};
use rci_tokenizer::{
    ByteTokenizer, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError, Vocabulary,
};
fn dims() -> DecoderDimensions {
    DecoderDimensions {
        context_length: 128,
        embedding_length: 32,
        feed_forward_length: 64,
        block_count: 3,
        attention_heads: 4,
        kv_heads: 2,
    }
}
fn vocab() -> Vocabulary {
    Vocabulary::new(258, SpecialTokens::default()).unwrap()
}
#[test]
fn derived_head_dimensions_cover_mha_gqa_and_single_kv_head() {
    for (heads, kv) in [(1, 1), (4, 4), (4, 2), (4, 1), (8, 2)] {
        let dimensions = DecoderDimensions {
            attention_heads: heads,
            kv_heads: kv,
            ..dims()
        };
        let metadata = ModelMetadata::new("synthetic_decoder", dimensions, vocab()).unwrap();
        assert_eq!(metadata.head_dimension(), 32 / heads);
        assert_eq!(metadata.kv_embedding_length(), 32 / heads * kv);
        assert_eq!(metadata.dimensions(), dimensions);
        assert_eq!(metadata.architecture(), "synthetic_decoder");
        assert_eq!(metadata.vocabulary().size(), 258);
    }
}
#[test]
fn malformed_identifiers_dimensions_and_head_relationships_fail() {
    for name in ["", "LLAMA", "a.b", "a/b", "héllo", &"a".repeat(65)] {
        assert!(matches!(
            ModelMetadata::new(name, dims(), vocab()),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    for field in 0..6 {
        let mut d = dims();
        match field {
            0 => d.context_length = 0,
            1 => d.embedding_length = 0,
            2 => d.feed_forward_length = 0,
            3 => d.block_count = 0,
            4 => d.attention_heads = 0,
            _ => d.kv_heads = 0,
        }
        assert!(matches!(
            ModelMetadata::new("synthetic", d, vocab()),
            Err(ModelError::InvalidDimensions(_))
        ));
    }
    for (heads, kv) in [(3, 1), (4, 3), (4, 8)] {
        assert!(
            ModelMetadata::new(
                "synthetic",
                DecoderDimensions {
                    attention_heads: heads,
                    kv_heads: kv,
                    ..dims()
                },
                vocab()
            )
            .is_err()
        );
    }
}
#[test]
fn derived_products_overflow_before_any_weight_allocation() {
    let d = DecoderDimensions {
        embedding_length: usize::MAX,
        attention_heads: 1,
        kv_heads: 1,
        ..dims()
    };
    assert!(matches!(
        ModelMetadata::new("synthetic", d, vocab()),
        Err(ModelError::ArithmeticOverflow)
    ));
    let d = DecoderDimensions {
        context_length: usize::MAX,
        ..dims()
    };
    assert!(matches!(
        ModelMetadata::new("synthetic", d, vocab()),
        Err(ModelError::ArithmeticOverflow)
    ));
}
#[test]
fn tokenizer_output_is_checked_against_model_vocabulary_and_context() {
    let tokenizer = ByteTokenizer::default();
    let metadata = ModelMetadata::new(
        "synthetic",
        DecoderDimensions {
            context_length: 4,
            ..dims()
        },
        tokenizer.vocabulary().clone(),
    )
    .unwrap();
    let ids = tokenizer
        .encode(
            "hi",
            EncodeOptions {
                add_bos: true,
                add_eos: true,
                max_tokens: 4,
            },
        )
        .unwrap();
    metadata.validate_tokens(&ids).unwrap();
    metadata.validate_tokens(&[]).unwrap();
    assert!(matches!(
        metadata.validate_tokens(&[TokenId(258)]),
        Err(ModelError::Tokenizer(TokenizerError::InvalidToken { .. }))
    ));
    assert!(matches!(
        metadata.validate_tokens(&[TokenId(0); 5]),
        Err(ModelError::Tokenizer(TokenizerError::TokenLimit { .. }))
    ));
    let other = ModelMetadata::new(
        "synthetic",
        dims(),
        Vocabulary::new(2, SpecialTokens::default()).unwrap(),
    )
    .unwrap();
    assert!(other.validate_tokens(&ids).is_err());
}
#[test]
fn registry_availability_does_not_validate_a_checkpoint() {
    let registry = ArchitectureRegistry;
    assert_eq!(
        registry.supported_architectures(),
        &["llama", "qwen2", "mistral_swa", "gemma3"]
    );
    for name in registry.supported_architectures() {
        let metadata = ModelMetadata::new(name, dims(), vocab()).unwrap();
        registry.require_execution_support(&metadata).unwrap();
    }
    for name in ["synthetic_decoder", "unknown", "mistral", "gemma2"] {
        let metadata = ModelMetadata::new(name, dims(), vocab()).unwrap();
        assert_eq!(
            registry.require_execution_support(&metadata),
            Err(ModelError::UnsupportedArchitecture)
        );
    }
}
#[test]
fn independent_head_width_is_validated_without_implicit_embedding_division() {
    let mut d = dims();
    d.embedding_length = 641;
    d.attention_heads = 4;
    d.kv_heads = 1;
    assert!(ModelMetadata::new("gemma3", d, vocab()).is_err());
    let m = ModelMetadata::new_with_head_dimension("gemma3", d, 256, vocab()).unwrap();
    assert_eq!(m.head_dimension(), 256);
    assert_eq!(m.query_embedding_length(), 1024);
    assert_eq!(m.kv_embedding_length(), 256);
    ArchitectureRegistry.require_execution_support(&m).unwrap();
    let other = ModelMetadata::new_with_head_dimension("llama", d, 256, vocab()).unwrap();
    assert!(
        ArchitectureRegistry
            .require_execution_support(&other)
            .is_err()
    );
    for width in [0, usize::MAX] {
        assert!(ModelMetadata::new_with_head_dimension("gemma3", d, width, vocab()).is_err());
    }
    let odd = ModelMetadata::new_with_head_dimension("gemma3", d, 3, vocab()).unwrap();
    assert!(
        ArchitectureRegistry
            .require_execution_support(&odd)
            .is_err()
    );
    d.block_count = 62;
    let large = ModelMetadata::new_with_head_dimension("gemma3", d, 256, vocab()).unwrap();
    assert!(
        ArchitectureRegistry
            .require_execution_support(&large)
            .is_err()
    );
}
