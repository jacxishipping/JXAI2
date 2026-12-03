use rci_tokenizer::{
    ByteTokenizer, DecodeOptions, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError,
    Vocabulary,
};

#[test]
fn vocabulary_and_special_ids_are_validated_before_lookup() {
    assert!(matches!(
        Vocabulary::new(0, SpecialTokens::default()),
        Err(TokenizerError::EmptyVocabulary)
    ));
    assert!(matches!(
        Vocabulary::new(
            3,
            SpecialTokens {
                bos: Some(TokenId(3)),
                ..SpecialTokens::default()
            }
        ),
        Err(TokenizerError::InvalidToken { .. })
    ));
    let vocab = Vocabulary::new(
        3,
        SpecialTokens {
            bos: Some(TokenId(0)),
            eos: Some(TokenId(0)),
            unknown: None,
        },
    )
    .unwrap();
    assert_eq!(vocab.size(), 3);
    assert_eq!(vocab.specials().bos, vocab.specials().eos);
    vocab.validate(&[], 0).unwrap();
    vocab.validate(&[TokenId(0), TokenId(2)], 2).unwrap();
    assert!(matches!(
        vocab.validate(&[TokenId(0), TokenId(3)], 2),
        Err(TokenizerError::InvalidToken {
            index: Some(1),
            id: TokenId(3)
        })
    ));
    assert!(matches!(
        vocab.validate(&[TokenId(0)], 0),
        Err(TokenizerError::TokenLimit { .. })
    ));
    assert!(
        Vocabulary::new(u32::MAX, SpecialTokens::default())
            .unwrap()
            .validate(&[TokenId(u32::MAX)], 1)
            .is_err()
    );
}
#[test]
fn utf8_round_trips_without_normalization_or_implicit_specials() {
    let t: &dyn Tokenizer = &ByteTokenizer::default();
    for text in ["", "hello", "a\0b\n", "héllo 🌍", "e\u{301}", "é", "你好"] {
        let tokens = t
            .encode(
                text,
                EncodeOptions {
                    max_tokens: text.len(),
                    ..EncodeOptions::default()
                },
            )
            .unwrap();
        assert_eq!(tokens.len(), text.len());
        assert_eq!(
            tokens.iter().map(|id| id.0 as u8).collect::<Vec<_>>(),
            text.as_bytes()
        );
        assert_eq!(
            t.decode(
                &tokens,
                DecodeOptions {
                    max_tokens: tokens.len(),
                    max_bytes: text.len(),
                    ..DecodeOptions::default()
                }
            )
            .unwrap(),
            text
        );
    }
    assert_ne!(
        t.encode("é", EncodeOptions::default()).unwrap(),
        t.encode("e\u{301}", EncodeOptions::default()).unwrap()
    );
}
#[test]
fn special_insertion_skipping_and_budgets_are_explicit() {
    let t = ByteTokenizer::default();
    let opts = EncodeOptions {
        add_bos: true,
        add_eos: true,
        max_tokens: 3,
    };
    let ids = t.encode("a", opts).unwrap();
    assert_eq!(ids, [TokenId(256), TokenId(97), TokenId(257)]);
    assert!(matches!(
        t.encode("ab", opts),
        Err(TokenizerError::TokenLimit {
            required: 4,
            limit: 3
        })
    ));
    assert!(matches!(
        t.decode(&ids, DecodeOptions::default()),
        Err(TokenizerError::SpecialNotDecodable(TokenId(256)))
    ));
    let decode = DecodeOptions {
        skip_special_tokens: true,
        max_tokens: 3,
        max_bytes: 1,
    };
    assert_eq!(t.decode(&ids, decode).unwrap(), "a");
    assert!(matches!(
        t.decode(
            &ids,
            DecodeOptions {
                max_tokens: 2,
                ..decode
            }
        ),
        Err(TokenizerError::TokenLimit { .. })
    ));
    assert!(matches!(
        t.decode(
            &ids,
            DecodeOptions {
                max_bytes: 0,
                ..decode
            }
        ),
        Err(TokenizerError::ByteLimit { .. })
    ));
    assert_eq!(
        t.decode(
            &[TokenId(256), TokenId(257)],
            DecodeOptions {
                skip_special_tokens: true,
                max_bytes: 0,
                ..DecodeOptions::default()
            }
        )
        .unwrap(),
        ""
    );
}
#[test]
fn invalid_ids_and_invalid_utf8_are_rejected_without_lossy_replacement() {
    let t = ByteTokenizer::default();
    for skip_special_tokens in [false, true] {
        assert!(matches!(
            t.decode(
                &[TokenId(258)],
                DecodeOptions {
                    skip_special_tokens,
                    ..DecodeOptions::default()
                }
            ),
            Err(TokenizerError::InvalidToken { .. })
        ));
    }
    assert!(matches!(
        t.decode(&[TokenId(255)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    ));
    assert!(matches!(
        t.decode(&[TokenId(0xc3)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    ));
    assert!(
        t.encode(
            "🌍",
            EncodeOptions {
                max_tokens: 3,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
}
#[test]
fn all_unicode_scalar_ranges_round_trip_in_bounded_chunks() {
    let tokenizer = ByteTokenizer::default();
    // Deterministic coverage across Unicode planes, surrogates excluded by char.
    let mut text = String::new();
    for code in (0..=0x10ffff).step_by(97) {
        if let Some(c) = char::from_u32(code) {
            text.push(c);
        }
        if text.len() > 1024 {
            let ids = tokenizer.encode(&text, EncodeOptions::default()).unwrap();
            assert_eq!(
                tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
                text
            );
            text.clear();
        }
    }
    let ids = tokenizer.encode(&text, EncodeOptions::default()).unwrap();
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        text
    );
}
