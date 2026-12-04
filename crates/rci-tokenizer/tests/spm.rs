use rci_tokenizer::{
    DecodeOptions, EncodeOptions, SentencePieceBpe, SpecialTokens, SpmLimits, SpmToken,
    SpmTokenKind, TokenId, Tokenizer, TokenizerError,
};
fn definitions() -> Vec<SpmToken> {
    let mut tokens = vec![
        SpmToken {
            piece: "<unk>".into(),
            score: 0.,
            kind: SpmTokenKind::Unknown,
        },
        SpmToken {
            piece: "<s>".into(),
            score: 0.,
            kind: SpmTokenKind::Control,
        },
        SpmToken {
            piece: "</s>".into(),
            score: 0.,
            kind: SpmTokenKind::Control,
        },
    ];
    for byte in 0..=255 {
        tokens.push(SpmToken {
            piece: format!("<0x{byte:02X}>"),
            score: 0.,
            kind: SpmTokenKind::Byte,
        });
    }
    for (piece, score) in [
        ("▁", 0.),
        ("a", 0.),
        ("b", 0.),
        ("c", 0.),
        ("ab", 1.),
        ("bc", 1.),
        ("abc", 2.),
    ] {
        tokens.push(SpmToken {
            piece: piece.into(),
            score,
            kind: SpmTokenKind::Normal,
        });
    }
    tokens
}
fn specials() -> SpecialTokens {
    SpecialTokens {
        bos: Some(TokenId(1)),
        eos: Some(TokenId(2)),
        unknown: Some(TokenId(0)),
    }
}
fn fixture() -> SentencePieceBpe {
    SentencePieceBpe::new(definitions(), specials(), true, SpmLimits::default()).unwrap()
}
#[test]
fn pinned_real_vocabulary_matches_every_reference_token_and_decoded_byte() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/stories260k-spm.json")).unwrap();
    let tokens = fixture["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| SpmToken {
            piece: t["piece"].as_str().unwrap().into(),
            score: t["score"].as_f64().unwrap() as f32,
            kind: match t["kind"].as_i64().unwrap() {
                1 => SpmTokenKind::Normal,
                2 => SpmTokenKind::Unknown,
                3 => SpmTokenKind::Control,
                6 => SpmTokenKind::Byte,
                _ => panic!("fixture kind"),
            },
        })
        .collect();
    let tokenizer = SentencePieceBpe::new(tokens, specials(), true, SpmLimits::default()).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 800);
    let decode_cases = fixture["decode_cases"].as_array().unwrap();
    assert_eq!(decode_cases.len(), 1029);
    for (index, case) in decode_cases.iter().enumerate() {
        let ids: Vec<TokenId> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| TokenId(v.as_u64().unwrap() as u32))
            .collect();
        let options = DecodeOptions {
            skip_special_tokens: case["skip_special"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        for (remove, name) in [(true, "decoded_bytes"), (false, "rendered_bytes")] {
            let expected: Vec<u8> = case[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(
                tokenizer.decode_bytes(&ids, options, remove).unwrap(),
                expected,
                "individual {name} {index}"
            );
            if remove {
                match String::from_utf8(expected) {
                    Ok(text) => assert_eq!(tokenizer.decode(&ids, options).unwrap(), text),
                    Err(_) => assert_eq!(
                        tokenizer.decode(&ids, options),
                        Err(TokenizerError::InvalidUtf8)
                    ),
                }
            }
        }
    }
    for (index, case) in cases.iter().enumerate() {
        let actual = tokenizer
            .encode(
                case["text"].as_str().unwrap(),
                EncodeOptions {
                    add_bos: case["add_bos"].as_bool().unwrap(),
                    add_eos: case["add_eos"].as_bool().unwrap(),
                    max_tokens: 4096,
                },
            )
            .unwrap();
        let expected: Vec<TokenId> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| TokenId(v.as_u64().unwrap() as u32))
            .collect();
        assert_eq!(actual, expected, "encode case {index}: {:?}", case["text"]);
        let options = DecodeOptions {
            skip_special_tokens: case["skip_special"].as_bool().unwrap(),
            ..Default::default()
        };
        for (remove, name) in [(true, "decoded_bytes"), (false, "rendered_bytes")] {
            let expected: Vec<u8> = case[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(
                tokenizer.decode_bytes(&actual, options, remove).unwrap(),
                expected,
                "{name} case {index}"
            );
        }
    }
}
#[test]
fn highest_score_then_leftmost_pair_wins_and_stale_pairs_are_ignored() {
    let mut tokens = definitions();
    // On abc, ab and bc tie. With no abc token, leftmost ab must win.
    tokens.pop();
    let tokenizer =
        SentencePieceBpe::new(tokens.clone(), specials(), false, SpmLimits::default()).unwrap();
    assert_eq!(
        tokenizer.encode("abc", EncodeOptions::default()).unwrap(),
        [TokenId(263), TokenId(262)]
    );
    tokens[264].score = 2.;
    let tokenizer = SentencePieceBpe::new(tokens, specials(), false, SpmLimits::default()).unwrap();
    assert_eq!(
        tokenizer.encode("abc", EncodeOptions::default()).unwrap(),
        [TokenId(260), TokenId(264)]
    );
    let merged = fixture()
        .encode("abcabcabc", EncodeOptions::default())
        .unwrap();
    assert_eq!(
        merged,
        [TokenId(259), TokenId(265), TokenId(265), TokenId(265)]
    );
}
#[test]
fn complete_byte_fallback_preserves_unicode_nul_whitespace_and_explicit_specials() {
    let tokenizer = fixture();
    for text in [
        "",
        "a\0b",
        "你好 🌍",
        "  a\t\r\nb  ",
        "é e\u{301}",
        "<s>",
        "\u{10ffff}",
    ] {
        let ids = tokenizer.encode(text, EncodeOptions::default()).unwrap();
        assert_eq!(
            tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
            text
        );
    }
    let options = EncodeOptions {
        add_bos: true,
        add_eos: true,
        ..Default::default()
    };
    assert_eq!(
        tokenizer.encode("", options).unwrap(),
        [TokenId(1), TokenId(2)]
    );
    let ids = tokenizer.encode("a", options).unwrap();
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "<s> a</s>"
    );
    assert_eq!(
        tokenizer
            .decode(
                &ids,
                DecodeOptions {
                    skip_special_tokens: true,
                    ..Default::default()
                }
            )
            .unwrap(),
        " a"
    );
}
#[test]
fn malformed_vocabularies_and_nonfinite_scores_reject() {
    for variant in 0..7 {
        let mut tokens = definitions();
        match variant {
            0 => {
                tokens.remove(3);
            }
            1 => tokens[4].piece = "<0x0a>".into(),
            2 => tokens[260].piece = "a".repeat(32769),
            3 => tokens[261].piece = "a".into(),
            4 => tokens[260].score = f32::NAN,
            5 => tokens[260].score = f32::INFINITY,
            _ => tokens[260].piece.clear(),
        }
        assert!(
            SentencePieceBpe::new(tokens, specials(), true, SpmLimits::default()).is_err(),
            "variant {variant}"
        );
    }
    let mut bad = specials();
    bad.bos = Some(TokenId(260));
    assert!(SentencePieceBpe::new(definitions(), bad, true, SpmLimits::default()).is_err());
    let mut bad = specials();
    bad.unknown = Some(TokenId(1));
    assert!(SentencePieceBpe::new(definitions(), bad, true, SpmLimits::default()).is_err());
}
#[test]
fn limits_and_invalid_ids_are_checked_and_partial_utf8_has_a_byte_api() {
    let tokenizer = fixture();
    assert!(matches!(
        tokenizer.encode(
            "abc",
            EncodeOptions {
                max_tokens: 1,
                ..Default::default()
            }
        ),
        Err(TokenizerError::TokenLimit { required: 2, .. })
    ));
    let ids = tokenizer
        .encode(
            "abc",
            EncodeOptions {
                max_tokens: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        tokenizer
            .decode(
                &ids,
                DecodeOptions {
                    max_bytes: 3,
                    ..Default::default()
                }
            )
            .unwrap(),
        "abc"
    );
    assert!(matches!(
        tokenizer.decode(
            &ids,
            DecodeOptions {
                max_bytes: 2,
                ..Default::default()
            }
        ),
        Err(TokenizerError::ByteLimit { required: 3, .. })
    ));
    assert!(
        tokenizer
            .decode(
                &[TokenId(1), TokenId(10000)],
                DecodeOptions {
                    skip_special_tokens: true,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert_eq!(
        tokenizer.decode(&[TokenId(0x80 + 3)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    );
    assert_eq!(
        tokenizer
            .decode_bytes(&[TokenId(0x80 + 3)], DecodeOptions::default(), false)
            .unwrap(),
        [0x80]
    );
    let limited = SentencePieceBpe::new(
        definitions(),
        specials(),
        true,
        SpmLimits {
            max_input_bytes: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.encode("你好", EncodeOptions::default()),
        Err(TokenizerError::ResourceLimit {
            resource: "input bytes",
            required: 6,
            limit: 3
        })
    ));
    let bytes = tokenizer.retained_payload_bytes();
    assert!(
        SentencePieceBpe::new(
            definitions(),
            specials(),
            true,
            SpmLimits {
                max_vocabulary_bytes: bytes - 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        SentencePieceBpe::new(
            definitions(),
            specials(),
            true,
            SpmLimits {
                max_vocabulary: 10,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn long_nested_and_repetitive_merges_are_iterative_and_bounded() {
    let mut tokens = definitions();
    for size in 2..=8192 {
        tokens.push(SpmToken {
            piece: "x".repeat(size),
            score: size as f32,
            kind: SpmTokenKind::Normal,
        });
    }
    // Larger vocabulary limit is explicit; this fixture's string payload is
    // over 32 MiB and therefore exceeds the normal retained vocabulary budget.
    let tokenizer = SentencePieceBpe::new(
        tokens,
        specials(),
        false,
        SpmLimits {
            max_vocabulary_bytes: 48 * 1024 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let text = "x".repeat(8192);
    let ids = tokenizer
        .encode(
            &text,
            EncodeOptions {
                max_tokens: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(ids.len(), 1);
    assert_eq!(tokenizer.token(ids[0]).unwrap().piece, text);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        text
    );
    assert!(tokenizer.token(TokenId(u32::MAX)).is_err());
}

#[test]
fn retained_budget_counts_spare_capacity_and_shared_tokenization_has_no_request_state() {
    let mut tokens = definitions();
    tokens.reserve_exact(512);
    tokens[260].piece.reserve_exact(1000);
    let minimum = tokens.capacity() * std::mem::size_of::<SpmToken>()
        + tokens.iter().map(|t| t.piece.capacity()).sum::<usize>()
        + tokens.len() * std::mem::size_of::<usize>();
    assert!(matches!(
        SentencePieceBpe::new(
            tokens,
            specials(),
            true,
            SpmLimits {
                max_vocabulary_bytes: minimum - 1,
                ..Default::default()
            }
        ),
        Err(TokenizerError::ResourceLimit {
            resource: "retained vocabulary bytes",
            ..
        })
    ));
    let shared = std::sync::Arc::new(fixture());
    let workers: Vec<_> = (0..4)
        .map(|worker| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                for iteration in 0..100 {
                    let text = format!("abc {worker} {iteration} 你好 🌍\0\n");
                    let ids = shared.encode(&text, EncodeOptions::default()).unwrap();
                    assert_eq!(shared.decode(&ids, DecodeOptions::default()).unwrap(), text);
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(std::sync::Arc::strong_count(&shared), 1);
}
