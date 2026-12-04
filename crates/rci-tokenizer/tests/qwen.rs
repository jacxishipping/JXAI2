use rci_tokenizer::{
    BpeLimits, BpeMerge, BpeToken, BpeTokenKind as K, DecodeOptions, EncodeOptions, Qwen2Bpe,
    SpecialTokens, TokenId, Tokenizer, TokenizerError,
};
fn byte_char(byte: u8) -> char {
    if matches!(byte,33..=126|161..=172|174..=255) {
        char::from(byte)
    } else {
        char::from_u32(
            256 + (0..byte)
                .filter(|b| !matches!(b,33..=126|161..=172|174..=255))
                .count() as u32,
        )
        .unwrap()
    }
}
fn definitions() -> Vec<BpeToken> {
    let mut t: Vec<_> = (0..=255)
        .map(|b| BpeToken {
            piece: byte_char(b).into(),
            kind: K::Normal,
        })
        .collect();
    t.extend(
        [
            ("ab", K::Normal),
            ("bc", K::Normal),
            ("abc", K::Normal),
            ("aa", K::Normal),
            ("aaaa", K::Normal),
            ("<bos>", K::Control),
            ("<eos>", K::Control),
            ("<tool>", K::UserDefined),
            ("[PAD]", K::Unused),
            ("<unk>", K::Unknown),
        ]
        .into_iter()
        .map(|(s, kind)| BpeToken {
            piece: s.into(),
            kind,
        }),
    );
    t
}
fn specials() -> SpecialTokens {
    SpecialTokens {
        bos: Some(TokenId(261)),
        eos: Some(TokenId(262)),
        unknown: Some(TokenId(265)),
    }
}
fn merge(a: u32, b: u32) -> BpeMerge {
    BpeMerge {
        left: TokenId(a),
        right: TokenId(b),
    }
}
fn fixture() -> Qwen2Bpe {
    Qwen2Bpe::new(
        definitions(),
        vec![
            merge(97, 98),
            merge(98, 99),
            merge(256, 99),
            merge(97, 97),
            merge(259, 259),
        ],
        specials(),
        BpeLimits::default(),
    )
    .unwrap()
}
fn nums(ids: Vec<TokenId>) -> Vec<u32> {
    ids.into_iter().map(|i| i.0).collect()
}
#[test]
fn ranks_leftmost_ties_stale_pairs_and_pretokenizer_boundaries_are_explicit() {
    let t = fixture();
    assert_eq!(
        nums(t.encode("abc", EncodeOptions::default()).unwrap()),
        [258]
    );
    assert_eq!(
        nums(t.encode("aaaaa", EncodeOptions::default()).unwrap()),
        [260, 97]
    );
    let mut m = vec![merge(98, 99), merge(97, 98)];
    let t = Qwen2Bpe::new(definitions(), m.clone(), specials(), BpeLimits::default()).unwrap();
    assert_eq!(
        nums(t.encode("abc", EncodeOptions::default()).unwrap()),
        [97, 257]
    );
    // Numeric characters are single pretokenizer words, even with merge rules.
    let mut d = definitions();
    d.push(BpeToken {
        piece: "12".into(),
        kind: K::Normal,
    });
    m.push(merge(49, 50));
    let t = Qwen2Bpe::new(d, m, specials(), BpeLimits::default()).unwrap();
    assert_eq!(
        nums(t.encode("12", EncodeOptions::default()).unwrap()),
        [49, 50]
    );
}
#[test]
fn explicit_special_parsing_user_defined_unused_and_partial_utf8() {
    let t = fixture();
    let text = "<bos>a<tool>b<eos>";
    let ids = t.encode(text, EncodeOptions::default()).unwrap();
    assert!(ids.contains(&TokenId(263)));
    assert!(!ids.contains(&TokenId(261)));
    assert_eq!(t.decode(&ids, DecodeOptions::default()).unwrap(), text);
    let ids = t
        .encode_with_specials(
            text,
            EncodeOptions {
                add_bos: true,
                add_eos: true,
                ..Default::default()
            },
            true,
        )
        .unwrap();
    assert_eq!(nums(ids.clone()), [261, 261, 97, 263, 98, 262, 262]);
    assert_eq!(
        t.decode(
            &ids,
            DecodeOptions {
                skip_special_tokens: true,
                ..Default::default()
            }
        )
        .unwrap(),
        "a<tool>b"
    );
    assert_eq!(
        t.decode(&[TokenId(264)], DecodeOptions::default()).unwrap(),
        ""
    );
    assert_eq!(
        t.decode_bytes(&[TokenId(255)], DecodeOptions::default())
            .unwrap(),
        [255]
    );
    assert_eq!(
        t.decode(&[TokenId(255)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    );
    for s in [
        "",
        "hello\0世界👩\u{200d}💻",
        "e\u{301} é",
        "\t\r\n  ",
        "▁\u{85}\u{2029}",
    ] {
        assert_eq!(
            t.decode(
                &t.encode(s, EncodeOptions::default()).unwrap(),
                DecodeOptions::default()
            )
            .unwrap(),
            s
        );
    }
}
#[test]
fn malformed_vocab_merges_ids_and_resource_limits_reject() {
    let build = |d, m, s, l| Qwen2Bpe::new(d, m, s, l);
    let mut d = definitions();
    d[0].piece = "other".into();
    assert!(build(d, vec![], specials(), BpeLimits::default()).is_err());
    let mut d = definitions();
    d[97].piece = "b".into();
    assert!(build(d, vec![], specials(), BpeLimits::default()).is_err());
    let mut d = definitions();
    d[0].piece = "世".into();
    assert!(build(d, vec![], specials(), BpeLimits::default()).is_err());
    let mut d = definitions();
    d[265].kind = K::Control;
    assert!(build(d, vec![], specials(), BpeLimits::default()).is_err());
    for m in [
        vec![merge(999, 0)],
        vec![merge(261, 97)],
        vec![merge(97, 99)],
        vec![merge(97, 98), merge(97, 98)],
    ] {
        assert!(build(definitions(), m, specials(), BpeLimits::default()).is_err());
    }
    for l in [
        BpeLimits {
            max_vocabulary: 255,
            ..Default::default()
        },
        BpeLimits {
            max_special_tokens: 1,
            ..Default::default()
        },
        BpeLimits {
            max_merges: 0,
            ..Default::default()
        },
        BpeLimits {
            max_piece_bytes: 1,
            ..Default::default()
        },
        BpeLimits {
            max_vocabulary_bytes: 1,
            ..Default::default()
        },
    ] {
        assert!(build(definitions(), vec![merge(97, 98)], specials(), l).is_err());
    }
    let t = fixture();
    assert!(matches!(
        t.encode(
            "abc",
            EncodeOptions {
                max_tokens: 0,
                ..Default::default()
            }
        ),
        Err(TokenizerError::TokenLimit { .. })
    ));
    assert!(
        t.decode_bytes(&[TokenId(u32::MAX)], DecodeOptions::default())
            .is_err()
    );
    assert!(matches!(
        t.decode_bytes(
            &[TokenId(97)],
            DecodeOptions {
                max_bytes: 0,
                ..Default::default()
            }
        ),
        Err(TokenizerError::ByteLimit { .. })
    ));
    assert!(
        t.decode_bytes(
            &[TokenId(97)],
            DecodeOptions {
                max_tokens: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    let t = build(
        definitions(),
        vec![],
        specials(),
        BpeLimits {
            max_input_bytes: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        t.encode("abc", EncodeOptions::default()),
        Err(TokenizerError::ResourceLimit {
            resource: "input bytes",
            ..
        })
    ));
    let t = build(
        definitions()[..256].to_vec(),
        vec![],
        SpecialTokens::default(),
        BpeLimits::default(),
    )
    .unwrap();
    assert_eq!(
        t.encode(
            "",
            EncodeOptions {
                add_bos: true,
                ..Default::default()
            }
        ),
        Err(TokenizerError::MissingSpecial("BOS"))
    );
}
#[test]
fn retained_capacity_and_shared_callers_are_checked() {
    let t = fixture();
    let n = t.retained_payload_bytes();
    let mut d = definitions();
    d.reserve_exact(10000);
    assert!(matches!(
        Qwen2Bpe::new(
            d,
            vec![],
            specials(),
            BpeLimits {
                max_vocabulary_bytes: n,
                ..Default::default()
            }
        ),
        Err(TokenizerError::ResourceLimit {
            resource: "retained vocabulary bytes",
            ..
        })
    ));
    let mut d = definitions();
    d[0].piece.reserve_exact(10000);
    assert!(
        Qwen2Bpe::new(
            d,
            vec![],
            specials(),
            BpeLimits {
                max_vocabulary_bytes: n,
                ..Default::default()
            }
        )
        .is_err()
    );
    let t = std::sync::Arc::new(t);
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let t = t.clone();
            std::thread::spawn(move || {
                for _ in 0..32 {
                    assert_eq!(
                        nums(t.encode("abcaaaaa", EncodeOptions::default()).unwrap()),
                        [258, 260, 97]
                    );
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}
#[test]
fn long_merges_and_input_bounds_are_iterative() {
    let mut d = definitions();
    let mut m = vec![merge(97, 97), merge(259, 259)];
    let mut prev = 260;
    for power in 3..=14 {
        d.push(BpeToken {
            piece: "a".repeat(1 << power),
            kind: K::Normal,
        });
        m.push(merge(prev, prev));
        prev = (d.len() - 1) as u32;
    }
    let t = Qwen2Bpe::new(d, m, specials(), BpeLimits::default()).unwrap();
    let ids = t
        .encode(
            &"a".repeat(65536),
            EncodeOptions {
                max_tokens: 4,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(ids, vec![TokenId(prev); 4]);
    assert!(
        t.encode(&"a".repeat(65537), EncodeOptions::default())
            .is_err()
    );
}
fn hex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks_exact(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
#[test]
fn complete_trained_vocabulary_and_unicode_boundaries_match_pinned_c_api() {
    let f: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen2-bpe.json")).unwrap();
    let kinds = f["kinds"].as_array().unwrap();
    let tokens = f["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .zip(kinds)
        .map(|(s, k)| BpeToken {
            piece: s.as_str().unwrap().into(),
            kind: match k.as_i64().unwrap() {
                1 => K::Normal,
                2 => K::Unknown,
                3 => K::Control,
                4 => K::UserDefined,
                5 => K::Unused,
                7 => K::NormalControl,
                _ => panic!("fixture kind"),
            },
        })
        .collect();
    let merges = f["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| merge(r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as u32))
        .collect();
    let t = Qwen2Bpe::new(
        tokens,
        merges,
        SpecialTokens {
            bos: Some(TokenId(151643)),
            eos: Some(TokenId(151645)),
            unknown: None,
        },
        BpeLimits::default(),
    )
    .unwrap();
    assert_eq!(t.vocabulary().size(), 151936);
    assert_eq!(
        t.decode_bytes(
            &[TokenId(128247)],
            DecodeOptions {
                skip_special_tokens: true,
                max_bytes: 0,
                ..Default::default()
            }
        )
        .unwrap(),
        Vec::<u8>::new()
    );
    assert_eq!(
        f["reference_kind_overrides"],
        serde_json::json!([[128247, 1, 7]])
    );
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7334);
    for (i, c) in cases.iter().enumerate() {
        let ids = t
            .encode_with_specials(
                c["text"].as_str().unwrap(),
                EncodeOptions {
                    add_bos: c["add_bos"].as_bool().unwrap(),
                    add_eos: c["add_eos"].as_bool().unwrap(),
                    max_tokens: 65536,
                },
                c["parse_special"].as_bool().unwrap(),
            )
            .unwrap();
        let expected: Vec<_> = c["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(nums(ids.clone()), expected, "encode case {i}");
        assert_eq!(
            t.decode_bytes(
                &ids,
                DecodeOptions {
                    skip_special_tokens: c["skip_special"].as_bool().unwrap(),
                    max_tokens: 65536,
                    ..Default::default()
                }
            )
            .unwrap(),
            hex(c["decoded_hex"].as_str().unwrap()),
            "decode encoded case {i}"
        );
    }
    let mut covered = vec![[false; 2]; 151936];
    let decodes = f["decode_cases"].as_array().unwrap();
    assert_eq!(decodes.len(), 2286);
    for (i, c) in decodes.iter().enumerate() {
        let ids: Vec<_> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| TokenId(v.as_u64().unwrap() as u32))
            .collect();
        let skip = c["skip_special"].as_bool().unwrap();
        for id in &ids {
            covered[id.0 as usize][usize::from(skip)] = true;
        }
        let expected = hex(c["decoded_hex"].as_str().unwrap());
        let opts = DecodeOptions {
            skip_special_tokens: skip,
            ..Default::default()
        };
        assert_eq!(
            t.decode_bytes(&ids, opts).unwrap(),
            expected,
            "decode case {i}"
        );
        match String::from_utf8(expected) {
            Ok(s) => assert_eq!(t.decode(&ids, opts).unwrap(), s),
            Err(_) => assert_eq!(t.decode(&ids, opts), Err(TokenizerError::InvalidUtf8)),
        }
    }
    assert!(covered.iter().all(|x| x == &[true, true]));
}
