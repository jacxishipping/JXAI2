use rci_tokenizer::{
    BpeLimits, BpeMerge, BpeToken, BpeTokenKind as K, ByteBpe, DecodeOptions, EncodeOptions,
    Pretokenizer, Qwen2Bpe, SpecialTokens, TokenId, Tokenizer,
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
            ("12", K::Normal),
            ("'R", K::Normal),
            ("Re", K::Normal),
            ("'S", K::Normal),
            ("'Re", K::Normal),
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
fn merge(left: u32, right: u32) -> BpeMerge {
    BpeMerge {
        left: TokenId(left),
        right: TokenId(right),
    }
}
fn fixture(pretokenizer: Pretokenizer) -> ByteBpe {
    ByteBpe::new_with_pretokenizer(
        definitions(),
        vec![
            merge(49, 50),
            merge(39, 82),
            merge(82, 101),
            merge(39, 83),
            merge(257, 101),
        ],
        specials(),
        BpeLimits::default(),
        pretokenizer,
    )
    .unwrap()
}
fn ids(ids: Vec<TokenId>) -> Vec<u32> {
    ids.into_iter().map(|i| i.0).collect()
}
#[test]
fn llama3_groups_number_runs_in_threes_where_qwen2_splits_each_digit() {
    let llama3 = fixture(Pretokenizer::Llama3);
    let qwen2 = fixture(Pretokenizer::Qwen2);
    // `\p{N}{1,3}`: "12" is one pretoken, so the 1+2 merge applies.
    assert_eq!(
        ids(llama3.encode("12", EncodeOptions::default()).unwrap()),
        [256]
    );
    // `\p{N}`: each digit is its own pretoken, so no merge applies.
    assert_eq!(
        ids(qwen2.encode("12", EncodeOptions::default()).unwrap()),
        [49, 50]
    );
    // The first three digits group; the fourth starts a new pretoken.
    assert_eq!(
        ids(llama3.encode("1234", EncodeOptions::default()).unwrap()),
        [256, 51, 52]
    );
    assert_eq!(
        ids(qwen2.encode("1234", EncodeOptions::default()).unwrap()),
        [49, 50, 51, 52]
    );
    // Exactly three digits is a single pretoken for both profiles.
    assert_eq!(
        ids(llama3.encode("123", EncodeOptions::default()).unwrap()),
        [256, 51]
    );
}
#[test]
fn llama3_recognizes_contractions_case_insensitively() {
    let llama3 = fixture(Pretokenizer::Llama3);
    // "we" is a letter run; "'S" is a contraction pretoken, so the e+`'` merge
    // cannot cross the boundary and the `'`+S merge produces token "'S".
    assert_eq!(
        ids(llama3.encode("we'S", EncodeOptions::default()).unwrap()),
        [119, 101, 259]
    );
    assert_eq!(
        ids(llama3.encode("we'Re", EncodeOptions::default()).unwrap()),
        [119, 101, 260]
    );
}
#[test]
fn both_profiles_round_trip_utf8_whitespace_and_control_text() {
    let text = "héllo 🌍\n\n  test 123456 <tool>  ";
    for profile in [Pretokenizer::Qwen2, Pretokenizer::Llama3] {
        let t = fixture(profile);
        let encoded = t.encode(text, EncodeOptions::default()).unwrap();
        assert_eq!(
            t.decode(&encoded, DecodeOptions::default()).unwrap(),
            text,
            "{profile:?}"
        );
    }
}
#[test]
fn qwen2_named_builder_is_the_qwen2_profile() {
    let t = Qwen2Bpe::new(
        definitions(),
        vec![merge(49, 50)],
        specials(),
        BpeLimits::default(),
    )
    .unwrap();
    assert_eq!(
        ids(t.encode("12", EncodeOptions::default()).unwrap()),
        [49, 50]
    );
}
