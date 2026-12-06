use rci_gguf::MetadataValue as M;
use rci_runtime::qwen2_tokenizer::{
    LoadedByteBpe, QwenTokenizerLoadError, QwenTokenizerLoadOptions as Options, load_llama3_bpe,
    load_qwen2_bpe,
};
use rci_runtime::tokenizer_registry::{
    TokenizerFamily, TokenizerRegistryError, load_tokenizer, select_family,
};
use rci_tokenizer::{DecodeOptions, EncodeOptions, TokenId, Tokenizer};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom};

fn byte_char(b: u8) -> char {
    if matches!(b,33..=126|161..=172|174..=255) {
        char::from(b)
    } else {
        char::from_u32(
            256 + (0..b)
                .filter(|c| !matches!(c,33..=126|161..=172|174..=255))
                .count() as u32,
        )
        .unwrap()
    }
}

/// Minimal synthetic vocabulary: the GPT-2 byte alphabet, one two-digit token
/// produced by the merge `1 2`, and three special tokens.
fn metadata(model: &str, pre: &str) -> BTreeMap<String, M> {
    let mut tokens: Vec<_> = (0..=255).map(|b| M::String(byte_char(b).into())).collect();
    tokens.extend(["12", "<bos>", "<eos>", "<tool>", "[PAD]"].map(|s| M::String(s.into())));
    let mut kinds = vec![M::I32(1); 256];
    kinds.extend([1, 3, 3, 4, 5].map(M::I32));
    BTreeMap::from([
        ("tokenizer.ggml.model".into(), M::String(model.into())),
        ("tokenizer.ggml.pre".into(), M::String(pre.into())),
        (
            "tokenizer.ggml.tokens".into(),
            M::Array {
                element_type: 8,
                values: tokens,
            },
        ),
        (
            "tokenizer.ggml.token_type".into(),
            M::Array {
                element_type: 5,
                values: kinds,
            },
        ),
        (
            "tokenizer.ggml.merges".into(),
            M::Array {
                element_type: 8,
                values: vec![M::String("1 2".into())],
            },
        ),
        ("tokenizer.ggml.bos_token_id".into(), M::U32(257)),
        ("tokenizer.ggml.eos_token_id".into(), M::U32(258)),
        (
            "tokenizer.chat_template".into(),
            M::String("{{ inert text }}".into()),
        ),
    ])
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}
fn value(out: &mut Vec<u8>, v: &M, with_type: bool) {
    let ty: u32 = match v {
        M::U32(_) => 4,
        M::I32(_) => 5,
        M::F32Bits(_) => 6,
        M::Bool(_) => 7,
        M::String(_) => 8,
        M::Array { .. } => 9,
        _ => panic!("fixture value"),
    };
    if with_type {
        out.extend(ty.to_le_bytes());
    }
    match v {
        M::U32(n) | M::F32Bits(n) => out.extend(n.to_le_bytes()),
        M::I32(n) => out.extend(n.to_le_bytes()),
        M::Bool(b) => out.push(u8::from(*b)),
        M::String(s) => string(out, s),
        M::Array {
            element_type,
            values,
        } => {
            out.extend(element_type.to_le_bytes());
            out.extend((values.len() as u64).to_le_bytes());
            for v in values {
                value(out, v, false);
            }
        }
        _ => unreachable!(),
    }
}
fn file(metadata: &BTreeMap<String, M>) -> (Vec<u8>, usize) {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());
    for (key, v) in metadata {
        string(&mut out, key);
        value(&mut out, v, true);
    }
    string(&mut out, "ignored.weight");
    out.extend(1u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend(0u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let payload = out.len();
    out.extend(f32::NAN.to_le_bytes());
    (out, payload)
}
struct DirectoryOnly {
    cursor: Cursor<Vec<u8>>,
    payload: u64,
}
impl Read for DirectoryOnly {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.cursor.position() >= self.payload && !out.is_empty() {
            return Err(std::io::Error::other("tensor payload must not be read"));
        }
        self.cursor.read(out)
    }
}
impl Seek for DirectoryOnly {
    fn seek(&mut self, at: SeekFrom) -> std::io::Result<u64> {
        self.cursor.seek(at)
    }
}
fn reader(m: &BTreeMap<String, M>) -> DirectoryOnly {
    let (bytes, payload) = file(m);
    DirectoryOnly {
        cursor: Cursor::new(bytes),
        payload: payload as u64,
    }
}

#[test]
fn selection_uses_only_exact_model_and_pre_values() {
    let sel = |m: &BTreeMap<String, M>| select_family(m).map(|f| f.pre());
    assert_eq!(sel(&metadata("gpt2", "qwen2")).unwrap(), "qwen2");
    assert_eq!(sel(&metadata("gpt2", "llama-bpe")).unwrap(), "llama-bpe");
    // An unrelated name that looks like Llama 3 does not select anything.
    let mut m = metadata("gpt2", "llama-bpe");
    m.insert("general.name".into(), M::String("Llama-3.1-8B".into()));
    assert_eq!(select_family(&m).unwrap(), TokenizerFamily::Llama3);
    assert!(matches!(
        select_family(&metadata("gpt2", "Qwen2")),
        Err(TokenizerRegistryError::UnsupportedPre(pre)) if pre == "Qwen2"
    ));
    let mut m = metadata("gpt2", "llama-bpe");
    m.insert("tokenizer.ggml.model".into(), M::String("llama".into()));
    assert!(matches!(
        select_family(&m),
        Err(TokenizerRegistryError::UnsupportedModel(model)) if model == "llama"
    ));
    let mut m = metadata("gpt2", "llama-bpe");
    m.remove("tokenizer.ggml.model");
    assert!(matches!(
        select_family(&m),
        Err(TokenizerRegistryError::Missing("tokenizer.ggml.model"))
    ));
    let mut m = metadata("gpt2", "llama-bpe");
    m.remove("tokenizer.ggml.pre");
    assert!(matches!(
        select_family(&m),
        Err(TokenizerRegistryError::Missing("tokenizer.ggml.pre"))
    ));
    let mut m = metadata("gpt2", "llama-bpe");
    m.insert("tokenizer.ggml.pre".into(), M::Bool(true));
    assert!(matches!(
        select_family(&m),
        Err(TokenizerRegistryError::NotAString("tokenizer.ggml.pre"))
    ));
}

#[test]
fn registry_loads_the_selected_profile_end_to_end() {
    let mut r = reader(&metadata("gpt2", "llama-bpe"));
    let loaded = load_tokenizer(&mut r, &Options::default()).unwrap();
    assert_eq!(
        select_family(&metadata("gpt2", "llama-bpe")).unwrap(),
        TokenizerFamily::Llama3
    );
    assert!(!loaded.add_bos && !loaded.add_eos);
    assert_eq!(loaded.chat_template.as_deref(), Some("{{ inert text }}"));
    let t = &loaded.tokenizer;
    // `\p{N}{1,3}` groups the digits, so the 1+2 merge yields the "12" token.
    assert_eq!(
        t.encode("12", EncodeOptions::default()).unwrap(),
        [TokenId(256)]
    );
    assert_eq!(
        t.encode("1234", EncodeOptions::default()).unwrap(),
        [TokenId(256), TokenId(51), TokenId(52)]
    );
    assert_eq!(
        t.decode(&[TokenId(256)], DecodeOptions::default()).unwrap(),
        "12"
    );
    // The Qwen2 selection of the same vocabulary splits digits and cannot merge.
    let mut r = reader(&metadata("gpt2", "qwen2"));
    let loaded = load_tokenizer(&mut r, &Options::default()).unwrap();
    assert_eq!(
        loaded
            .tokenizer
            .encode("12", EncodeOptions::default())
            .unwrap(),
        [TokenId(49), TokenId(50)]
    );
}

#[test]
fn fixed_loaders_reject_the_other_profile_and_auto_selection_never_falls_back() {
    let mut r = reader(&metadata("gpt2", "llama-bpe"));
    assert!(load_qwen2_bpe(&mut r, &Options::default()).is_err());
    let mut r = reader(&metadata("gpt2", "qwen2"));
    assert!(load_llama3_bpe(&mut r, &Options::default()).is_err());
    let mut r = reader(&metadata("gpt2", "default"));
    assert!(matches!(
        load_tokenizer(&mut r, &Options::default()),
        Err(TokenizerRegistryError::UnsupportedPre(pre)) if pre == "default"
    ));
    let mut r = reader(&metadata("llama", "llama-bpe"));
    assert!(matches!(
        load_tokenizer(&mut r, &Options::default()),
        Err(TokenizerRegistryError::UnsupportedModel(model)) if model == "llama"
    ));
}

#[test]
fn auto_selection_encodes_the_same_ids_as_the_fixed_loader() {
    type Fixed = fn(&mut DirectoryOnly, &Options) -> Result<LoadedByteBpe, QwenTokenizerLoadError>;
    const TEXTS: [&str; 10] = [
        "",
        "12",
        "1234",
        "12 34 567",
        "we'RE 5",
        "\t hi\n  there",
        "你好 12",
        "<tool>",
        "  ",
        "'S",
    ];
    for (pre, load_fixed) in [
        ("qwen2", load_qwen2_bpe as Fixed),
        ("llama-bpe", load_llama3_bpe as Fixed),
    ] {
        let m = metadata("gpt2", pre);
        let auto = load_tokenizer(&mut reader(&m), &Options::default()).unwrap();
        let fixed = load_fixed(&mut reader(&m), &Options::default()).unwrap();
        assert_eq!(auto.add_bos, fixed.add_bos);
        assert_eq!(auto.add_eos, fixed.add_eos);
        assert_eq!(auto.chat_template, fixed.chat_template);
        assert_eq!(
            auto.tokenizer.vocabulary().size(),
            fixed.tokenizer.vocabulary().size()
        );
        for text in TEXTS {
            let auto_ids = auto
                .tokenizer
                .encode(text, auto.encode_options(64))
                .unwrap();
            let fixed_ids = fixed
                .tokenizer
                .encode(text, fixed.encode_options(64))
                .unwrap();
            assert_eq!(auto_ids, fixed_ids, "profile {pre}, text {text:?}");
        }
    }
    // Guard against a vacuous comparison: the auto-selected profiles must still
    // disagree on digit grouping for this vocabulary.
    let qwen =
        load_tokenizer(&mut reader(&metadata("gpt2", "qwen2")), &Options::default()).unwrap();
    let llama = load_tokenizer(
        &mut reader(&metadata("gpt2", "llama-bpe")),
        &Options::default(),
    )
    .unwrap();
    assert_eq!(
        qwen.tokenizer
            .encode("12", EncodeOptions::default())
            .unwrap(),
        [TokenId(49), TokenId(50)]
    );
    assert_eq!(
        llama
            .tokenizer
            .encode("12", EncodeOptions::default())
            .unwrap(),
        [TokenId(256)]
    );
}

#[test]
fn unsupported_metadata_keys_still_fail_after_selection() {
    let mut m = metadata("gpt2", "llama-bpe");
    m.insert("tokenizer.ggml.scores".into(), M::Bool(true));
    assert!(matches!(
        load_tokenizer(&mut reader(&m), &Options::default()),
        Err(TokenizerRegistryError::Load(_))
    ));
}
