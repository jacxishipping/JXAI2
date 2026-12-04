use rci_gguf::MetadataValue as M;
use rci_runtime::qwen2_tokenizer::{
    QwenTokenizerLoadError as Error, QwenTokenizerLoadOptions as Options, load_qwen2_bpe,
};
use rci_tokenizer::{DecodeOptions, EncodeOptions, TokenId, Tokenizer};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom};
fn metadata() -> BTreeMap<String, M> {
    let alphabet = |b: u8| {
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
    };
    let mut tokens: Vec<_> = (0..=255).map(|b| M::String(alphabet(b).into())).collect();
    tokens.extend(["ab", "<bos>", "<eos>", "<tool>", "[PAD]", "</s>"].map(|s| M::String(s.into())));
    let mut kinds = vec![M::I32(1); 257];
    kinds.extend([3, 3, 4, 5, 1].map(M::I32));
    BTreeMap::from([
        ("tokenizer.ggml.model".into(), M::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), M::String("qwen2".into())),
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
                values: vec![M::String("a b".into())],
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
fn load(
    m: &BTreeMap<String, M>,
    options: &Options,
) -> Result<rci_runtime::qwen2_tokenizer::LoadedQwenTokenizer, Error> {
    let (bytes, payload) = file(m);
    load_qwen2_bpe(
        &mut DirectoryOnly {
            cursor: Cursor::new(bytes),
            payload: payload as u64,
        },
        options,
    )
}
#[test]
fn metadata_only_loading_special_defaults_and_reference_control_overlay() {
    let loaded = load(&metadata(), &Options::default()).unwrap();
    let t = &loaded.tokenizer;
    assert_eq!(t.vocabulary().size(), 262);
    assert!(!loaded.add_bos && !loaded.add_eos);
    assert_eq!(loaded.chat_template.as_deref(), Some("{{ inert text }}"));
    assert_eq!(
        t.encode("ab<tool>", loaded.encode_options(8)).unwrap(),
        [TokenId(256), TokenId(259)]
    );
    assert_eq!(
        t.encode_with_specials("</s>", EncodeOptions::default(), true)
            .unwrap(),
        [TokenId(261)]
    );
    assert_eq!(
        t.decode_bytes(
            &[TokenId(261)],
            DecodeOptions {
                skip_special_tokens: true,
                max_bytes: 0,
                ..Default::default()
            }
        )
        .unwrap(),
        Vec::<u8>::new()
    );
    let mut m = metadata();
    m.insert("tokenizer.ggml.add_bos_token".into(), M::Bool(true));
    m.insert("tokenizer.ggml.add_eos_token".into(), M::Bool(true));
    let loaded = load(&m, &Options::default()).unwrap();
    assert_eq!(
        loaded
            .tokenizer
            .encode("ab", loaded.encode_options(3))
            .unwrap(),
        [TokenId(257), TokenId(256), TokenId(258)]
    );
}
#[test]
fn unsupported_options_types_and_invalid_specials_fail_closed() {
    for (key, val) in [
        ("tokenizer.ggml.model", M::String("llama".into())),
        ("tokenizer.ggml.pre", M::String("qwen35".into())),
        ("tokenizer.ggml.add_space_prefix", M::Bool(true)),
        ("tokenizer.ggml.ignore_merges", M::Bool(true)),
        ("tokenizer.ggml.clean_spaces", M::Bool(true)),
        ("tokenizer.ggml.remove_extra_whitespaces", M::Bool(true)),
        ("tokenizer.ggml.future_option", M::Bool(false)),
        ("tokenizer.ggml.precompiled_charsmap", M::String("x".into())),
        ("tokenizer.chat_template", M::U32(0)),
        ("tokenizer.ggml.add_bos_token", M::U32(0)),
        ("tokenizer.ggml.eos_token_id", M::U32(u32::MAX)),
        ("tokenizer.ggml.padding_token_id", M::U32(9999)),
        ("tokenizer.ggml.unknown_token_id", M::U32(0)),
        ("tokenizer.ggml.bos_token_id", M::U32(0)),
    ] {
        let mut m = metadata();
        m.insert(key.into(), val);
        assert!(load(&m, &Options::default()).is_err(), "{key}");
    }
    for key in [
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
    ] {
        let mut m = metadata();
        m.remove(key);
        assert!(load(&m, &Options::default()).is_err(), "{key}");
    }
    for value in ["ab", "a ", " a", "a b c", "a c", "a x"] {
        let mut m = metadata();
        m.insert(
            "tokenizer.ggml.merges".into(),
            M::Array {
                element_type: 8,
                values: vec![M::String(value.into())],
            },
        );
        assert!(load(&m, &Options::default()).is_err(), "{value:?}");
    }
    let mut m = metadata();
    m.remove("tokenizer.ggml.bos_token_id");
    m.insert("tokenizer.ggml.add_bos_token".into(), M::Bool(true));
    assert!(load(&m, &Options::default()).is_err());
    let mut m = metadata();
    if let M::Array { values, .. } = m.get_mut("tokenizer.ggml.token_type").unwrap() {
        values[0] = M::I32(6);
    }
    assert!(load(&m, &Options::default()).is_err());
}
#[test]
fn mismatched_arrays_parser_and_tokenizer_budgets_reject() {
    let mut m = metadata();
    if let M::Array { values, .. } = m.get_mut("tokenizer.ggml.token_type").unwrap() {
        values.pop();
    }
    assert!(load(&m, &Options::default()).is_err());
    let mut options = Options::default();
    options.parse_limits.max_values = 1;
    assert!(matches!(load(&metadata(), &options), Err(Error::Gguf(_))));
    let mut options = Options::default();
    options.tokenizer_limits.max_vocabulary = 261;
    assert!(matches!(
        load(&metadata(), &options),
        Err(Error::Tokenizer(_))
    ));
    let mut options = Options::default();
    options.tokenizer_limits.max_vocabulary_bytes = 1;
    assert!(matches!(
        load(&metadata(), &options),
        Err(Error::Tokenizer(_))
    ));
    let mut options = Options::default();
    options.tokenizer_limits.max_merges = 0;
    assert!(matches!(
        load(&metadata(), &options),
        Err(Error::Tokenizer(_))
    ));
    let mut options = Options::default();
    options.tokenizer_limits.max_piece_bytes = 1;
    assert!(matches!(
        load(&metadata(), &options),
        Err(Error::Tokenizer(_))
    ));
}
