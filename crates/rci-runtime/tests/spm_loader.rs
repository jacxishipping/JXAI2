use rci_gguf::MetadataValue as M;
use rci_runtime::llama_tokenizer::{SpmLoadError, SpmLoadOptions, load_llama_spm};
use rci_tokenizer::{DecodeOptions, EncodeOptions, SpmLimits, TokenId, Tokenizer};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom};
fn metadata() -> BTreeMap<String, M> {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../rci-tokenizer/tests/fixtures/stories260k-spm.json"
    ))
    .unwrap();
    let tokens = fixture["tokens"].as_array().unwrap();
    BTreeMap::from([
        ("tokenizer.ggml.model".into(), M::String("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            M::Array {
                element_type: 8,
                values: tokens
                    .iter()
                    .map(|t| M::String(t["piece"].as_str().unwrap().into()))
                    .collect(),
            },
        ),
        (
            "tokenizer.ggml.scores".into(),
            M::Array {
                element_type: 6,
                values: tokens
                    .iter()
                    .map(|t| M::F32Bits((t["score"].as_f64().unwrap() as f32).to_bits()))
                    .collect(),
            },
        ),
        (
            "tokenizer.ggml.token_type".into(),
            M::Array {
                element_type: 5,
                values: tokens
                    .iter()
                    .map(|t| M::I32(t["kind"].as_i64().unwrap() as i32))
                    .collect(),
            },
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
    metadata: &BTreeMap<String, M>,
    options: &SpmLoadOptions,
) -> Result<rci_runtime::llama_tokenizer::LoadedSpmTokenizer, SpmLoadError> {
    let (bytes, payload) = file(metadata);
    load_llama_spm(
        &mut DirectoryOnly {
            cursor: Cursor::new(bytes),
            payload: payload as u64,
        },
        options,
    )
}
#[test]
fn gguf_vocab_loads_without_reading_any_weight_and_defaults_match_checkpoint() {
    let loaded = load(&metadata(), &SpmLoadOptions::default()).unwrap();
    assert_eq!(loaded.tokenizer.vocabulary().size(), 512);
    assert!(loaded.add_bos);
    assert!(!loaded.add_eos);
    let ids = loaded
        .tokenizer
        .encode("Once upon a time", loaded.encode_options(32))
        .unwrap();
    assert_eq!(ids, [1, 403, 407, 261, 378].map(TokenId));
    assert_eq!(
        loaded
            .tokenizer
            .decode(&ids[1..], DecodeOptions::default())
            .unwrap(),
        "Once upon a time"
    );
}
#[test]
fn gguf_explicit_special_and_space_options_are_applied() {
    let mut m = metadata();
    m.insert("tokenizer.ggml.add_space_prefix".into(), M::Bool(false));
    m.insert("tokenizer.ggml.add_bos_token".into(), M::Bool(false));
    m.insert("tokenizer.ggml.add_eos_token".into(), M::Bool(true));
    let loaded = load(&m, &SpmLoadOptions::default()).unwrap();
    assert!(!loaded.tokenizer.add_space_prefix());
    assert_eq!(
        loaded
            .tokenizer
            .encode("", loaded.encode_options(1))
            .unwrap(),
        [TokenId(2)]
    );
    assert!(
        loaded
            .tokenizer
            .encode("", EncodeOptions::default())
            .unwrap()
            .is_empty()
    );
    m.insert("tokenizer.ggml.eos_token_id".into(), M::U32(u32::MAX));
    assert!(load(&m, &SpmLoadOptions::default()).is_err());
}
#[test]
fn malformed_unknown_and_unsupported_tokenizer_metadata_fail_closed() {
    for (key, value) in [
        ("tokenizer.ggml.model", M::String("gpt2".into())),
        ("tokenizer.ggml.pre", M::String("qwen2".into())),
        ("tokenizer.ggml.add_space_prefix", M::U32(1)),
        ("tokenizer.ggml.clean_spaces", M::Bool(true)),
        ("tokenizer.ggml.padding_token_id", M::String("bad".into())),
        ("tokenizer.ggml.seperator_token_id", M::U32(512)),
        ("tokenizer.ggml.remove_extra_whitespaces", M::Bool(true)),
        (
            "tokenizer.ggml.precompiled_charsmap",
            M::String("unsupported".into()),
        ),
        ("tokenizer.ggml.bos_token_id", M::U32(512)),
        ("tokenizer.ggml.bos_token_id", M::U32(u32::MAX)),
        ("tokenizer.ggml.unknown_token_id", M::U32(u32::MAX)),
        (
            "tokenizer.ggml.scores",
            M::Array {
                element_type: 6,
                values: vec![],
            },
        ),
        (
            "tokenizer.ggml.scores",
            M::Array {
                element_type: 5,
                values: vec![M::I32(0); 512],
            },
        ),
    ] {
        let mut m = metadata();
        m.insert(key.into(), value);
        assert!(load(&m, &SpmLoadOptions::default()).is_err(), "{key}");
    }
    for kind in [4, 5, 7, -1] {
        let mut m = metadata();
        let M::Array { values, .. } = m.get_mut("tokenizer.ggml.token_type").unwrap() else {
            unreachable!()
        };
        values[300] = M::I32(kind);
        assert!(matches!(
            load(&m, &SpmLoadOptions::default()),
            Err(SpmLoadError::Unsupported(_))
        ));
    }
    let mut m = metadata();
    m.remove("tokenizer.ggml.scores");
    assert!(load(&m, &SpmLoadOptions::default()).is_err());
    assert!(
        load(
            &metadata(),
            &SpmLoadOptions {
                tokenizer_limits: SpmLimits {
                    max_vocabulary: 511,
                    ..Default::default()
                },
                ..Default::default()
            }
        )
        .is_err()
    );
    let mut options = SpmLoadOptions::default();
    options.parse_limits.max_values = 10;
    assert!(load(&metadata(), &options).is_err());
}
